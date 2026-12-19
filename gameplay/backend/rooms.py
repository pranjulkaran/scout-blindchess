"""
@file backend/rooms.py
@brief Isolated room containers with strict legal action checks, deadlock auto-recovery,
       traced AI execution with timeout fallbacks, and full-fidelity telemetry.
"""
import asyncio
import logging
import random
import time
import traceback
from collections import deque
from datetime import datetime, timezone
import numpy as np  # type: ignore

import pomdp64_engine as backend_engine
from backend.config import REPLAY_DIR, BOT_CONFIGS
from backend.security import sanitize_promotion
from env.pomdp_env import POMDPChessEnv
from eval.replay_logger import ReplayLogger
from database.db import get_user_elo, update_match_results
from backend.meta_manager import meta_manager

logger = logging.getLogger("pomdp64.rooms")

AI_COMPUTE_TIMEOUT_SECONDS = 60.0
DIAGNOSTIC_TRACES = deque(maxlen=50)


def record_trace(match_id: str, event: str, detail: str, ply: int = 0, phase: str = "", tb: str = ""):
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "match_id": match_id,
        "event": event,
        "detail": detail[:500],
        "ply": int(ply),
        "phase": phase,
        "traceback": tb[-2000:] if tb else "",
    }
    DIAGNOSTIC_TRACES.append(entry)
    if tb:
        logger.error("[%s] %s (ply=%d phase=%s): %s\n%s", match_id, event, ply, phase, detail, tb)
    else:
        logger.warning("[%s] %s (ply=%d phase=%s): %s", match_id, event, ply, phase, detail)


def _build_lightweight_reveal_history(snapshot: dict) -> list:
    """Strips heavy 8x8 belief particle arrays for live WebSocket reveal while disk keeps 100%."""
    reveal = []
    for step in snapshot.get("history", []):
        sb = step.get("state_bits") or step.get("raw_state") or []
        raw_analytics = step.get("analytics")
        light_analytics = None
        if isinstance(raw_analytics, dict):
            light_analytics = {k: v for k, v in raw_analytics.items() if k != "belief_samples"}
        reveal.append({
            "state_bits": [str(x) for x in sb],
            "action_idx": step.get("action_idx"),
            "turn": step.get("turn"),
            "scout_squares": step.get("scout_squares", []),
            "analytics": light_analytics,
        })
    return reveal


class BaseRoom:
    def __init__(self, match_id: str):
        self.match_id = match_id
        self.active = True
        self.lock = asyncio.Lock()
        self.env = POMDPChessEnv()
        self.env.sim.reset_deduction()
        self.ply_count = 0
        self.total_info_gain = 0.0
        self.ai_task = None
        self.ai_generation = 0
        self.event_seq = 0
        self.observation_history = {0: [], 1: []}
        self.disconnect_generations = {0: 0, 1: 0}
        self.last_status_note = ""

    def _compute_legal_actions_for_color(self, color: int) -> list:
        legal = []
        if self.env.current_turn != color:
            return legal
        if self.env.phase == "SCOUT":
            for sq in self.env.get_friendly_squares():
                if sq not in self.env.scouted_origins:
                    legal.append(sq * 65)
            for from_sq, valid_moves in self.env.scouted_paths.items():
                for move in valid_moves:
                    legal.append(from_sq * 64 + getattr(move, "to_sq", move))
        elif self.env.phase == "MOVE":
            for from_sq, valid_moves in self.env.scouted_paths.items():
                for move in valid_moves:
                    legal.append(from_sq * 64 + getattr(move, "to_sq", move))
        return legal

    def _ensure_playable_state_locked(self) -> tuple[bool, bool, int, str]:
        """
        Guarantees the active player can never be deadlocked with zero legal actions.
        Must be called while holding self.lock.
        Returns (changed, should_finish, winner, reason).
        """
        if not self.active:
            return False, False, -1, ""

        changed = False
        if self.env.phase == "SCOUT":
            unscouted = [sq for sq in self.env.get_friendly_squares() if sq not in self.env.scouted_origins]
            if not unscouted:
                self.env.phase = "MOVE"
                changed = True

        if self.env.phase == "MOVE" and not self.env.has_valid_scouted_moves():
            passing_color = int(self.env.current_turn)
            vis_before = int(self.env.active_visibility)
            self.env.pass_turn_on_no_moves()
            self.ply_count += 1
            self.event_seq += 1
            self.last_status_note = "No legal moves from scouted pieces — turn passed automatically."
            self.logger.log_step(self.ply_count, passing_color, -1, 0.0, {
                "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                "error": "NO_LEGAL_SCOUTED_MOVES_AUTO_PASS",
                "scout_squares": [],
                "visible_mask": str(vis_before),
            })
            record_trace(
                self.match_id,
                "AUTO_PASS_NO_MOVES",
                f"Color {passing_color} had 0 legal scouted moves; auto-passed turn.",
                ply=self.ply_count,
                phase="MOVE",
            )
            if self.env.sim.is_threefold_repetition() or self.ply_count >= 100:
                reason = "THREEFOLD REPETITION (DRAW)" if self.env.sim.is_threefold_repetition() else "TIMEOUT / DRAW"
                return True, True, -1, reason
            return True, False, -1, ""

        return changed, False, -1, ""

    async def _send_error(self, ws, message: str):
        if not ws:
            return
        try:
            await asyncio.wait_for(ws.send_json({"type": "ERROR", "message": message}), timeout=2.0)
        except Exception:
            pass

    def _safe_persist_and_reveal(self, reason: str, winner: int, snapshot: dict, replay_path: str):
        try:
            if replay_path and snapshot:
                ReplayLogger.write_snapshot_to_disk(replay_path, snapshot)
        except Exception as exc:
            record_trace(self.match_id, "REPLAY_WRITE_ERROR", str(exc), ply=self.ply_count, tb=traceback.format_exc())

        try:
            if replay_path and snapshot:
                update_match_results(self.match_id, self.usernames[0], self.usernames[1], winner, reason, replay_path)
        except Exception as exc:
            record_trace(self.match_id, "DB_UPDATE_ERROR", str(exc), ply=self.ply_count, tb=traceback.format_exc())


class MatchRoom(BaseRoom):
    def __init__(self, match_id: str, white_ws, black_ws, white_user: str, black_user: str):
        super().__init__(match_id)
        self.sockets = {0: white_ws, 1: black_ws}
        self.usernames = {0: white_user, 1: black_user}
        self.elos = {0: get_user_elo(white_user), 1: get_user_elo(black_user)}
        self.logger = ReplayLogger(REPLAY_DIR, "tournament", white_user, black_user)

        self.logger.start_new_game(
            match_id,
            int(time.time()),
            initial_state_bits=self.env.get_raw_state_bits(),
            meta_config={"mode": "pvp", "white_elo": self.elos[0], "black_elo": self.elos[1]},
        )
        self.rematch_requested = {0: False, 1: False}
        self.rematch_deadline = None
        self.rematch_task = None
        self.env.sim.register_observation_history(self.env.state, int(self.env.active_visibility), 0)

    async def broadcast_state(self):
        payloads = {}
        should_finish = False
        winner_declared = -1
        finish_reason = ""

        async with self.lock:
            if not self.active:
                return
            _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
            if not should_finish:
                current_turn = int(self.env.current_turn)
                note = self.last_status_note
                self.last_status_note = ""

                for color in [0, 1]:
                    ws = self.sockets.get(color)
                    if not ws:
                        continue

                    vis_mask = self.env.active_visibility if current_turn == color else self.env.sim.get_visibility_mask(self.env.state, color)
                    raw_obs = backend_engine.generate_observation_tensor(self.env.state, int(vis_mask))
                    board_matrix = np.flipud(raw_obs).tolist()

                    legal_actions = self._compute_legal_actions_for_color(color)
                    sanitized_personal_history = [
                        {"step": entry["step"], "action_idx": entry["action_idx"], "phase": entry["phase"], "board": entry["board"]}
                        for entry in self.observation_history.get(color, []) if entry.get("turn") == color
                    ]

                    payloads[color] = {
                        "type": "STATE_UPDATE",
                        "match_id": self.match_id,
                        "event_seq": self.event_seq,
                        "board": board_matrix,
                        "turn": current_turn,
                        "legal_actions": legal_actions,
                        "phase": self.env.phase,
                        "step": int(self.ply_count),
                        "your_color": color,
                        "is_bot_match": False,
                        "scout_budget": int(self.env.scout_budget),
                        "scouts_used": len(self.env.scouted_origins) if current_turn == color else 0,
                        "scouted_squares": sorted(int(s) for s in self.env.scouted_origins) if current_turn == color else [],
                        "white_user": self.usernames[0],
                        "black_user": self.usernames[1],
                        "white_elo": self.elos[0],
                        "black_elo": self.elos[1],
                        "game_over": not self.active,
                        "obs_history": sanitized_personal_history,
                        "status_note": note,
                        "server_ts": time.time(),
                    }

        if should_finish:
            await self.finish_match(winner_declared, finish_reason)
            return

        for color, payload in payloads.items():
            ws = self.sockets.get(color)
            if ws:
                try:
                    await asyncio.wait_for(ws.send_json(payload), timeout=2.0)
                except Exception:
                    pass

    async def handle_move(self, player_color: int, action_idx: int, promote_to: str = "Q"):
        terminated = False
        should_finish = False
        winner_declared = -1
        finish_reason = ""
        clean_promo = sanitize_promotion(promote_to)

        try:
            async with self.lock:
                if not self.active or self.env.current_turn != player_color:
                    await self._send_error(self.sockets.get(player_color), "Not your turn.")
                    return

                _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                if should_finish:
                    pass
                else:
                    legal_actions = self._compute_legal_actions_for_color(player_color)
                    if action_idx not in legal_actions:
                        self.event_seq += 1
                        await self._send_error(self.sockets.get(player_color), "Action is not legal in current state.")
                        asyncio.create_task(self.broadcast_state())
                        return

                    from_sq, to_sq = action_idx // 64, action_idx % 64
                    info_gain = 0

                    if from_sq == to_sq and self.env.phase == "SCOUT":
                        if from_sq not in self.env.get_friendly_squares() or from_sq in self.env.scouted_origins:
                            self.event_seq += 1
                            asyncio.create_task(self.broadcast_state())
                            return

                        _, info_gain = self.env.execute_scout(from_sq)
                        player_vis = int(self.env.active_visibility)
                        self.env.sim.register_observation_history(self.env.state, player_vis, int(self.ply_count))

                        raw_obs = backend_engine.generate_observation_tensor(self.env.state, player_vis)
                        board_matrix = np.flipud(raw_obs).tolist()

                        self.observation_history[player_color].append({
                            "step": int(self.ply_count), "action_idx": int(action_idx),
                            "phase": "SCOUT", "turn": player_color, "board": board_matrix,
                        })
                        self.logger.log_step(self.ply_count, player_color, action_idx, 0.0, {
                            "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                            "error": None,
                            "scout_squares": list(self.env.scouted_origins),
                            "visible_mask": str(player_vis),
                        })

                        _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                    else:
                        if from_sq not in self.env.scouted_paths:
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Scout that piece first.")
                            asyncio.create_task(self.broadcast_state())
                            return
                        valid_for_origin = [m for m in self.env.scouted_paths[from_sq] if m.to_sq == to_sq]
                        if not valid_for_origin:
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Illegal destination square.")
                            asyncio.create_task(self.broadcast_state())
                            return

                        prev_phase = self.env.phase
                        self.env.phase = "MOVE"
                        _, terminated, step_info = self.env.execute_move(from_sq, to_sq, promote_to=clean_promo)

                        if step_info.get("error"):
                            self.env.phase = prev_phase
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Move rejected by engine.")
                            asyncio.create_task(self.broadcast_state())
                            return

                        player_vis = int(self.env.sim.get_visibility_mask(self.env.state, player_color))
                        self.env.sim.register_observation_history(self.env.state, player_vis, int(self.ply_count))

                        raw_obs = backend_engine.generate_observation_tensor(self.env.state, player_vis)
                        board_matrix = np.flipud(raw_obs).tolist()

                        self.observation_history[player_color].append({
                            "step": int(self.ply_count), "action_idx": int(action_idx),
                            "phase": "MOVE", "turn": player_color, "board": board_matrix,
                        })

                        self.ply_count += 1
                        self.logger.log_step(self.ply_count, player_color, action_idx, 0.0, {
                            "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                            "error": None,
                            "scout_squares": [],
                            "visible_mask": str(player_vis),
                        })

                        threefold = bool(step_info.get("threefold_repetition", False))
                        if terminated or threefold or self.ply_count >= 100:
                            should_finish = True
                            winner_declared = player_color if terminated else -1
                            finish_reason = (
                                "KING CAPTURED" if terminated
                                else ("THREEFOLD REPETITION (DRAW)" if threefold else "TIMEOUT / DRAW")
                            )

                    self.total_info_gain += info_gain
                    self.event_seq += 1
        except Exception as exc:
            record_trace(self.match_id, "PVP_MOVE_EXCEPTION", str(exc), ply=self.ply_count, phase=self.env.phase, tb=traceback.format_exc())
            await self._send_error(self.sockets.get(player_color), "Server recovered from an unexpected error. Resyncing board.")
            await self.broadcast_state()
            return

        if should_finish:
            await self.finish_match(winner_declared, finish_reason)
        else:
            await self.broadcast_state()

    async def finish_match(self, winner: int, reason: str):
        full_replay_data, replay_path, snapshot = None, None, None
        async with self.lock:
            if not self.active:
                return
            self.active = False
            if self.rematch_task:
                self.rematch_task.cancel()
                self.rematch_task = None
            replay_path, snapshot = self.logger.prepare_finalized_snapshot(reason, winner, self.total_info_gain)

        if replay_path and snapshot:
            await asyncio.to_thread(self._safe_persist_and_reveal, reason, winner, snapshot, replay_path)
            full_replay_data = {"history": _build_lightweight_reveal_history(snapshot)}

        from backend.manager import match_manager
        match_manager.schedule_room_reap(self.match_id)

        for color, ws in list(self.sockets.items()):
            if ws:
                try:
                    await ws.send_json({"type": "GAME_OVER", "winner": winner, "reason": reason, "your_color": color})
                    if full_replay_data:
                        await ws.send_json({"type": "MATCH_REVEAL", "replay": full_replay_data})
                except Exception:
                    pass


class AIMatchRoom(BaseRoom):
    def __init__(self, match_id: str, human_ws, human_user: str, human_color: int, tier: str, human_is_guest: bool = False):
        super().__init__(match_id)
        self.human_color = human_color
        self.bot_color = human_color ^ 1
        self.human_is_guest = human_is_guest
        self.tier = tier
        self.bot_spec = BOT_CONFIGS.get(tier, BOT_CONFIGS["basic"])
        self.ai_task = None
        self.ai_generation = 0
        self.ai_last_started_at = 0.0
        self.ai_compute_lock = asyncio.Lock()

        self.assigned_meta_id = None
        self.assigned_meta_params = {}
        self._game_logged = False

        self.sockets = {self.human_color: human_ws}
        w_user = human_user if human_color == 0 else self.bot_spec["label"]
        b_user = human_user if human_color == 1 else self.bot_spec["label"]
        self.usernames = {0: w_user, 1: b_user}
        self.elos = {0: get_user_elo(w_user), 1: get_user_elo(b_user)}

        self.logger = ReplayLogger(REPLAY_DIR, "bot_matches", w_user, b_user)

    def apply_meta_to_engine(self):
        """Must run on the event-loop thread before dispatching AI computation."""
        sim_cfg = self.env.sim.config
        for param, val in self.assigned_meta_params.items():
            if hasattr(sim_cfg, param):
                if isinstance(val, (list, tuple)):
                    setattr(sim_cfg, param, list(val))
                elif isinstance(val, float):
                    setattr(sim_cfg, param, float(val))
                else:
                    setattr(sim_cfg, param, int(val))

        samples = int(self.bot_spec["samples"])
        sim_cfg.bsmcme_rollout_depth = int(self.bot_spec["depth"])
        sim_cfg.bsmcme_max_iterations = int(self.bot_spec["iters"])
        sim_cfg.belief_max_samples = samples

        # Dynamically expand SIR reservoir capacity only for high-sample tiers (> 128)
        if samples > 128:
            sim_cfg.sir_bank_max = max(int(sim_cfg.sir_bank_max), samples * 2)
            sim_cfg.sir_bank_mid = max(int(sim_cfg.sir_bank_mid), samples)
            sim_cfg.scout_sample_cap = min(128, max(int(sim_cfg.scout_sample_cap), samples // 4))

        if not self._game_logged:
            meta_snapshot = {
                "meta_id": self.assigned_meta_id,
                "tier": self.tier,
                "compute": self.bot_spec,
                "params": self.assigned_meta_params,
            }
            self.logger.start_new_game(
                self.match_id,
                int(time.time()),
                initial_state_bits=self.env.get_raw_state_bits(),
                meta_config=meta_snapshot,
            )
            self.env.sim.register_observation_history(self.env.state, int(self.env.active_visibility), 0)
            self._game_logged = True

    def ensure_ai_turn_running(self):
        if not self.active or self.env.current_turn != self.bot_color:
            return
        if self.ai_task is not None and not self.ai_task.done():
            return
        self.ai_generation += 1
        self.ai_last_started_at = time.time()
        gen = self.ai_generation
        task = asyncio.create_task(self.execute_ai_turn(gen))

        def _on_done(t: asyncio.Task):
            try:
                exc = t.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                record_trace(self.match_id, "AI_TASK_CRASH", str(exc), ply=self.ply_count, phase=self.env.phase, tb=traceback.format_exc())

        task.add_done_callback(_on_done)
        self.ai_task = task

    def start_ai_turn(self):
        self.ensure_ai_turn_running()

    async def broadcast_state(self):
        payload, ws = None, None
        should_finish, winner_declared, finish_reason = False, -1, ""
        should_resume_ai = False

        async with self.lock:
            if not self.active:
                return
            _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
            if not should_finish:
                current_turn = int(self.env.current_turn)
                should_resume_ai = (current_turn == self.bot_color)
                ws = self.sockets.get(self.human_color)
                if not ws:
                    if should_resume_ai:
                        self.ensure_ai_turn_running()
                    return

                vis_mask = self.env.active_visibility if current_turn == self.human_color else self.env.sim.get_visibility_mask(self.env.state, self.human_color)
                raw_obs = backend_engine.generate_observation_tensor(self.env.state, int(vis_mask))
                board_matrix = np.flipud(raw_obs).tolist()

                legal_actions = self._compute_legal_actions_for_color(self.human_color)
                sanitized_personal_history = [
                    {"step": entry["step"], "action_idx": entry["action_idx"], "phase": entry["phase"], "board": entry["board"]}
                    for entry in self.observation_history.get(self.human_color, []) if entry.get("turn") == self.human_color
                ]
                note = self.last_status_note
                self.last_status_note = ""

                payload = {
                    "type": "STATE_UPDATE",
                    "match_id": self.match_id,
                    "event_seq": self.event_seq,
                    "board": board_matrix,
                    "turn": current_turn,
                    "legal_actions": legal_actions,
                    "phase": self.env.phase,
                    "step": int(self.ply_count),
                    "your_color": self.human_color,
                    "is_bot_match": True,
                    "bot_tier": self.tier,
                    "scout_budget": int(self.env.scout_budget),
                    "scouts_used": len(self.env.scouted_origins) if current_turn == self.human_color else 0,
                    "scouted_squares": sorted(int(s) for s in self.env.scouted_origins) if current_turn == self.human_color else [],
                    "white_user": self.usernames[0],
                    "black_user": self.usernames[1],
                    "white_elo": self.elos[0],
                    "black_elo": self.elos[1],
                    "game_over": not self.active,
                    "obs_history": sanitized_personal_history,
                    "status_note": note,
                    "server_ts": time.time(),
                }

        if should_finish:
            await self.finish_match(winner_declared, finish_reason)
            return

        if ws and payload:
            try:
                await asyncio.wait_for(ws.send_json(payload), timeout=2.0)
            except Exception:
                pass

        if should_resume_ai:
            self.ensure_ai_turn_running()

    async def handle_move(self, player_color: int, action_idx: int, promote_to: str = "Q"):
        should_finish, winner_declared, finish_reason = False, -1, ""
        clean_promo = sanitize_promotion(promote_to)

        try:
            async with self.lock:
                if not self.active or self.env.current_turn != player_color or player_color != self.human_color:
                    await self._send_error(self.sockets.get(player_color), "Not your turn.")
                    return

                _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                if should_finish:
                    pass
                else:
                    legal_actions = self._compute_legal_actions_for_color(self.human_color)
                    if action_idx not in legal_actions:
                        self.event_seq += 1
                        await self._send_error(self.sockets.get(player_color), "Action is not legal in current state.")
                        asyncio.create_task(self.broadcast_state())
                        return

                    from_sq, to_sq = action_idx // 64, action_idx % 64
                    terminated, info_gain = False, 0

                    if from_sq == to_sq and self.env.phase == "SCOUT":
                        if from_sq not in self.env.get_friendly_squares() or from_sq in self.env.scouted_origins:
                            self.event_seq += 1
                            asyncio.create_task(self.broadcast_state())
                            return

                        _, info_gain = self.env.execute_scout(from_sq)
                        player_vis = int(self.env.active_visibility)
                        self.env.sim.register_observation_history(self.env.state, player_vis, int(self.ply_count))

                        raw_obs = backend_engine.generate_observation_tensor(self.env.state, player_vis)
                        board_matrix = np.flipud(raw_obs).tolist()

                        self.observation_history[self.human_color].append({
                            "step": int(self.ply_count), "action_idx": int(action_idx),
                            "phase": "SCOUT", "turn": self.human_color, "board": board_matrix,
                        })

                        self.logger.log_step(self.ply_count, player_color, action_idx, 0.0, {
                            "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                            "error": None,
                            "scout_squares": list(self.env.scouted_origins),
                            "visible_mask": str(player_vis),
                        })

                        _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                    else:
                        if from_sq not in self.env.scouted_paths:
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Scout that piece first.")
                            asyncio.create_task(self.broadcast_state())
                            return
                        valid_for_origin = [m for m in self.env.scouted_paths[from_sq] if m.to_sq == to_sq]
                        if not valid_for_origin:
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Illegal destination square.")
                            asyncio.create_task(self.broadcast_state())
                            return

                        prev_phase = self.env.phase
                        self.env.phase = "MOVE"
                        _, terminated, step_info = self.env.execute_move(from_sq, to_sq, promote_to=clean_promo)

                        if step_info.get("error"):
                            self.env.phase = prev_phase
                            self.event_seq += 1
                            await self._send_error(self.sockets.get(player_color), "Move rejected by engine.")
                            asyncio.create_task(self.broadcast_state())
                            return

                        player_vis = int(self.env.sim.get_visibility_mask(self.env.state, self.human_color))
                        self.env.sim.register_observation_history(self.env.state, player_vis, int(self.ply_count))

                        raw_obs = backend_engine.generate_observation_tensor(self.env.state, player_vis)
                        board_matrix = np.flipud(raw_obs).tolist()

                        self.observation_history[self.human_color].append({
                            "step": int(self.ply_count), "action_idx": int(action_idx),
                            "phase": "MOVE", "turn": self.human_color, "board": board_matrix,
                        })

                        self.ply_count += 1
                        self.logger.log_step(self.ply_count, player_color, action_idx, 0.0, {
                            "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                            "error": None,
                            "scout_squares": [],
                            "visible_mask": str(player_vis),
                        })

                        threefold = bool(step_info.get("threefold_repetition", False))
                        if terminated or threefold or self.ply_count >= 100:
                            should_finish = True
                            winner_declared = player_color if terminated else -1
                            finish_reason = (
                                "KING CAPTURED" if terminated
                                else ("THREEFOLD REPETITION (DRAW)" if threefold else "TIMEOUT / DRAW")
                            )

                    self.total_info_gain += info_gain
                    self.event_seq += 1
        except Exception as exc:
            record_trace(self.match_id, "BOT_ROOM_HUMAN_MOVE_EXCEPTION", str(exc), ply=self.ply_count, phase=self.env.phase, tb=traceback.format_exc())
            await self._send_error(self.sockets.get(player_color), "Server recovered from an unexpected error. Resyncing board.")
            await self.broadcast_state()
            return

        if should_finish:
            await self.finish_match(winner_declared, finish_reason)
        else:
            await self.broadcast_state()
            if self.env.current_turn == self.bot_color:
                self.ensure_ai_turn_running()

    def _compute_direct_ai_action(
        self,
        state_snapshot,
        phase: str,
        active_vis: int,
        scouted_origins: list,
        legal_scouts: list,
        candidate_moves: list,
        ply_count: int,
    ) -> tuple:
        """Runs on worker thread against an immutable GameState value copy (no config mutation)."""
        sim = self.env.sim
        belief_state = sim.make_observation_state(state_snapshot, self.bot_color, active_vis)
        if not sim.validate_observation_state(belief_state, self.bot_color, active_vis):
            raise RuntimeError("Engine belief state firewall check failed")

        if phase == "SCOUT":
            if not legal_scouts:
                return (-1, None)

            best_scout = sim.select_ai_scout(
                belief_state, self.bot_color, active_vis,
                scouted_origins, legal_scouts, ply_count,
            )

            scout_analytics = None
            try:
                scout_traces = sim.analyze_scouts(belief_state, self.bot_color, active_vis, legal_scouts, ply_count)
                scout_analytics = {
                    "phase": "SCOUT",
                    "scout_evals": [
                        {
                            "square": int(sa.square),
                            "total_voi": int(sa.total_voi),
                            "new_tiles": int(sa.new_tiles),
                            "scouts_king_perimeter": bool(sa.scouts_king_perimeter),
                            "targets_recent_capture_zone": bool(sa.targets_recent_capture_zone),
                        }
                        for sa in scout_traces
                    ],
                }
            except Exception:
                pass

            return best_scout * 65, scout_analytics

        if phase == "MOVE":
            if not candidate_moves:
                return -1, None

            depth = int(self.bot_spec["depth"])
            samples = int(self.bot_spec["samples"])
            seed = (int(time.time() * 1000) ^ ply_count) & 0xFFFFFFFFFFFFFFFF

            diag = sim.analyze_ai_move(belief_state, self.bot_color, active_vis, candidate_moves, depth, samples, ply_count, seed)

            candidate_evals = []
            try:
                for cand in diag.candidates:
                    candidate_evals.append({
                        "from": int(cand.from_sq),
                        "to": int(cand.to_sq),
                        "piece": int(cand.piece),
                        "mean": round(float(cand.mean_score), 4),
                        "utility": float(cand.utility),
                        "min": int(cand.min_score),
                        "max": int(cand.max_score),
                        "vetoed_king": bool(cand.rejected_king_danger),
                        "vetoed_heavy": bool(cand.rejected_hanging_major),
                        "eliminates_killer": bool(cand.captures_active_attacker),
                        "lands_defended": bool(cand.lands_defended),
                    })
            except Exception:
                pass

            belief_samples = []
            try:
                raw_matrices = diag.get_belief_matrices()
                for mat in raw_matrices[:samples]:
                    belief_samples.append(np.array(mat, dtype=int).tolist())
            except Exception:
                pass

            heatmap = []
            try:
                raw_heatmap = backend_engine.get_aggregated_risk_heatmap(diag)
                heatmap = [round(float(v), 3) for v in raw_heatmap]
            except Exception:
                pass

            analytics_payload = {
                "phase": "MOVE",
                "candidate_evals": candidate_evals,
                "belief_samples": belief_samples,
                "risk_heatmap": heatmap,
                "ghost_threat_mask": str(int(diag.unobserved_attack_mask)),
                "deduction_masks": {
                    "candidate_attacker_origins_white": str(int(diag.candidate_attacker_origins_white)),
                    "candidate_attacker_origins_black": str(int(diag.candidate_attacker_origins_black)),
                    "recent_capture_squares_white": str(int(diag.recent_capture_squares_white)),
                    "recent_capture_squares_black": str(int(diag.recent_capture_squares_black)),
                    "infiltrating_piece_mask_white": str(int(diag.infiltrating_piece_mask_white)),
                    "infiltrating_piece_mask_black": str(int(diag.infiltrating_piece_mask_black)),
                },
            }

            return diag.selected_action, analytics_payload

        return -1, None

    async def execute_ai_turn(self, generation=None):
        actions_taken = 0
        try:
            while self.active and self.env.current_turn == self.bot_color and actions_taken < 5:
                if generation is not None and generation != self.ai_generation:
                    return
                actions_taken += 1
                await asyncio.sleep(0.08)
                if not self.active:
                    break

                # Capture immutable snapshots under room lock on the event loop thread
                should_finish, winner_declared, finish_reason = False, -1, ""
                async with self.lock:
                    if not self.active or self.env.current_turn != self.bot_color:
                        break
                    _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                    if should_finish or self.env.current_turn != self.bot_color:
                        break

                    state_snapshot = backend_engine.GameState(self.env.state)
                    phase_snapshot = self.env.phase
                    vis_snapshot = int(self.env.active_visibility)
                    scouted_snapshot = list(self.env.scouted_origins)
                    candidate_moves_snapshot = [m for moves in self.env.scouted_paths.values() for m in moves]
                    ply_snapshot = int(self.ply_count)

                    legal_scouts_snapshot = []
                    if phase_snapshot == "SCOUT":
                        occ = state_snapshot.white_occ if self.bot_color == 0 else state_snapshot.black_occ
                        valid_origins = [sq for sq in range(64) if (occ >> sq) & 1]
                        legal_scouts_snapshot = [
                            sq for sq in valid_origins
                            if sq not in scouted_snapshot and len(self.env.sim.get_scouted_moves(state_snapshot, sq)) > 0
                        ]
                        # If unscouted pieces have no legal moves, jump straight to MOVE if we already have scouted moves
                        if not legal_scouts_snapshot and candidate_moves_snapshot:
                            self.env.phase = "MOVE"
                            phase_snapshot = "MOVE"

                if should_finish:
                    await self.finish_match(winner_declared, finish_reason)
                    break

                action_result = None
                async with self.ai_compute_lock:
                    if generation is not None and generation != self.ai_generation:
                        return
                    try:
                        action_result = await asyncio.wait_for(
                            asyncio.to_thread(
                                self._compute_direct_ai_action,
                                state_snapshot,
                                phase_snapshot,
                                vis_snapshot,
                                scouted_snapshot,
                                legal_scouts_snapshot,
                                candidate_moves_snapshot,
                                ply_snapshot,
                            ),
                            timeout=AI_COMPUTE_TIMEOUT_SECONDS,
                        )
                    except asyncio.TimeoutError:
                        record_trace(
                            self.match_id,
                            "AI_COMPUTE_TIMEOUT",
                            f"AI exceeded {AI_COMPUTE_TIMEOUT_SECONDS}s; using safe fallback.",
                            ply=ply_snapshot,
                            phase=phase_snapshot,
                        )
                        if phase_snapshot == "SCOUT" and legal_scouts_snapshot:
                            action_result = (random.choice(legal_scouts_snapshot) * 65, {"fallback": "timeout"})
                        elif candidate_moves_snapshot:
                            fm = random.choice(candidate_moves_snapshot)
                            action_result = (fm.from_sq * 64 + fm.to_sq, {"fallback": "timeout"})
                        else:
                            action_result = (-1, {"fallback": "timeout"})
                    except Exception as exc:
                        record_trace(
                            self.match_id,
                            "AI_COMPUTE_EXCEPTION",
                            str(exc),
                            ply=ply_snapshot,
                            phase=phase_snapshot,
                            tb=traceback.format_exc(),
                        )
                        if phase_snapshot == "SCOUT" and legal_scouts_snapshot:
                            action_result = (random.choice(legal_scouts_snapshot) * 65, {"fallback": "exception"})
                        elif candidate_moves_snapshot:
                            fm = random.choice(candidate_moves_snapshot)
                            action_result = (fm.from_sq * 64 + fm.to_sq, {"fallback": "exception"})
                        else:
                            action_result = (-1, {"fallback": "exception"})

                if not self.active:
                    break

                action_idx = action_result[0] if isinstance(action_result, tuple) else action_result
                analytics_data = action_result[1] if isinstance(action_result, tuple) else None

                terminated, should_finish, winner_declared, finish_reason = False, False, -1, ""

                async with self.lock:
                    if not self.active or self.env.current_turn != self.bot_color:
                        break
                    if action_idx < 0:
                        self.env.pass_turn_on_no_moves()
                        self.ply_count += 1
                        self.event_seq += 1
                        if self.env.sim.is_threefold_repetition() or self.ply_count >= 100:
                            should_finish = True
                            winner_declared = -1
                            finish_reason = "THREEFOLD REPETITION (DRAW)" if self.env.sim.is_threefold_repetition() else "TIMEOUT / DRAW"
                    else:
                        from_sq, to_sq = action_idx // 64, action_idx % 64
                        info_gain = 0

                        if from_sq == to_sq and self.env.phase == "SCOUT":
                            _, info_gain = self.env.execute_scout(from_sq)
                            active_vis = int(self.env.active_visibility)
                            self.env.sim.register_observation_history(self.env.state, active_vis, int(self.ply_count))
                            self.logger.log_step(self.ply_count, self.bot_color, action_idx, 0.0, {
                                "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                                "error": None,
                                "scout_squares": list(self.env.scouted_origins),
                                "analytics": analytics_data,
                                "visible_mask": str(active_vis),
                            })
                            _, should_finish, winner_declared, finish_reason = self._ensure_playable_state_locked()
                        else:
                            self.env.phase = "MOVE"
                            _, terminated, step_info = self.env.execute_move(from_sq, to_sq)

                            if step_info.get("error"):
                                record_trace(self.match_id, "AI_ILLEGAL_MOVE_FALLBACK", f"action={action_idx} err={step_info.get('error')}", ply=self.ply_count, phase="MOVE")
                                self.env.pass_turn_on_no_moves()
                                self.ply_count += 1
                                self.event_seq += 1
                            else:
                                active_vis = int(self.env.active_visibility)
                                self.env.sim.register_observation_history(self.env.state, active_vis, int(self.ply_count))
                                self.ply_count += 1
                                self.logger.log_step(self.ply_count, self.bot_color, action_idx, 0.0, {
                                    "raw_state": [str(b) for b in self.env.get_raw_state_bits()],
                                    "error": None,
                                    "scout_squares": [],
                                    "analytics": analytics_data,
                                    "visible_mask": str(active_vis),
                                })

                                threefold = bool(step_info.get("threefold_repetition", False))
                                if terminated or threefold or self.ply_count >= 100:
                                    should_finish = True
                                    winner_declared = self.bot_color if terminated else -1
                                    finish_reason = (
                                        "KING CAPTURED" if terminated
                                        else ("THREEFOLD REPETITION (DRAW)" if threefold else "TIMEOUT / DRAW")
                                    )

                        self.total_info_gain += info_gain
                        self.event_seq += 1

                if should_finish:
                    await self.finish_match(winner_declared, finish_reason)
                    break
                await self.broadcast_state()
                if self.env.current_turn != self.bot_color:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            record_trace(self.match_id, "AI_LOOP_EXCEPTION", str(exc), ply=self.ply_count, phase=self.env.phase, tb=traceback.format_exc())
            await self.broadcast_state()

    async def finish_match(self, winner: int, reason: str):
        full_replay_data, replay_path, snapshot = None, None, None
        async with self.lock:
            if not self.active:
                return
            self.active = False
            self.ai_generation += 1
            current_task = asyncio.current_task()
            if self.ai_task and not self.ai_task.done() and self.ai_task != current_task:
                self.ai_task.cancel()
            replay_path, snapshot = self.logger.prepare_finalized_snapshot(reason, winner, self.total_info_gain)

        if self.assigned_meta_id and not self.human_is_guest:
            bot_won = (winner == self.bot_color)
            is_draw = (winner == -1)
            human_user = self.usernames[self.human_color]
            asyncio.create_task(
                meta_manager.register_game_result(
                    meta_id=self.assigned_meta_id,
                    bot_won=bot_won,
                    is_draw=is_draw,
                    ply_count=self.ply_count,
                    human_user=human_user,
                    tier=self.tier,
                )
            )

        if replay_path and snapshot:
            await asyncio.to_thread(self._safe_persist_and_reveal, reason, winner, snapshot, replay_path)
            full_replay_data = {"history": _build_lightweight_reveal_history(snapshot)}

        from backend.manager import match_manager
        match_manager.schedule_room_reap(self.match_id)

        ws = self.sockets.get(self.human_color)
        if ws:
            try:
                await ws.send_json({"type": "GAME_OVER", "winner": winner, "reason": reason, "your_color": self.human_color})
                if full_replay_data:
                    await ws.send_json({"type": "MATCH_REVEAL", "replay": full_replay_data})
            except Exception:
                pass