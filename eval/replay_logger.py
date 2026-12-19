"""
@file replay_logger.py
@brief Pure data utility for writing full-fidelity compressed tournament replays.
"""

import copy
import json
import os
from datetime import datetime
import gzip


class ReplayLogger:
    def __init__(self, exp_dir, experiment_id, agent_white_name, agent_black_name):
        self.log_dir = os.path.join(exp_dir, "replays")
        os.makedirs(self.log_dir, exist_ok=True)
        self.experiment_id = experiment_id
        self.agent_white_name = agent_white_name
        self.agent_black_name = agent_black_name
        self.current_game = None

    def start_new_game(self, game_id, seed, initial_state_bits=None, meta_config=None):
        self.current_game = {
            "experiment_id": self.experiment_id,
            "game_id": game_id,
            "seed": seed,
            "timestamp": datetime.now().isoformat(),
            "white_agent": self.agent_white_name,
            "black_agent": self.agent_black_name,
            "meta_config": meta_config or {},
            "initial_state": [str(b) for b in (initial_state_bits or [])],
            "history": [],
            "termination_reason": None,
            "winner": None,
            "total_turns": 0,
            "total_info_gain": 0.0,
        }

    def log_step(self, step, turn, action_idx, reward, info):
        if not self.current_game:
            return

        raw_state = info.get("raw_state", None)
        if raw_state is None and "full_state_raw" in info:
            raw = info["full_state_raw"]
            raw_state = raw.tolist() if hasattr(raw, "tolist") else raw

        turn_data = {
            "step": int(step),
            "turn": int(turn),
            "action_idx": int(action_idx),
            "reward": float(reward),
            "error": info.get("error", None),
            "state_bits": [str(b) for b in raw_state] if raw_state is not None else None,
            "init_marker": bool(info.get("init_marker", False)),
            "analytics": info.get("analytics"),
            "scout_squares": info.get("scout_squares", []),
            "visible_mask": info.get("visible_mask"),
        }

        self.current_game["history"].append(turn_data)
        self.current_game["total_turns"] = len(self.current_game["history"])

    def prepare_finalized_snapshot(self, termination_reason, winner, total_info_gain):
        if not self.current_game:
            return None, None
        self.current_game["termination_reason"] = termination_reason
        self.current_game["winner"] = int(winner)
        self.current_game["total_info_gain"] = float(total_info_gain)
        file_path = os.path.join(self.log_dir, f"{self.current_game['game_id']}.json.gz")
        return file_path, copy.deepcopy(self.current_game)

    @staticmethod
    def write_snapshot_to_disk(file_path, payload):
        if not file_path or not payload:
            return
        with gzip.open(file_path, "wt", encoding="UTF-8") as f:
            json.dump(payload, f)

    def finalize_game(self, termination_reason, winner, total_info_gain):
        file_path, snapshot = self.prepare_finalized_snapshot(termination_reason, winner, total_info_gain)
        self.write_snapshot_to_disk(file_path, snapshot)