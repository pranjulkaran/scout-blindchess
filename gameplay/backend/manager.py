"""
@file backend/manager.py
@brief Matchmaking queue with expiration TTL, disconnect grace periods, room reaping,
       active-match lookup, safe lock ordering, and dynamic bot meta assignment.
"""
import asyncio
import logging
import time
import uuid
import random
from starlette.websockets import WebSocketState  # type: ignore
from fastapi import WebSocket  # type: ignore

from backend.rooms import MatchRoom, AIMatchRoom, BaseRoom, record_trace
from backend.meta_manager import meta_manager
from backend.security import ALLOW_SAME_IP_MATCH

logger = logging.getLogger("pomdp64.manager")

QUEUE_ENTRY_TTL_SECONDS = 90.0
DISCONNECT_TIMEOUT_SECONDS = 60.0
FINISHED_ROOM_TTL_SECONDS = 120.0


class MatchManager:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.waiting_queue = []
        self.active_rooms = {}
        self.user_to_room_id = {}

    def _prune_expired_queue_entries(self):
        now = time.time()
        self.waiting_queue = [
            q for q in self.waiting_queue
            if (now - q.get("enqueued_at", now)) < QUEUE_ENTRY_TTL_SECONDS
            and q["ws"].client_state == WebSocketState.CONNECTED
        ]

    def _create_logged_task(self, coro, label: str, match_id: str = ""):
        task = asyncio.create_task(coro)

        def _done(t: asyncio.Task):
            try:
                exc = t.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.error("Background task '%s' failed (%s): %s", label, match_id, exc, exc_info=exc)
                record_trace(match_id or "manager", f"TASK_ERROR:{label}", str(exc))

        task.add_done_callback(_done)
        return task

    def schedule_room_reap(self, match_id: str, delay: float = FINISHED_ROOM_TTL_SECONDS):
        async def _reap():
            await asyncio.sleep(delay)
            async with self.lock:
                room = self.active_rooms.get(match_id)
                if room and not room.active:
                    self.active_rooms.pop(match_id, None)
                    for u in list(room.usernames.values()):
                        if self.user_to_room_id.get(u) == match_id:
                            self.user_to_room_id.pop(u, None)

        self._create_logged_task(_reap(), "reap_room", match_id)

    async def _expire_rematch_window(self, room: MatchRoom, deadline: float):
        await asyncio.sleep(max(0.0, deadline - time.time()))
        async with room.lock:
            if room.rematch_deadline != deadline or room.active:
                return
            room.rematch_requested = {0: False, 1: False}
            room.rematch_deadline = None
            room.rematch_task = None
            sockets = list(room.sockets.values())
        for sock in sockets:
            if sock and sock.client_state == WebSocketState.CONNECTED:
                try:
                    await sock.send_json({"type": "REMATCH_EXPIRED"})
                except Exception:
                    pass
        self.schedule_room_reap(room.match_id, delay=5.0)

    async def request_human_rematch(self, room: MatchRoom, color: int):
        now = time.time()
        create_new = False
        old_id = room.match_id
        requested = {}
        deadline = 0.0
        sockets = {}
        usernames = {}

        async with room.lock:
            if room.active:
                return (None, color, {}, 0.0)
            if room.rematch_deadline is None or now >= room.rematch_deadline:
                room.rematch_requested = {0: False, 1: False}
                room.rematch_deadline = now + 30.0
                deadline = room.rematch_deadline
                room.rematch_task = self._create_logged_task(
                    self._expire_rematch_window(room, deadline),
                    "expire_rematch",
                    room.match_id,
                )
            room.rematch_requested[color] = True
            requested = dict(room.rematch_requested)
            deadline = room.rematch_deadline
            sockets = dict(room.sockets)
            usernames = dict(room.usernames)

            if requested[0] and requested[1] and now < deadline:
                room.rematch_deadline = None
                if room.rematch_task:
                    room.rematch_task.cancel()
                room.rematch_task = None
                create_new = True

        # Acquire manager lock only after releasing room.lock to prevent deadlock inversion
        if create_new:
            match_id = f"cmp_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            new_room = MatchRoom(match_id, sockets[1], sockets[0], usernames[1], usernames[0])
            async with self.lock:
                self.active_rooms.pop(old_id, None)
                self.active_rooms[match_id] = new_room
                self.user_to_room_id[usernames[0]] = match_id
                self.user_to_room_id[usernames[1]] = match_id
            return (new_room, 0, requested, deadline)

        return (None, color, requested, deadline)

    async def cleanup_user(self, username: str, forfeit_active: bool = False):
        room_to_forfeit = None
        opp_color = 0

        async with self.lock:
            self.waiting_queue = [q for q in self.waiting_queue if q["user"] != username]
            old_room_id = self.user_to_room_id.pop(username, None)
            room = self.active_rooms.get(old_room_id) if old_room_id else None
            if room and room.active and forfeit_active:
                room_to_forfeit = room
                opp_color = 1 if room.usernames[0] == username else 0
            elif room and not room.active:
                other_users = [u for u, rid in self.user_to_room_id.items() if rid == old_room_id]
                if not other_users:
                    self.active_rooms.pop(old_room_id, None)

        if room_to_forfeit:
            await room_to_forfeit.finish_match(opp_color, f"{username} FORFEITED / ABANDONED")
            self.schedule_room_reap(room_to_forfeit.match_id, delay=30.0)
            async with self.lock:
                other_users = [u for u, rid in self.user_to_room_id.items() if rid == room_to_forfeit.match_id]
                if not other_users:
                    self.active_rooms.pop(room_to_forfeit.match_id, None)

    async def _disconnect_timer(self, room: BaseRoom, color: int, username: str, gen: int):
        await asyncio.sleep(DISCONNECT_TIMEOUT_SECONDS)
        needs_finish = False
        async with room.lock:
            if room.active and room.sockets.get(color) is None and room.disconnect_generations.get(color) == gen:
                needs_finish = True
        if needs_finish:
            opp_color = color ^ 1
            record_trace(room.match_id, "DISCONNECT_TIMEOUT", f"{username} timed out after {DISCONNECT_TIMEOUT_SECONDS}s", ply=room.ply_count)
            await room.finish_match(opp_color, f"{username} DISCONNECTED (Timeout)")
            await self.cleanup_user(username)
            self.schedule_room_reap(room.match_id, delay=30.0)

    async def enqueue(self, ws: WebSocket, user: str, side_preference: str, client_ip: str = ""):
        await self.cleanup_user(user, forfeit_active=True)

        async with self.lock:
            self._prune_expired_queue_entries()

            for candidate in list(self.waiting_queue):
                if candidate["user"] == user:
                    continue
                if candidate["ws"].client_state != WebSocketState.CONNECTED:
                    self.waiting_queue.remove(candidate)
                    continue
                # Prevent same-IP self-play farming unless explicitly enabled
                if not ALLOW_SAME_IP_MATCH and client_ip and candidate.get("client_ip") == client_ip:
                    continue

                self.waiting_queue.remove(candidate)
                match_id = f"cmp_{int(time.time())}_{uuid.uuid4().hex[:8]}"
                cand_pref, my_pref = candidate["side_preference"], side_preference

                if cand_pref == "white" and my_pref != "white":
                    white_ws, white_user, black_ws, black_user = candidate["ws"], candidate["user"], ws, user
                elif my_pref == "white" and cand_pref != "white":
                    white_ws, white_user, black_ws, black_user = ws, user, candidate["ws"], candidate["user"]
                elif cand_pref == "black" and my_pref != "black":
                    white_ws, white_user, black_ws, black_user = ws, user, candidate["ws"], candidate["user"]
                elif my_pref == "black" and cand_pref != "black":
                    white_ws, white_user, black_ws, black_user = candidate["ws"], candidate["user"], ws, user
                else:
                    if random.choice([True, False]):
                        white_ws, black_ws = candidate["ws"], ws
                        white_user, black_user = candidate["user"], user
                    else:
                        white_ws, black_ws = ws, candidate["ws"]
                        white_user, black_user = user, candidate["user"]

                room = MatchRoom(match_id, white_ws, black_ws, white_user, black_user)
                self.active_rooms[match_id] = room
                self.user_to_room_id[white_user] = match_id
                self.user_to_room_id[black_user] = match_id

                async def _start_pvp():
                    for sock in [white_ws, black_ws]:
                        try:
                            await sock.send_json({"type": "NEW_GAME_RESET", "match_id": match_id})
                        except Exception:
                            pass
                    await room.broadcast_state()

                self._create_logged_task(_start_pvp(), "start_pvp", match_id)
                return True

            self.waiting_queue.append({
                "ws": ws,
                "user": user,
                "side_preference": side_preference,
                "client_ip": client_ip,
                "enqueued_at": time.time(),
            })
            return False

    async def create_bot_room(self, ws: WebSocket, user: str, tier: str, side_preference: str, is_guest: bool = False):
        await self.cleanup_user(user, forfeit_active=True)

        async with self.lock:
            self._prune_expired_queue_entries()
            if side_preference == "white":
                human_color = 0
            elif side_preference == "black":
                human_color = 1
            else:
                human_color = random.choice([0, 1])

            match_id = f"bot_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            room = AIMatchRoom(match_id, ws, user, human_color, tier, human_is_guest=is_guest)

            meta_selection = await meta_manager.get_meta_for_tier(tier)
            room.assigned_meta_id = meta_selection["meta_id"]
            room.assigned_meta_params = meta_selection["params"]
            room.apply_meta_to_engine()

            self.active_rooms[match_id] = room
            self.user_to_room_id[user] = match_id

        async def start_sequence():
            try:
                await ws.send_json({"type": "NEW_GAME_RESET", "match_id": match_id})
            except Exception:
                pass
            await room.broadcast_state()
            if human_color == 1:
                await asyncio.sleep(0.25)
                room.ensure_ai_turn_running()

        self._create_logged_task(start_sequence(), "start_bot", match_id)
        return room

    def get_room_for_user(self, username: str):
        room_id = self.user_to_room_id.get(username)
        if room_id:
            return self.active_rooms.get(room_id)
        return None

    def get_active_match_summary(self, username: str) -> dict:
        room = self.get_room_for_user(username)
        if not room or not room.active:
            return {"active": False}

        color = 0 if room.usernames.get(0) == username else 1
        opp = room.usernames.get(color ^ 1, "Opponent")
        is_bot = isinstance(room, AIMatchRoom)
        return {
            "active": True,
            "match_id": room.match_id,
            "mode": "bot" if is_bot else "pvp",
            "tier": room.tier if is_bot else None,
            "opponent": opp,
            "your_color": color,
            "turn": int(room.env.current_turn),
            "is_your_turn": int(room.env.current_turn) == color,
            "phase": room.env.phase,
            "step": int(room.ply_count),
        }

    def remove_socket(self, ws: WebSocket):
        self.waiting_queue = [q for q in self.waiting_queue if q["ws"] != ws]


match_manager = MatchManager()