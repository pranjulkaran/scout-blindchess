"""
@file backend/routes_ws.py
@brief WebSocket ingress route with Origin checks, subprotocol auth, rate limiting,
       payload bounding, traced move dispatch, and automatic AI continuation on reconnect.
"""
import json
import time
import asyncio
import traceback
from fastapi import APIRouter, WebSocket, WebSocketDisconnect  # type: ignore

from database.db import get_user_by_token
from backend.manager import match_manager
from backend.rooms import AIMatchRoom, MatchRoom, record_trace
from backend.security import (
    TokenBucketRateLimiter,
    validate_move_payload,
    sanitize_side_preference,
    sanitize_bot_tier,
    is_valid_ws_origin,
    extract_ws_subprotocol_token,
    get_trusted_ws_ip,
    WS_SUBPROTOCOL,
    MAX_MESSAGE_BYTES,
)

router = APIRouter()


async def _run_traced_move(room, color: int, act_idx: int, promo: str, ws: WebSocket):
    try:
        await room.handle_move(color, act_idx, promo)
    except Exception as exc:
        record_trace(
            getattr(room, "match_id", "unknown"),
            "WS_MOVE_TASK_EXCEPTION",
            str(exc),
            ply=getattr(room, "ply_count", 0),
            tb=traceback.format_exc(),
        )
        try:
            await ws.send_json({"type": "ERROR", "message": "Move processing error. Resyncing state."})
        except Exception:
            pass
        try:
            await room.broadcast_state()
        except Exception:
            pass


async def _reattach_active_room(websocket: WebSocket, username: str) -> bool:
    room = match_manager.get_room_for_user(username)
    if not room or not room.active:
        return False

    color = 0 if room.usernames[0] == username else 1
    async with room.lock:
        room.sockets[color] = websocket
        room.disconnect_generations[color] += 1
    await room.broadcast_state()
    if isinstance(room, AIMatchRoom) and room.env.current_turn == room.bot_color:
        room.ensure_ai_turn_running()
    return True


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if not is_valid_ws_origin(websocket.headers.get("origin")):
        await websocket.close(code=1008)
        return

    token = extract_ws_subprotocol_token(websocket)
    if not token:
        await websocket.close(code=1008)
        return

    user_data = await asyncio.to_thread(get_user_by_token, token)
    if not user_data:
        await websocket.close(code=1008)
        return

    await websocket.accept(subprotocol=WS_SUBPROTOCOL)
    effective_username = user_data.username
    is_guest_user = bool(user_data.is_guest)
    client_ip = get_trusted_ws_ip(websocket)
    rate_limiter = TokenBucketRateLimiter(rate=10.0, capacity=20.0, max_strikes=4)

    try:
        await _reattach_active_room(websocket, effective_username)

        while True:
            raw_text = await websocket.receive_text()

            # 1. Enforce payload frame bounds
            if len(raw_text.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await websocket.send_json({"type": "ERROR", "message": "Payload exceeds frame limit."})
                await websocket.close(code=1009)
                break

            # 2. Enforce token-bucket rate limiter
            if not rate_limiter.allow():
                if rate_limiter.is_abusive():
                    await websocket.send_json({"type": "ERROR", "message": "Excessive rate limit violations."})
                    await websocket.close(code=1008)
                    break
                await websocket.send_json({"type": "ERROR", "message": "Rate limit exceeded. Slow down."})
                continue

            try:
                msg = json.loads(raw_text)
            except Exception:
                await websocket.send_json({"type": "ERROR", "message": "Invalid JSON envelope."})
                continue

            if not isinstance(msg, dict):
                await websocket.send_json({"type": "ERROR", "message": "Invalid JSON object."})
                continue

            req_type = msg.get("type")

            if req_type == "PING":
                await websocket.send_json({"type": "PONG", "ts": time.time()})

            elif req_type == "CLIENT_READY":
                reattached = await _reattach_active_room(websocket, effective_username)
                if not reattached:
                    await websocket.send_json({"type": "NO_ACTIVE_SESSION"})

            elif req_type == "FIND_MATCH":
                side_pref = sanitize_side_preference(msg.get("side_preference"))
                matched = await match_manager.enqueue(websocket, effective_username, side_pref, client_ip=client_ip)
                if not matched:
                    await websocket.send_json({"type": "QUEUE_STATUS", "status": "WAITING_FOR_OPPONENT"})

            elif req_type == "PLAY_BOT":
                tier = sanitize_bot_tier(msg.get("tier"))
                side_pref = sanitize_side_preference(msg.get("side_preference"))
                await match_manager.create_bot_room(websocket, effective_username, tier, side_pref, is_guest=is_guest_user)

            elif req_type == "HUMAN_MOVE":
                valid, act_idx, promo = validate_move_payload(msg)
                if not valid or act_idx is None:
                    await websocket.send_json({"type": "ERROR", "message": "Malformed move parameters."})
                    continue

                room = match_manager.get_room_for_user(effective_username)
                if room and room.active:
                    color = 0 if room.usernames[0] == effective_username else 1
                    asyncio.create_task(_run_traced_move(room, color, act_idx, promo, websocket))
                else:
                    await websocket.send_json({"type": "ERROR", "message": "No active match found."})
                    await websocket.send_json({"type": "NO_ACTIVE_SESSION"})

            elif req_type == "REMATCH_REQUEST":
                room = match_manager.get_room_for_user(effective_username)
                if room and not room.active:
                    if isinstance(room, AIMatchRoom):
                        side_pref = sanitize_side_preference(msg.get("side_preference"))
                        await match_manager.create_bot_room(websocket, effective_username, room.tier, side_pref, is_guest=is_guest_user)
                    elif isinstance(room, MatchRoom):
                        color = 0 if room.usernames[0] == effective_username else 1
                        new_room, _, requested, deadline = await match_manager.request_human_rematch(room, color)
                        remaining = max(0, int(deadline - time.time())) if deadline else 0
                        if new_room is None:
                            for _, sock in room.sockets.items():
                                if sock:
                                    try:
                                        await sock.send_json({"type": "REMATCH_STATUS", "seconds": remaining, "requested": requested})
                                    except Exception:
                                        pass
                            other_ws = room.sockets.get(color ^ 1)
                            if other_ws:
                                try:
                                    await other_ws.send_json({"type": "REMATCH_OFFERED", "seconds": remaining, "from_user": room.usernames[color]})
                                except Exception:
                                    pass
                        else:
                            for sock in new_room.sockets.values():
                                if sock:
                                    try:
                                        await sock.send_json({"type": "NEW_GAME_RESET", "match_id": new_room.match_id})
                                    except Exception:
                                        pass
                            asyncio.create_task(new_room.broadcast_state())

            elif req_type == "RESIGN":
                room = match_manager.get_room_for_user(effective_username)
                if room and room.active:
                    color = 0 if room.usernames[0] == effective_username else 1
                    await room.finish_match(color ^ 1, f"{effective_username} RESIGNED")

    except WebSocketDisconnect:
        match_manager.remove_socket(websocket)
        room = match_manager.get_room_for_user(effective_username)
        if room and room.active:
            color = 0 if room.usernames[0] == effective_username else 1
            async with room.lock:
                if room.sockets.get(color) == websocket:
                    room.sockets[color] = None
                    room.disconnect_generations[color] += 1
                    gen = room.disconnect_generations[color]
                    asyncio.create_task(match_manager._disconnect_timer(room, color, effective_username, gen))
        else:
            await match_manager.cleanup_user(effective_username)
    except Exception as exc:
        record_trace("ws_gateway", "WS_CONNECTION_EXCEPTION", str(exc), tb=traceback.format_exc())