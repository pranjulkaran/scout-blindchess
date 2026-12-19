"""
@file backend/routes_api.py
@brief RESTful routes isolating user DB and history transactions with authenticated replay access,
       active-match continuation, live leaderboard metadata, and admin diagnostics traces.
"""
import asyncio
import os
import json
from datetime import datetime, timezone
from fastapi import APIRouter, Body, Query, Header, Depends, HTTPException  # type: ignore
from fastapi.responses import Response, JSONResponse  # type: ignore
from sqlmodel import Session, select  # type: ignore

from database.db import (
    create_guest_user, register_user_async, authenticate_user_async,
    get_user_by_token, get_leaderboard, get_user_analytics,
    engine, MatchRecord, BotMetaProfile,
)
from backend.manager import match_manager
from backend.rooms import DIAGNOSTIC_TRACES
from backend.security import (
    sanitize_username,
    sanitize_password,
    verify_admin_secret,
    HttpIpRateLimiter,
)

router = APIRouter(prefix="/api")

ADMIN_SECRET = os.getenv("ADMIN_SECRET_KEY", "")
auth_rate_limiter = HttpIpRateLimiter(rate=0.5, capacity=10.0)


def _extract_token(query_token: str | None, authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return query_token


@router.post("/auth/guest", dependencies=[Depends(auth_rate_limiter)])
def auth_guest():
    user = create_guest_user()
    return {"token": user.session_token, "username": user.username, "elo": round(user.elo), "is_guest": True}


@router.post("/auth/register", dependencies=[Depends(auth_rate_limiter)])
async def auth_register(payload: dict = Body(...)):
    clean_user = sanitize_username(payload.get("username", ""))
    clean_pass = sanitize_password(payload.get("password", ""))

    if not clean_user:
        raise HTTPException(status_code=400, detail="Invalid username (3-24 alphanumeric characters)")
    if not clean_pass:
        raise HTTPException(status_code=400, detail="Password must be between 6 and 72 characters")

    user = await register_user_async(clean_user, clean_pass)
    if not user:
        raise HTTPException(status_code=400, detail="Username already exists")
    return {"token": user.session_token, "username": user.username, "elo": round(user.elo), "is_guest": False}


@router.post("/auth/login", dependencies=[Depends(auth_rate_limiter)])
async def auth_login(payload: dict = Body(...)):
    clean_user = sanitize_username(payload.get("username", ""))
    clean_pass = sanitize_password(payload.get("password", ""))

    if not clean_user or not clean_pass:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    user = await authenticate_user_async(clean_user, clean_pass)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"token": user.session_token, "username": user.username, "elo": round(user.elo), "is_guest": False}


@router.get("/auth/me")
def auth_me(token: str = Query(...)):
    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session")
    return {"username": user.username, "elo": round(user.elo), "is_guest": user.is_guest}


@router.get("/match/active")
def api_active_match(token: str = Query(None), authorization: str = Header(None)):
    tok = _extract_token(token, authorization)
    if not tok:
        raise HTTPException(status_code=401, detail="Missing session token")
    user = get_user_by_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid session")
    return match_manager.get_active_match_summary(user.username)


@router.get("/leaderboard")
def api_leaderboard(limit: int = Query(50)):
    rows = get_leaderboard(limit)
    return JSONResponse(
        content=rows,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "X-Updated-At": datetime.now(timezone.utc).isoformat(),
        },
    )


@router.get("/user/analytics")
def api_user_analytics(username: str = Query(...)):
    clean_user = sanitize_username(username)
    if not clean_user:
        raise HTTPException(status_code=400, detail="Invalid username format")
    stats = get_user_analytics(clean_user)
    if not stats:
        raise HTTPException(status_code=404, detail="User not found")
    return JSONResponse(
        content=stats,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "X-Updated-At": datetime.now(timezone.utc).isoformat(),
        },
    )


@router.get("/replays/{match_id}")
async def api_get_replay(
    match_id: str,
    token: str = Query(None),
    x_admin_key: str = Header(None),
):
    clean_match_id = match_id.strip()
    if not clean_match_id or len(clean_match_id) > 64:
        raise HTTPException(status_code=400, detail="Invalid match ID format")

    is_admin = verify_admin_secret(x_admin_key, ADMIN_SECRET)
    caller = await asyncio.to_thread(get_user_by_token, token) if token else None
    if not is_admin and not caller:
        raise HTTPException(status_code=401, detail="Authentication required to view replays")

    def _fetch_replay_bytes():
        with Session(engine) as session:
            record = session.exec(select(MatchRecord).where(MatchRecord.match_id == clean_match_id)).first()
            if not record or not os.path.exists(record.replay_path):
                return None, "NOT_FOUND"
            if not is_admin and caller.username not in (record.white_username, record.black_username):
                return None, "FORBIDDEN"
            with open(record.replay_path, "rb") as f:
                return f.read(), "OK"

    gz_bytes, status = await asyncio.to_thread(_fetch_replay_bytes)
    if status == "NOT_FOUND":
        raise HTTPException(status_code=404, detail="Replay not found")
    if status == "FORBIDDEN":
        raise HTTPException(status_code=403, detail="Forbidden: Not a participant in this match")

    return Response(
        content=gz_bytes,
        media_type="application/json",
        headers={
            "Content-Encoding": "gzip",
            "Cache-Control": "no-store, private",
        },
    )


@router.get("/admin/diagnostics", include_in_schema=False)
def api_get_diagnostics(x_admin_key: str = Header(None)):
    """Protected endpoint returning recent gateway/AI error and auto-pass traces."""
    if not verify_admin_secret(x_admin_key, ADMIN_SECRET):
        raise HTTPException(status_code=403, detail="Forbidden: Admin access required")
    traces = list(DIAGNOSTIC_TRACES)
    return {"count": len(traces), "traces": list(reversed(traces))}


@router.get("/admin/meta_pool", include_in_schema=False)
def api_get_meta_pool(x_admin_key: str = Header(None)):
    """Protected inspection endpoint for active meta configurations."""
    if not verify_admin_secret(x_admin_key, ADMIN_SECRET):
        raise HTTPException(status_code=403, detail="Forbidden: Admin access required")

    with Session(engine) as session:
        metas = session.exec(select(BotMetaProfile)).all()
        return [
            {
                "meta_id": m.meta_id,
                "tier": m.tier_assignment,
                "games": m.games_played,
                "wins": m.wins_vs_human,
                "losses": m.losses_vs_human,
                "draws": m.draws_vs_human,
                "win_rate": round(m.win_rate * 100, 1),
                "generation": m.generation,
                "last_updated": m.last_updated.isoformat() + "Z",
                "config": json.loads(m.config_json),
            }
            for m in metas
        ]