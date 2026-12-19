"""
@file database/db.py
@brief SQLite database models, auth helpers, async bcrypt, and dynamic bot meta tracking.
"""

import os
import json
import secrets
import bcrypt
import asyncio
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy import event, text  # type: ignore
from sqlmodel import Field, Session, SQLModel, create_engine, select  # type: ignore

from backend.security import sanitize_username, sanitize_password

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(DB_DIR, "tournament.db")
engine = create_engine(
    f"sqlite:///{DB_FILE}",
    connect_args={"check_same_thread": False, "timeout": 15},
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True)
    email: Optional[str] = Field(default=None, index=True, nullable=True)
    password_hash: Optional[str] = Field(default=None, nullable=True)
    session_token: str = Field(index=True, unique=True)
    is_guest: bool = Field(default=False)
    is_bot: bool = Field(default=False)
    elo: float = Field(default=1200.0, index=True)
    matches_played: int = Field(default=0)
    wins: int = Field(default=0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MatchRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    match_id: str = Field(index=True, unique=True)
    white_username: str = Field(index=True)
    black_username: str = Field(index=True)
    winner: int
    termination_reason: str
    replay_path: str
    timestamp: datetime = Field(default_factory=datetime.utcnow, index=True)


class EloHistory(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True)
    match_id: str = Field(index=True)
    elo_before: float
    elo_after: float
    delta: float
    opponent: str
    result: str
    termination_reason: str
    timestamp: datetime = Field(default_factory=datetime.utcnow, index=True)


class BotMetaProfile(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    meta_id: str = Field(index=True, unique=True)
    tier_assignment: str = Field(default="intermediate", index=True)  # "basic", "intermediate", "advanced"
    is_active: bool = Field(default=True)
    config_json: str = Field(default="{}")
    games_played: int = Field(default=0)
    wins_vs_human: int = Field(default=0)
    losses_vs_human: int = Field(default=0)
    draws_vs_human: int = Field(default=0)
    win_rate: float = Field(default=0.50)
    generation: int = Field(default=1)
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class MetaMatchLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    match_id: str = Field(index=True)
    meta_id: str = Field(index=True)
    bot_tier: str
    bot_color: int
    human_username: str
    bot_won: bool
    is_draw: bool
    ply_count: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


def init_db():
    SQLModel.metadata.create_all(engine)
    seed_bots()
    migrate_meta_pool(force_reset=False)


def seed_bots():
    bot_seeds = [
        {"username": "Novice Bot", "elo": 1000.0},
        {"username": "Intermediate Bot", "elo": 1400.0},
        {"username": "Grandmaster Bot", "elo": 1800.0},
    ]
    with Session(engine) as session:
        for b in bot_seeds:
            existing = session.exec(select(User).where(User.username == b["username"])).first()
            if not existing:
                bot = User(
                    username=b["username"],
                    session_token=f"bot_token_{b['username'].replace(' ', '_')}",
                    is_guest=False,
                    is_bot=True,
                    elo=b["elo"],
                )
                session.add(bot)
        session.commit()


def migrate_meta_pool(force_reset: bool = False) -> int:
    """
    Upgrades BotMetaProfile slots in tournament.db to the SPRT-certified 58-D
    ANCHOR_CHAMPION when existing rows lack the 58-D schema ('mat_vals' / 'dcfr_alpha')
    or when force_reset=True. Preserves User, MatchRecord, and EloHistory data.
    """
    try:
        from backend.meta_manager import (
            ANCHOR_CHAMPION,
            POOL_SIZE,
            TOP_TIER_COUNT,
            MID_TIER_COUNT,
            generate_damped_seed,
        )
    except (ImportError, ModuleNotFoundError):
        from gameplay.backend.meta_manager import (
            ANCHOR_CHAMPION,
            POOL_SIZE,
            TOP_TIER_COUNT,
            MID_TIER_COUNT,
            generate_damped_seed,
        )

    SQLModel.metadata.create_all(engine)
    updated = 0

    with Session(engine) as session:
        profiles = session.exec(select(BotMetaProfile).order_by(BotMetaProfile.meta_id)).all()

        # Seed any missing slots if pool is empty or incomplete
        existing_ids = {m.meta_id for m in profiles}
        for i in range(POOL_SIZE):
            mid = f"meta_{i+1:02d}"
            if mid not in existing_ids:
                tier = (
                    "advanced"
                    if i < TOP_TIER_COUNT
                    else ("intermediate" if i < TOP_TIER_COUNT + MID_TIER_COUNT else "basic")
                )
                cfg = dict(ANCHOR_CHAMPION) if i == 0 else generate_damped_seed(ANCHOR_CHAMPION)
                session.add(
                    BotMetaProfile(
                        meta_id=mid,
                        tier_assignment=tier,
                        config_json=json.dumps(cfg),
                        games_played=0,
                        wins_vs_human=0,
                        losses_vs_human=0,
                        draws_vs_human=0,
                        win_rate=0.50,
                        generation=1,
                        last_updated=datetime.now(timezone.utc),
                    )
                )
                updated += 1

        # Refresh existing profiles if outdated (missing 58-D keys) or force_reset=True
        for m in profiles:
            try:
                parsed = json.loads(m.config_json or "{}")
            except Exception:
                parsed = {}

            is_legacy = ("mat_vals" not in parsed) or ("dcfr_alpha" not in parsed)
            if force_reset or is_legacy:
                cfg = dict(ANCHOR_CHAMPION) if m.meta_id == "meta_01" else generate_damped_seed(ANCHOR_CHAMPION)
                m.config_json = json.dumps(cfg)
                m.games_played = 0
                m.wins_vs_human = 0
                m.losses_vs_human = 0
                m.draws_vs_human = 0
                m.win_rate = 0.50
                m.generation = (m.generation or 1) + 1
                m.last_updated = datetime.now(timezone.utc)
                session.add(m)
                updated += 1

        session.commit()
    return updated


def _sync_hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _sync_check_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))


async def hash_password(password: str) -> str:
    return await asyncio.to_thread(_sync_hash_password, password)


async def check_password(password: str, hashed: str) -> bool:
    return await asyncio.to_thread(_sync_check_password, password, hashed)


def create_guest_user() -> User:
    with Session(engine) as session:
        guest_name = f"Guest_{secrets.token_hex(3)}"
        user = User(
            username=guest_name,
            session_token=secrets.token_hex(32),
            is_guest=True,
            elo=1200.0,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user


async def register_user_async(username: str, password: str, email: Optional[str] = None) -> Optional[User]:
    clean_user = sanitize_username(username)
    clean_pass = sanitize_password(password)
    if not clean_user or not clean_pass:
        return None

    hashed_pw = await hash_password(clean_pass)
    token = secrets.token_hex(32)

    def _db_insert():
        with Session(engine) as session:
            existing = session.exec(select(User).where(User.username.ilike(clean_user))).first()
            if existing:
                return None
            user = User(
                username=clean_user,
                email=email.strip().lower() if email else None,
                password_hash=hashed_pw,
                session_token=token,
                is_guest=False,
                elo=1200.0,
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            return user

    return await asyncio.to_thread(_db_insert)


async def authenticate_user_async(username: str, password: str) -> Optional[User]:
    clean_user = sanitize_username(username)
    clean_pass = sanitize_password(password)
    if not clean_user or not clean_pass:
        return None

    def _db_fetch():
        with Session(engine) as session:
            return session.exec(select(User).where(User.username.ilike(clean_user))).first()

    user = await asyncio.to_thread(_db_fetch)
    if user and user.password_hash:
        matches = await check_password(clean_pass, user.password_hash)
        if matches:
            def _db_update_token(u_id: int):
                with Session(engine) as session:
                    db_u = session.get(User, u_id)
                    if db_u:
                        db_u.session_token = secrets.token_hex(32)
                        session.add(db_u)
                        session.commit()
                        session.refresh(db_u)
                        return db_u
                    return None

            return await asyncio.to_thread(_db_update_token, user.id)
    return None


def get_user_by_token(token: str) -> Optional[User]:
    if not token or len(token) != 64:
        return None
    with Session(engine) as session:
        return session.exec(select(User).where(User.session_token == token)).first()


def get_leaderboard(limit: int = 50) -> List[Dict[str, Any]]:
    clamped_limit = max(1, min(limit, 100))
    with Session(engine) as session:
        users = session.exec(
            select(User)
            .where(User.is_guest == False)
            .order_by(User.elo.desc())
            .limit(clamped_limit)
        ).all()
        return [
            {
                "username": u.username,
                "elo": round(u.elo),
                "wins": u.wins,
                "matches": u.matches_played,
                "is_bot": u.is_bot,
            }
            for u in users
        ]


def get_user_analytics(username: str) -> Dict[str, Any]:
    clean_user = sanitize_username(username)
    if not clean_user:
        return {}
    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == clean_user)).first()
        if not user:
            return {}

        rank = None
        total_ranked = 0
        percentile = 50.0

        if not user.is_guest:
            rank_stmt = text("""
                WITH ranked_users AS (
                    SELECT 
                        username,
                        RANK() OVER (ORDER BY elo DESC) as rnk,
                        COUNT(*) OVER () as total_cnt,
                        PERCENT_RANK() OVER (ORDER BY elo ASC) as pct
                    FROM user
                    WHERE is_guest = 0
                )
                SELECT rnk, total_cnt, pct
                FROM ranked_users
                WHERE username = :uname
            """)
            rank_row = session.execute(rank_stmt, {"uname": user.username}).first()
            if rank_row:
                rank = int(rank_row[0])
                total_ranked = int(rank_row[1])
                percentile = round(float(rank_row[2]) * 100.0, 1)

        elo_records = session.exec(
            select(EloHistory)
            .where(EloHistory.username == clean_user)
            .order_by(EloHistory.timestamp.asc())
        ).all()

        all_elos = [1200.0] + [r.elo_after for r in elo_records]
        peak_elo = round(max(all_elos))
        lowest_elo = round(min(all_elos))

        history_points = [
            {
                "match_id": r.match_id,
                "elo": round(r.elo_after),
                "delta": round(r.delta, 1),
                "opponent": r.opponent,
                "result": r.result,
                "reason": r.termination_reason,
                "date": r.timestamp.isoformat() + "Z",
            }
            for r in elo_records
        ]

        recent_matches = session.exec(
            select(MatchRecord)
            .where((MatchRecord.white_username == clean_user) | (MatchRecord.black_username == clean_user))
            .order_by(MatchRecord.timestamp.desc())
            .limit(10)
        ).all()

        match_logs = []
        for m in recent_matches:
            hist = next((h for h in elo_records if h.match_id == m.match_id), None)
            delta = hist.delta if hist else 0.0
            my_color = "White" if m.white_username == clean_user else "Black"
            opp = m.black_username if my_color == "White" else m.white_username
            res_str = "Draw"
            if m.winner == 0:
                res_str = "Win" if my_color == "White" else "Loss"
            elif m.winner == 1:
                res_str = "Win" if my_color == "Black" else "Loss"

            match_logs.append(
                {
                    "match_id": m.match_id,
                    "opponent": opp,
                    "color": my_color,
                    "result": res_str,
                    "delta": round(delta, 1),
                    "reason": m.termination_reason,
                    "date": m.timestamp.isoformat() + "Z",
                }
            )

        wins = user.wins
        matches_played = user.matches_played
        draw_count = sum(1 for r in elo_records if r.result == "DRAW")
        loss_count = max(0, matches_played - wins - draw_count)
        win_rate = round((wins / matches_played) * 100, 1) if matches_played > 0 else 0.0

        return {
            "username": user.username,
            "elo": round(user.elo),
            "is_guest": user.is_guest,
            "is_bot": user.is_bot,
            "rank": rank,
            "total_ranked": total_ranked,
            "percentile": percentile,
            "peak_elo": peak_elo,
            "lowest_elo": lowest_elo,
            "matches_played": matches_played,
            "wins": wins,
            "losses": loss_count,
            "draws": draw_count,
            "win_rate": win_rate,
            "rating_progression": history_points,
            "match_logs": match_logs,
        }


def get_user_elo(username: str) -> int:
    clean_user = sanitize_username(username)
    if not clean_user:
        return 1200
    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == clean_user)).first()
        return round(user.elo) if user else 1200


def update_match_results(match_id: str, white_user: str, black_user: str, winner: int, reason: str, replay_path: str):
    with Session(engine) as session:
        w_player = session.exec(select(User).where(User.username == white_user)).first()
        b_player = session.exec(select(User).where(User.username == black_user)).first()

        if w_player and b_player:
            w_player.matches_played += 1
            b_player.matches_played += 1

            # Prevent Elo farming via guest/incognito accounts
            is_rated = (not w_player.is_guest) and (not b_player.is_guest)

            if is_rated:
                w_before = w_player.elo
                b_before = b_player.elo
                r_w, r_b = w_player.elo, b_player.elo
                e_w = 1.0 / (1.0 + 10.0 ** ((r_b - r_w) / 400.0))
                e_b = 1.0 - e_w

                s_w = 0.5 if winner == -1 else (1.0 if winner == 0 else 0.0)
                s_b = 0.5 if winner == -1 else (1.0 if winner == 1 else 0.0)

                k_w = 16.0 if w_player.is_bot else 32.0
                k_b = 16.0 if b_player.is_bot else 32.0

                w_delta = k_w * (s_w - e_w)
                b_delta = k_b * (s_b - e_b)

                w_player.elo += w_delta
                b_player.elo += b_delta

                if winner == 0:
                    w_player.wins += 1
                    w_res, b_res = "WIN", "LOSS"
                elif winner == 1:
                    b_player.wins += 1
                    w_res, b_res = "LOSS", "WIN"
                else:
                    w_res, b_res = "DRAW", "DRAW"

                session.add(
                    EloHistory(
                        username=white_user,
                        match_id=match_id,
                        elo_before=round(w_before, 1),
                        elo_after=round(w_player.elo, 1),
                        delta=round(w_delta, 1),
                        opponent=black_user,
                        result=w_res,
                        termination_reason=reason,
                    )
                )

                session.add(
                    EloHistory(
                        username=black_user,
                        match_id=match_id,
                        elo_before=round(b_before, 1),
                        elo_after=round(b_player.elo, 1),
                        delta=round(b_delta, 1),
                        opponent=white_user,
                        result=b_res,
                        termination_reason=reason,
                    )
                )
            else:
                if winner == 0:
                    w_player.wins += 1
                elif winner == 1:
                    b_player.wins += 1

            session.add(w_player)
            session.add(b_player)

        record = MatchRecord(
            match_id=match_id,
            white_username=white_user,
            black_username=black_user,
            winner=winner,
            termination_reason=reason,
            replay_path=replay_path,
        )
        session.add(record)
        session.commit()