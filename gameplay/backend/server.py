"""
@file backend/server.py
@brief Main FastAPI application entry point with structured logging, health checks, and hardened headers.
"""
import os
import sys
import time
import asyncio
import logging
from contextlib import asynccontextmanager
import uvicorn  # type: ignore
from fastapi import FastAPI, Request  # type: ignore
from fastapi.staticfiles import StaticFiles  # type: ignore

# --- LOGGING ---
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("pomdp64.gateway")

# --- PATH INJECTION ---
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# --- LOCAL IMPORTS ---
import backend.config as config
from database.db import init_db
from backend.meta_manager import evolution_daemon
from backend.manager import match_manager
from backend.rooms import DIAGNOSTIC_TRACES

# Routers
from backend.routes_html import router as html_router
from backend.routes_api import router as api_router
from backend.routes_ws import router as ws_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("Database initialized; starting background meta evolution daemon.")
    daemon_task = asyncio.create_task(evolution_daemon.start())
    yield
    logger.info("Shutting down POMDP-64 gateway...")
    evolution_daemon.running = False
    daemon_task.cancel()


app = FastAPI(title="POMDP-64 Arena Gateway", lifespan=lifespan)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if request.url.path.startswith(("/api", "/game", "/lobby", "/dashboard", "/leaderboard")):
        response.headers["Cache-Control"] = "no-store, private, max-age=0"
    return response


@app.get("/api/health")
async def api_health():
    return {
        "status": "ok",
        "active_rooms": sum(1 for r in match_manager.active_rooms.values() if r.active),
        "queue_size": len(match_manager.waiting_queue),
        "recent_traces": len(DIAGNOSTIC_TRACES),
        "timestamp": time.time(),
    }


# Ensure system directories exist
os.makedirs(config.ASSETS_DIR, exist_ok=True)
os.makedirs(config.FRONTEND_DIR, exist_ok=True)
os.makedirs(config.REPLAY_DIR, exist_ok=True)

# Mount Static File Servers
app.mount("/assets", StaticFiles(directory=config.ASSETS_DIR), name="assets")
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="frontend_static")

# Attach API and WebSocket routers
app.include_router(html_router)
app.include_router(api_router)
app.include_router(ws_router)

if __name__ == "__main__":
    logger.info("POMDP-64 Modular Gateway running on 0.0.0.0:8000")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1",
        limit_concurrency=200,
        timeout_keep_alive=5,
    )