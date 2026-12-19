"""
@file backend/routes_html.py
@brief Serves the structural entry HTML documents for the frontend.
"""
import os
from fastapi import APIRouter
from fastapi.responses import HTMLResponse, FileResponse
from backend.config import FRONTEND_DIR

router = APIRouter()

@router.get("/", response_class=HTMLResponse)
async def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

@router.get("/lobby", response_class=HTMLResponse)
async def serve_lobby():
    return FileResponse(os.path.join(FRONTEND_DIR, "lobby.html"))

@router.get("/game", response_class=HTMLResponse)
async def serve_game():
    return FileResponse(os.path.join(FRONTEND_DIR, "game.html"))

@router.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))

@router.get("/leaderboard", response_class=HTMLResponse)
async def serve_leaderboard_alias():
    return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))