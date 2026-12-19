"""
@file backend/config.py
@brief Central configuration, paths, and environment settings.
"""
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
APP_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))

# Inject system directories so database, env, gameplay, and eval modules resolve anywhere
for path in [ROOT_DIR, APP_DIR, BACKEND_DIR]:
    if path and os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
REPLAY_DIR = os.path.join(ROOT_DIR, "Official_games")

BOT_CONFIGS = {
    "basic": {"depth": 2, "samples": 16, "iters": 150, "label": "Novice Bot"},
    "intermediate": {"depth": 3, "samples": 64, "iters": 350, "label": "Intermediate Bot"},
    "advanced": {"depth": 6, "samples": 512, "iters": 3500, "label": "Grandmaster Bot"},
}