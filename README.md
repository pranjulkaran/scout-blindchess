# ScoutBlindchess (POMDP-64)

A fog-of-war chess variant and full-stack AI arena combining a **C++20 imperfect-information search engine** (pybind11), a **hardened FastAPI/WebSocket multiplayer gateway**, an **evolutionary meta-heuristic pool**, and a **quantitative benchmarking & replay suite**.

> **Docs:** [Origin](docs/ORIGIN.md) · [Mathematics & References](docs/MATHEMATICS_AND_REFERENCES.md) · [Engine Reference](docs/ENGINE.md) · [API & WebSocket Spec](docs/API.md) · [Interactive Benchmark Report](docs/scout_benchmark.html)

> *"We must imagine the units moving in real time… like a game of chess being played blindfolded."*  
> Inspired by *Alderamin on the Sky* — read the full design story in **[Project Origin: The Blindfolded General](docs/ORIGIN.md)**.

---

## Core Game Rules

ScoutBlindchess turns chess into a two-phase partially observable game (no check warnings; capture the opponent's King to win):

1. **Reconnaissance Phase (`SCOUT`):** Each turn, select up to **`k` friendly pieces** (`scout_budget`, default **`3`**, live-configurable `1–16`). Scouting reveals every square along that piece's legal movement sightlines.
2. **Action Phase (`MOVE`):** Move any piece you scouted this turn (you may move early before spending all scouts). Capturing the King ends the game immediately (**Regicide**).
3. **Draw Conditions (No Arbitrary Ply Cap):** Games end naturally via **Threefold Repetition**, the **50-Move Rule** (100 half-moves without capture or pawn push), or **Insufficient Material** (bare `K vs K`). An optional `MAX_GAME_PLIES` env var defaults to `0` (unlimited).

---

## System Architecture

```mermaid
flowchart LR
    UI["Frontend (HTML/CSS/JS)<br/>gameplay/frontend/"] <-->|"REST + WS (pomdp-v1)"| API["FastAPI Gateway<br/>gameplay/backend/server.py"]
    API --> MGR["MatchManager & Rooms<br/>gameplay/backend/manager.py · rooms.py"]
    MGR --> ENV["POMDPChessEnv<br/>env/pomdp_env.py"]
    ENV --> CPP["C++20 Engine (pybind11)<br/>pomdp64_engine"]
    MGR --> META["15-Slot Meta Pool<br/>gameplay/backend/meta_manager.py"]
    MGR --> DB[("SQLite WAL<br/>gameplay/database/db.py")]
    MGR --> LOG["ReplayLogger (.json.gz)<br/>eval/replay_logger.py"]
    LOG --> EVAL["EvolutionExtractor & Viewers<br/>BT-MLE · Glicko-2 · Diagnostics"]
```

---

## Key Engine Highlights

- **C++20 Bitboard Core:** Magic bitboards for $O(1)$ sliding attacks, Zobrist hashing, and in-place make/unmake.
- **Auxiliary SIR Particle Filter:** Two-stage APF pre-selection + likelihood weighting, dynamic bank sizing, multi-ply observation ledger validation, post-resampling roughening, and kinematic belief diffusion.
- **Outcome-Coupled Active Sensing (VOI):** Combines normalized Shannon entropy reduction, outcome-divergence utility across belief buckets, belief risk heatmaps, and king/capture-zone heuristics.
- **ISMCTS + GRAVE + Root DCFR:** UCB1-Tuned tree search with $O(1)$ stamped GRAVE sibling updates, tapered PeSTO evaluation with 4–5 ply delta-pruned quiescence, and optimistic Discounted CFR with strategy purification at the root.
- **Empirical Tuning Pipeline:** Maximin Latin Hypercube Sampling (LHS), second-order Ridge interaction analysis, antithetic CRN-SPSA with Polyak-Ruppert averaging, and trinomial Wald SPRT certification (`ANCHOR_CHAMPION`: `47-0-13`, `78.3%` score, `LLR = +3.369`).

---

## Empirical Validation: Why 3 Scouts & No Ply Cap?

From `tests/benchmark/scout_bench_suite.py` (**1,200 uncapped games**, `intermediate` tier `D3-S64-I350`, 200 games per config):

| Scouts (`k`) | Avg Plies | P95 / Max | W / B / D % | Tiles / Scout | Redundant % | Tiles/Turn CV (0–99) | Elo Δ vs `k=3` (`p`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | 28.8 | 56 / 123 | 49.5 / 33.5 / 17.0 | 5.556 | 0.00% | 19.3% | **−304.8** (`0.0000`) |
| `2` | 33.8 | 72 / 107 | 60.0 / 40.0 / 0.0 | 4.618 | 0.04% | 10.7% | **−130.9** (`0.0000`) |
| **`3`** | **40.6** | **76 / 105** | **55.0 / 45.0 / 0.0** | **4.029** | **0.82%** | **4.7%** | **0.0 (baseline)** |
| `4` | 42.0 | 84 / 109 | 50.5 / 49.0 / 0.5 | 3.486 | 3.99% | 5.5% | **+41.9** (`0.0897`) |
| `5` | 48.6 | 88 / 128 | 47.5 / 52.0 / 0.5 | 3.072 | 7.80% | 7.1% | **+59.6** (`0.0162`) |
| `6` | 48.2 | 82 / 128 | 54.0 / 46.0 / 0.0 | 2.755 | 10.95% | 9.3% | **+66.8** (`0.0072`) |

- **No ply cap needed:** **97.0% (1,164 / 1,200)** end naturally by Regicide; only **10 / 1,200 (0.83%)** exceeded ply 100, and **0 / 1,200** exceeded ply 128.
- **Sharp phase transition (`k=1 → 2`):** Threefold draws drop from **17.0%** to **0.0%** once players can separate reconnaissance from execution.
- **Global stability minimum at `k=3`:** Turn-to-turn information inflow stays nearly flat (`12.33–12.91` tiles/turn across plies 20–99; CV = `4.7%`).
- **Clear redundancy knee:** Waste stays under `1%` up through `k=3` (`0.82%`), then jumps **4.9×** at `k=4` (`3.99%`) and **13.4×** at `k=6` (`10.95%`).
- **Slot saturation (`k=6`):** The first 3 scouts deliver **75.7%** of revealed tiles and **87.4%** of enemy-spotting value.
- **Iteration scaling (`k=3`, 100g/pt):** `150 → 350 → 700 → 1400` iterations extend average game length by **+47%** (`34.3 → 50.5` plies) while move latency scales `6.6 → 8.9 → 13.0 → 21.3 ms`.

Full interactive graphs and 64-square spatial heatmaps: **[docs/scout_benchmark.html](docs/scout_benchmark.html)**.

---

## Quickstart

### 1. Build the C++20 Engine
Requires `g++` (C++20), Python 3.10+, and `pybind11`:
```bash
python -m engine.build_engine
```
This compiles `pomdp64_engine.pyd` (Windows) or `pomdp64_engine.so` (Linux/macOS) into the repository root.

### 2. Run the Web Arena
```bash
# Local
export ADMIN_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
python -m gameplay.backend.server
# Open http://localhost:8000
```
Or launch the hardened container with your Docker launch script (bound to `127.0.0.1:8000`).

### 3. Run Benchmarks, Tuning & Replay Analytics
```bash
# Uncapped-ply scout budget + asymmetric Elo + iteration sweep (+ interactive HTML graphs)
python -m tests.benchmark.scout_bench_suite \
  --scouts 1,2,3,4,5,6 --iters-sweep 150,350,700,1400 --pairs 100 --tier intermediate --out-dir docs

# Canonical ladder / belief calibration / system microbenchmarks
python -m tests.benchmark.runner --suite ladder --pairs 50 --save-replays
python -m tests.benchmark.runner --suite belief --max-games 50 --samples 128
python -m tests.benchmark.runner --suite system

# Uncapped compute saturation & Pareto frontier
python -m tests.benchmark.scaling --stage all --pairs 25

# Constrained joint tuning (Maximin LHS -> CRN-SPSA -> Wald SPRT)
python -m tests.benchmark.joint_tuner --mode lhs --candidates 72 --pairs 20
python -m tests.benchmark.joint_tuner --mode spsa --steps 100 --pairs 20 --init-json experiments/joint_tuning_58d/lhs_best.json
python -m tests.benchmark.joint_tuner --mode sprt --init-json experiments/joint_tuning_58d/spsa_checkpoint.json --elo0 0 --elo1 25

# Extract Bradley-Terry MLE & Glicko-2 curves from replays
python -m eval.evolution_extractor --exp experiments/formal_benchmark
```

---

## Repository Structure

```text
├── engine/
│   ├── build_engine.py              # Cross-platform C++20 + pybind11 build script
│   └── src/
│       ├── pomdp64.hpp              # Types, EngineConfig, bitboards, Simulator API
│       ├── pomdp64.cpp              # Auxiliary SIR, VOI scouting, GRAVE, Root DCFR
│       └── bindings.cpp             # pybind11 module & observation tensor generator
├── env/
│   └── pomdp_env.py                 # Authoritative 2-phase POMDP chess environment
├── gameplay/
│   ├── backend/
│   │   ├── server.py                # FastAPI app, logging, security headers, /api/health
│   │   ├── config.py                # Paths, BOT_CONFIGS, live runtime rules store
│   │   ├── security.py              # Origin/subprotocol auth, rate limiters, validation
│   │   ├── manager.py               # Matchmaking queue, rematch, disconnect grace, reaping
│   │   ├── rooms.py                 # MatchRoom / AIMatchRoom, auto-recovery, trace buffer
│   │   ├── meta_manager.py          # 15-slot dynamic meta pool + ANCHOR_CHAMPION
│   │   ├── routes_api.py            # REST endpoints & admin diagnostics/rules
│   │   ├── routes_ws.py             # WebSocket /ws handler & reconnect resumption
│   │   └── routes_html.py           # HTML entry routes
│   ├── database/
│   │   └── db.py                    # SQLModel + SQLite WAL schema & Elo history
│   └── frontend/                    # index, lobby, game, dashboard (HTML/CSS/JS)
├── eval/
│   ├── replay_logger.py             # Compressed .json.gz full-fidelity replay writer
│   ├── evolution_extractor.py       # Bradley-Terry MLE + Glicko-2 replay extractor
│   └── *.html                       # God-view, Evolution Arena, and diagnostics viewers
├── tests/benchmark/
│   ├── runner.py                    # 6-suite canonical evaluation runner
│   ├── metrics.py                   # BT-MLE, Wilson CI, z-test, Brier, Shannon entropy
│   ├── joint_tuner.py               # Maximin LHS + CRN-SPSA + Wald SPRT optimizer
│   ├── scaling.py                   # Uncapped compute saturation & Pareto frontier
│   └── scout_bench_suite.py         # Uncapped-ply scout budget study + HTML report
└── docs/
    ├── ORIGIN.md                    # Design story & 4-layer blueprint
    ├── MATHEMATICS_AND_REFERENCES.md
    ├── ENGINE.md
    ├── API.md
    └── scout_benchmark.html         # Embedded interactive benchmark dashboard
```

---

## Live Admin Controls

With `ADMIN_SECRET_KEY` configured (32+ chars):

```bash
# Inspect recent error/timeout/auto-pass traces
curl -H "X-Admin-Key: $ADMIN_SECRET_KEY" http://127.0.0.1:8000/api/admin/diagnostics

# Dynamically update scout_budget (1–16) or max_game_plies (0 = unlimited) without restart
curl -X POST http://127.0.0.1:8000/api/admin/rules \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: $ADMIN_SECRET_KEY" \
  -d '{"scout_budget": 3, "max_game_plies": 0}'
```

*(Existing matches keep their starting rules; new matches pick up updated rules immediately.)*

---

## Further Reading

- **[Project Origin: The Blindfolded General](docs/ORIGIN.md)** — motivation, fog-of-war constraints, and how the 4-layer blueprint evolved into the current engine.
- **[Mathematics & Academic References](docs/MATHEMATICS_AND_REFERENCES.md)** — full formalizations (POMDP, APF/SIR, VOI scouting, UCB1-Tuned, GRAVE, Root DCFR, LHS/SPSA/SPRT, BT-MLE, Glicko-2) with bibliography.
- **[Engine Reference](docs/ENGINE.md)** — bitboards, `EngineConfig` defaults vs `ANCHOR_CHAMPION`, pybind11 API, and known edge cases.
- **[API & WebSocket Spec](docs/API.md)** — REST endpoints, WS message contracts, rate limits, security headers, and env vars.