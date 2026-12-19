#!/usr/bin/env python3
"""
@file tests/benchmark/scout_bench_suite.py
@brief Standalone offline benchmark & interactive HTML visualization suite for:
         - Uncapped-ply games (Regicide / Threefold / 50-Move Rule / Bare K vs K)
         - Dynamic scout_budget sweeps (dynamics, marginal saturation, asymmetric Elo)
         - Optional MCTS/DCFR iteration scaling sweeps
         - Ply-bucketed latency & phase telemetry (detects late-game diffusion spikes)
         - 64-square spatial heatmaps (scout origins & capture/regicide zones)
       Zero server modifications required. Only depends on numpy + standard library.
"""

import os
import sys
import json
import time
import math
import random
import argparse
import statistics
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pomdp64_engine as p64
from env.pomdp_env import POMDPChessEnv
from gameplay.backend.config import BOT_CONFIGS
from gameplay.backend.meta_manager import ANCHOR_CHAMPION
from tests.benchmark.runner import AgentSpec, configure_simulator
from tests.benchmark.metrics import wilson_interval, two_sided_z_pvalue

PIECE_WEIGHTS = (1, 3, 3, 5, 9)
PLY_BUCKETS = [(0, 19), (20, 39), (40, 59), (60, 79), (80, 99), (100, 119), (120, 199), (200, 99999)]


def _popcount(x: int) -> int:
    v = int(x)
    return v.bit_count() if hasattr(v, "bit_count") else bin(v).count("1")


def _bucket_label(ply: int) -> str:
    for lo, hi in PLY_BUCKETS:
        if lo <= ply <= hi:
            return f"{lo}+" if hi >= 99999 else f"{lo}-{hi}"
    return "200+"


def _bucket_order() -> List[str]:
    return [f"{lo}+" if hi >= 99999 else f"{lo}-{hi}" for lo, hi in PLY_BUCKETS]


def _score_to_elo(p: float) -> float:
    clamped = max(1e-3, min(1.0 - 1e-3, p))
    return -400.0 * math.log10((1.0 / clamped) - 1.0)


def _is_bare_kings(env: POMDPChessEnv) -> bool:
    if _popcount(env.state.white_occ | env.state.black_occ) > 2:
        return False
    return (
        env.sim.get_piece_counts(env.state, 0) == [0, 0, 0, 0, 0]
        and env.sim.get_piece_counts(env.state, 1) == [0, 0, 0, 0, 0]
    )


def _material_score(env: POMDPChessEnv, color: int) -> int:
    counts = env.sim.get_piece_counts(env.state, color)
    return sum(c * w for c, w in zip(counts, PIECE_WEIGHTS))


def _make_spec(name: str, depth: int, samples: int, iters: int) -> AgentSpec:
    return AgentSpec(
        name=name,
        depth=int(depth),
        samples=int(samples),
        iters=int(iters),
        is_random=False,
        params=dict(ANCHOR_CHAMPION),
    )


@dataclass
class GameRecord:
    scout_w: int
    scout_b: int
    iters: int
    winner: int                  # 0: W, 1: B, -1: Draw
    reason: str                  # REGICIDE | THREEFOLD | 50_MOVE_RULE | BARE_KINGS | SAFETY_CAP
    plies: int
    duration_s: float
    scouts_total: int = 0
    scouts_redundant: int = 0
    tiles_cleared: int = 0
    enemies_spotted: int = 0
    captures: int = 0
    passes: int = 0
    move_ms_all: List[float] = field(default_factory=list)
    scout_ms_all: List[float] = field(default_factory=list)
    # Per-slot discovery: slot_idx -> [tiles_sum, spots_sum, count]
    slot_stats: Dict[int, List[int]] = field(default_factory=dict)
    # Per-ply bucket stats: label -> [move_ms_sum, move_n, tiles_sum, caps_sum, pieces_sum, mat_diff_sum]
    bucket_stats: Dict[str, List[float]] = field(default_factory=dict)
    # 64-square heatmaps
    scout_heat: List[int] = field(default_factory=lambda: [0] * 64)
    capture_heat: List[int] = field(default_factory=lambda: [0] * 64)
    regicide_heat: List[int] = field(default_factory=lambda: [0] * 64)


def _play_game(args: Tuple[AgentSpec, AgentSpec, int, int, int, int]) -> GameRecord:
    spec_w, spec_b, scouts_w, scouts_b, seed, safety_max_plies = args
    random.seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    env = POMDPChessEnv(scout_budget=scouts_w)
    env.reset()

    sim_w = p64.Simulator()
    sim_b = p64.Simulator()
    sim_w.reset_deduction()
    sim_b.reset_deduction()
    configure_simulator(sim_w, spec_w)
    configure_simulator(sim_b, spec_b)

    rec = GameRecord(
        scout_w=scouts_w,
        scout_b=scouts_b,
        iters=spec_w.iters,
        winner=-1,
        reason="SAFETY_CAP",
        plies=0,
        duration_s=0.0,
    )

    ply = 0
    halfmove_clock = 0

    while safety_max_plies <= 0 or ply < safety_max_plies:
        turn = env.current_turn
        spec = spec_w if turn == 0 else spec_b
        sim = sim_w if turn == 0 else sim_b
        budget = scouts_w if turn == 0 else scouts_b
        env.scout_budget = budget

        b_key = _bucket_label(ply)
        b_arr = rec.bucket_stats.setdefault(b_key, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # 1. SCOUT PHASE
        turn_tiles = 0
        for slot_idx in range(budget):
            friendly = env.get_friendly_squares()
            legal_scouts = [
                sq for sq in friendly
                if sq not in env.scouted_origins and len(env.sim.get_scouted_moves(env.state, sq)) > 0
            ]
            if not legal_scouts:
                break

            ts0 = time.perf_counter()
            chosen_scout = sim.select_ai_scout(
                env.state, turn, int(env.active_visibility),
                list(env.scouted_origins), legal_scouts, ply,
            )
            rec.scout_ms_all.append((time.perf_counter() - ts0) * 1000.0)

            vis_before = int(env.active_visibility)
            _, spotted = env.execute_scout(chosen_scout)
            vis_after = int(env.active_visibility)
            new_tiles = _popcount(vis_after & ~vis_before)
            spotted_i = int(spotted)

            rec.scouts_total += 1
            rec.tiles_cleared += new_tiles
            rec.enemies_spotted += spotted_i
            turn_tiles += new_tiles
            if new_tiles == 0:
                rec.scouts_redundant += 1
            if 0 <= chosen_scout < 64:
                rec.scout_heat[chosen_scout] += 1

            s_arr = rec.slot_stats.setdefault(slot_idx, [0, 0, 0])
            s_arr[0] += new_tiles
            s_arr[1] += spotted_i
            s_arr[2] += 1

        # 2. MOVE PHASE
        if not env.has_valid_scouted_moves():
            env.pass_turn_on_no_moves()
            rec.passes += 1
            ply += 1
            halfmove_clock += 1
            if env.sim.is_threefold_repetition():
                rec.reason = "THREEFOLD"
                break
            if halfmove_clock >= 100:
                rec.reason = "50_MOVE_RULE"
                break
            continue

        candidates = [m for moves in env.scouted_paths.values() for m in moves]
        if not candidates:
            env.pass_turn_on_no_moves()
            rec.passes += 1
            ply += 1
            halfmove_clock += 1
            continue

        engine_seed = (seed * 10007 + ply * 37 + turn) & 0xFFFFFFFFFFFFFFFF
        tm0 = time.perf_counter()
        chosen_move = sim.select_ai_move(
            env.state, turn, int(env.active_visibility),
            candidates, spec.depth, spec.samples, ply, engine_seed,
        )
        mv_ms = (time.perf_counter() - tm0) * 1000.0
        rec.move_ms_all.append(mv_ms)

        was_pawn = env.sim.get_piece_type_at(env.state, chosen_move.from_sq) == 0
        occ_before = int(env.state.white_occ | env.state.black_occ)
        pieces_before = _popcount(occ_before)

        _, terminated, step_info = env.execute_move(chosen_move.from_sq, chosen_move.to_sq)
        ply += 1

        occ_after = int(env.state.white_occ | env.state.black_occ)
        pieces_after = _popcount(occ_after)
        was_capture = pieces_after < pieces_before
        if was_capture:
            rec.captures += 1
            if 0 <= chosen_move.to_sq < 64:
                rec.capture_heat[chosen_move.to_sq] += 1
        halfmove_clock = 0 if (was_pawn or was_capture) else (halfmove_clock + 1)

        mat_diff = abs(_material_score(env, 0) - _material_score(env, 1))
        b_arr[0] += mv_ms
        b_arr[1] += 1.0
        b_arr[2] += turn_tiles
        b_arr[3] += 1.0 if was_capture else 0.0
        b_arr[4] += pieces_after
        b_arr[5] += mat_diff

        if terminated:
            rec.winner = turn
            rec.reason = "REGICIDE"
            if 0 <= chosen_move.to_sq < 64:
                rec.regicide_heat[chosen_move.to_sq] += 1
            break
        if step_info.get("threefold_repetition"):
            rec.winner = -1
            rec.reason = "THREEFOLD"
            break
        if _is_bare_kings(env):
            rec.winner = -1
            rec.reason = "BARE_KINGS"
            break
        if halfmove_clock >= 100:
            rec.winner = -1
            rec.reason = "50_MOVE_RULE"
            break

    rec.plies = ply
    rec.duration_s = time.perf_counter() - t0
    return rec


def _aggregate_dynamics(records: List[GameRecord], scout_budget: int, iters: int) -> Dict[str, Any]:
    n = max(1, len(records))
    plies = [r.plies for r in records]
    w_wins = sum(1 for r in records if r.winner == 0)
    b_wins = sum(1 for r in records if r.winner == 1)
    draws = sum(1 for r in records if r.winner == -1)

    reasons: Dict[str, int] = {}
    for r in records:
        reasons[r.reason] = reasons.get(r.reason, 0) + 1

    all_mv_ms = [x for r in records for x in r.move_ms_all]
    all_sc_ms = [x for r in records for x in r.scout_ms_all]
    tot_scouts = max(1, sum(r.scouts_total for r in records))
    tot_tiles = sum(r.tiles_cleared for r in records)
    tot_spots = sum(r.enemies_spotted for r in records)
    tot_red = sum(r.scouts_redundant for r in records)

    # Marginal scout saturation curve
    slot_agg: Dict[int, List[int]] = {}
    for r in records:
        for slot, arr in r.slot_stats.items():
            dst = slot_agg.setdefault(slot, [0, 0, 0])
            dst[0] += arr[0]
            dst[1] += arr[1]
            dst[2] += arr[2]
    marginal_curve = []
    for slot in sorted(slot_agg.keys()):
        t_sum, sp_sum, cnt = slot_agg[slot]
        marginal_curve.append({
            "slot": slot + 1,
            "tiles_avg": round(t_sum / max(1, cnt), 3),
            "spot_pct": round(sp_sum / max(1, cnt) * 100.0, 2),
            "samples": cnt,
        })

    # Ply-bucketed latency & game-phase evolution
    bucket_agg: Dict[str, List[float]] = {}
    for r in records:
        for bk, arr in r.bucket_stats.items():
            dst = bucket_agg.setdefault(bk, [0.0] * 6)
            for i in range(6):
                dst[i] += arr[i]
    phase_curves = []
    for bk in _bucket_order():
        if bk not in bucket_agg or bucket_agg[bk][1] <= 0:
            continue
        ms_s, mn, tl_s, cp_s, pc_s, md_s = bucket_agg[bk]
        phase_curves.append({
            "bucket": bk,
            "moves": int(mn),
            "avg_move_ms": round(ms_s / mn, 2),
            "avg_tiles_per_turn": round(tl_s / mn, 2),
            "capture_rate_pct": round(cp_s / mn * 100.0, 2),
            "avg_pieces": round(pc_s / mn, 2),
            "avg_mat_diff": round(md_s / mn, 2),
        })

    # Spatial heatmaps
    scout_heat = [0] * 64
    capture_heat = [0] * 64
    regicide_heat = [0] * 64
    for r in records:
        for i in range(64):
            scout_heat[i] += r.scout_heat[i]
            capture_heat[i] += r.capture_heat[i]
            regicide_heat[i] += r.regicide_heat[i]

    # Simple game-length histogram
    bins = [(0, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 150), (151, 200), (201, 99999)]
    hist = []
    for lo, hi in bins:
        lbl = f"{lo}+" if hi >= 99999 else f"{lo}-{hi}"
        hist.append({"bin": lbl, "count": sum(1 for p in plies if lo <= p <= hi)})

    return {
        "scout_budget": scout_budget,
        "iters": iters,
        "games": len(records),
        "avg_plies": round(float(np.mean(plies)), 2),
        "median_plies": round(float(statistics.median(plies)), 1),
        "p95_plies": round(float(np.percentile(plies, 95)), 1),
        "max_plies": int(max(plies)),
        "avg_duration_s": round(float(np.mean([r.duration_s for r in records])), 2),
        "avg_captures": round(float(np.mean([r.captures for r in records])), 2),
        "avg_passes": round(float(np.mean([r.passes for r in records])), 2),
        "white_win_pct": round(w_wins / n * 100.0, 2),
        "black_win_pct": round(b_wins / n * 100.0, 2),
        "draw_pct": round(draws / n * 100.0, 2),
        "reasons": reasons,
        "tiles_per_scout": round(tot_tiles / tot_scouts, 3),
        "spot_pct": round(tot_spots / tot_scouts * 100.0, 2),
        "redundant_pct": round(tot_red / tot_scouts * 100.0, 2),
        "avg_move_ms": round(float(np.mean(all_mv_ms)), 2) if all_mv_ms else 0.0,
        "p95_move_ms": round(float(np.percentile(all_mv_ms, 95)), 2) if all_mv_ms else 0.0,
        "avg_scout_ms": round(float(np.mean(all_sc_ms)), 2) if all_sc_ms else 0.0,
        "marginal_curve": marginal_curve,
        "phase_curves": phase_curves,
        "length_hist": hist,
        "scout_heat": scout_heat,
        "capture_heat": capture_heat,
        "regicide_heat": regicide_heat,
    }


def _generate_html_report(payload: Dict[str, Any], out_path: str):
    html_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>POMDP-64 Scout & Uncapped-Ply Benchmark Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
:root{--bg:#0c0d10;--card:#14161b;--card2:#1b1e25;--border:rgba(255,255,255,.09);--text:#f3f4f6;--muted:#8f96a3;--green:#22c55e;--blue:#38bdf8;--amber:#f59e0b;--red:#ef4444;--purple:#a78bfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,sans-serif;padding:20px 24px 40px}
.wrap{max-width:1360px;margin:0 auto;display:flex;flex-direction:column;gap:18px}
header{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px 22px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
header h1{margin:0;font-size:1.3rem;letter-spacing:-.02em}
header p{margin:4px 0 0;font-size:.82rem;color:var(--muted)}
.badge{font-size:.74rem;font-weight:700;padding:5px 10px;border-radius:999px;background:rgba(34,197,94,.14);color:#86efac;border:1px solid rgba(34,197,94,.3)}
.tabs{display:flex;gap:8px;flex-wrap:wrap;border-bottom:1px solid var(--border);padding-bottom:8px}
.tab{background:transparent;border:1px solid transparent;color:var(--muted);padding:8px 14px;border-radius:9px;font-weight:650;font-size:.84rem;cursor:pointer}
.tab:hover{color:var(--text)}
.tab.active{background:var(--card);border-color:var(--border);color:var(--text)}
.pane{display:none;flex-direction:column;gap:16px}
.pane.active{display:flex}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px 18px}
.card h3{margin:0 0 12px;font-size:.9rem;color:#cbd5e1;display:flex;justify-content:space-between;align-items:center}
.chart-box{position:relative;height:280px;width:100%}
table{width:100%;border-collapse:collapse;font-size:.84rem}
th,td{padding:9px 10px;border-bottom:1px solid rgba(255,255,255,.06);text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-size:.74rem;text-transform:uppercase;letter-spacing:.05em}
select{background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:.82rem}
.heat-grid{display:grid;grid-template-columns:repeat(8,1fr);gap:2px;max-width:360px;margin:0 auto}
.heat-cell{aspect-ratio:1/1;border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.85);position:relative}
.muted{color:var(--muted);font-size:.8rem}
.ok{color:#86efac}.bad{color:#fca5a5}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>POMDP-64 Scout &amp; Uncapped-Ply Benchmark</h1>
      <p id="meta-line"></p>
    </div>
    <span class="badge" id="cap-badge"></span>
  </header>

  <nav class="tabs">
    <button class="tab active" onclick="showTab(event,'overview')">Overview &amp; Length</button>
    <button class="tab" onclick="showTab(event,'scouting')">Scout Efficiency &amp; Saturation</button>
    <button class="tab" onclick="showTab(event,'elo')">Asymmetric Elo</button>
    <button class="tab" onclick="showTab(event,'phases')">Phase &amp; Late-Game Latency</button>
    <button class="tab" id="tab-btn-iters" onclick="showTab(event,'iters')">Iteration Sweep</button>
    <button class="tab" onclick="showTab(event,'heatmaps')">Spatial Heatmaps</button>
  </nav>

  <section id="pane-overview" class="pane active">
    <div class="grid2">
      <div class="card"><h3>Game Length vs Scout Budget (Plies)</h3><div class="chart-box"><canvas id="c-length"></canvas></div></div>
      <div class="card"><h3>Termination Reason Breakdown (%)</h3><div class="chart-box"><canvas id="c-reasons"></canvas></div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Color Asymmetry: White vs Black vs Draw (%)</h3><div class="chart-box"><canvas id="c-color"></canvas></div></div>
      <div class="card"><h3>Game-Length Distribution <select id="hist-sel" onchange="drawHist()"></select></h3><div class="chart-box"><canvas id="c-hist"></canvas></div></div>
    </div>
    <div class="card">
      <h3>Dynamics Summary Table</h3>
      <div style="overflow-x:auto"><table id="t-dyn"></table></div>
    </div>
  </section>

  <section id="pane-scouting" class="pane">
    <div class="grid2">
      <div class="card"><h3>Tiles / Scout &amp; Redundant % vs Budget</h3><div class="chart-box"><canvas id="c-eff"></canvas></div></div>
      <div class="card"><h3>Enemy Spot Rate (%) vs Budget</h3><div class="chart-box"><canvas id="c-spot"></canvas></div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Marginal Saturation Curve (Scout #1 .. #K)</h3><div class="chart-box"><canvas id="c-marginal-tiles"></canvas></div></div>
      <div class="card"><h3>Marginal Enemy Spot % by Scout Slot</h3><div class="chart-box"><canvas id="c-marginal-spot"></canvas></div></div>
    </div>
  </section>

  <section id="pane-elo" class="pane">
    <div class="grid2">
      <div class="card"><h3>Elo Delta vs Baseline Scouts</h3><div class="chart-box"><canvas id="c-elo"></canvas></div></div>
      <div class="card"><h3>Asymmetric Matchup Table</h3><div style="overflow-x:auto"><table id="t-elo"></table></div></div>
    </div>
  </section>

  <section id="pane-phases" class="pane">
    <div class="grid2">
      <div class="card"><h3>Avg Move Latency (ms) by Ply Bucket</h3><div class="chart-box"><canvas id="c-lat-ply"></canvas></div></div>
      <div class="card"><h3>Avg Pieces Remaining by Ply Bucket</h3><div class="chart-box"><canvas id="c-pieces-ply"></canvas></div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Avg Tiles Cleared/Turn by Ply Bucket</h3><div class="chart-box"><canvas id="c-tiles-ply"></canvas></div></div>
      <div class="card"><h3>Move &amp; Scout Latency vs Scout Budget (ms)</h3><div class="chart-box"><canvas id="c-lat-budget"></canvas></div></div>
    </div>
  </section>

  <section id="pane-iters" class="pane">
    <div class="grid2">
      <div class="card"><h3>Avg Move Latency (ms) vs MCTS Iterations</h3><div class="chart-box"><canvas id="c-iter-lat"></canvas></div></div>
      <div class="card"><h3>Avg Plies &amp; Regicide % vs MCTS Iterations</h3><div class="chart-box"><canvas id="c-iter-len"></canvas></div></div>
    </div>
    <div class="card"><h3>Iteration Sweep Summary</h3><div style="overflow-x:auto"><table id="t-iters"></table></div></div>
  </section>

  <section id="pane-heatmaps" class="pane">
    <div class="card">
      <h3>64-Square Spatial Heatmaps <select id="heat-sel" onchange="drawHeatmaps()"></select></h3>
      <div class="grid3">
        <div><p class="muted" style="text-align:center">Scout Origin Density</p><div id="h-scout" class="heat-grid"></div></div>
        <div><p class="muted" style="text-align:center">Capture Locations</p><div id="h-cap" class="heat-grid"></div></div>
        <div><p class="muted" style="text-align:center">Regicide Locations</p><div id="h-reg" class="heat-grid"></div></div>
      </div>
    </div>
  </section>
</div>

<script>
const D = %%PAYLOAD_JSON%%;
const PALETTE = ['#22c55e','#38bdf8','#f59e0b','#a78bfa','#f472b6','#fb7185','#2dd4bf','#60a5fa'];
const OPT = {
  responsive:true, maintainAspectRatio:false,
  plugins:{legend:{labels:{color:'#cbd5e1',font:{size:11}}}},
  scales:{x:{ticks:{color:'#8f96a3'},grid:{color:'rgba(255,255,255,.05)'}},y:{ticks:{color:'#8f96a3'},grid:{color:'rgba(255,255,255,.05)'}}}
};
let histChart = null;

function showTab(e, id){
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.pane').forEach(p=>p.classList.remove('active'));
  e.target.classList.add('active');
  document.getElementById('pane-'+id).classList.add('active');
}

function mkChart(id, cfg){ return new Chart(document.getElementById(id).getContext('2d'), cfg); }

const dyn = (D.dynamics || []);
const labels = dyn.map(d => `${d.scout_budget} scouts`);
const files = ['a','b','c','d','e','f','g','h'];

document.getElementById('meta-line').textContent =
  `Tier: ${D.meta.tier} (D${D.meta.depth}-S${D.meta.samples}-I${D.meta.iters}) · ${D.meta.pairs*2} games/config · Generated ${D.meta.generated_at}`;
document.getElementById('cap-badge').textContent =
  D.meta.safety_max_plies > 0 ? `Safety Cap: ${D.meta.safety_max_plies} plies` : 'UNCAPPED PLIES (Natural Rules)';

if(dyn.length){
  mkChart('c-length', {type:'line', data:{labels, datasets:[
    {label:'Avg Plies', data:dyn.map(d=>d.avg_plies), borderColor:'#22c55e', tension:.25},
    {label:'Median Plies', data:dyn.map(d=>d.median_plies), borderColor:'#38bdf8', borderDash:[5,4], tension:.25},
    {label:'P95 Plies', data:dyn.map(d=>d.p95_plies), borderColor:'#f59e0b', tension:.25},
    {label:'Max Plies', data:dyn.map(d=>d.max_plies), borderColor:'#ef4444', tension:.25}
  ]}, options:OPT});

  const reasonKeys = ['REGICIDE','THREEFOLD','50_MOVE_RULE','BARE_KINGS','SAFETY_CAP'];
  const reasonColors = {'REGICIDE':'#22c55e','THREEFOLD':'#38bdf8','50_MOVE_RULE':'#f59e0b','BARE_KINGS':'#a78bfa','SAFETY_CAP':'#ef4444'};
  mkChart('c-reasons', {type:'bar', data:{labels, datasets:reasonKeys.map(k=>({
    label:k, backgroundColor:reasonColors[k],
    data:dyn.map(d => +(((d.reasons[k]||0)/Math.max(1,d.games))*100).toFixed(1))
  }))}, options:{...OPT, scales:{x:{...OPT.scales.x,stacked:true},y:{...OPT.scales.y,stacked:true,max:100}}}});

  mkChart('c-color', {type:'bar', data:{labels, datasets:[
    {label:'White Win %', data:dyn.map(d=>d.white_win_pct), backgroundColor:'#e2e8f0'},
    {label:'Black Win %', data:dyn.map(d=>d.black_win_pct), backgroundColor:'#475569'},
    {label:'Draw %', data:dyn.map(d=>d.draw_pct), backgroundColor:'#38bdf8'}
  ]}, options:OPT});

  // Efficiency & Spot
  mkChart('c-eff', {type:'line', data:{labels, datasets:[
    {label:'Tiles / Scout', data:dyn.map(d=>d.tiles_per_scout), borderColor:'#22c55e', yAxisID:'y', tension:.25},
    {label:'Redundant Scout %', data:dyn.map(d=>d.redundant_pct), borderColor:'#ef4444', yAxisID:'y1', tension:.25}
  ]}, options:{...OPT, scales:{x:OPT.scales.x, y:{...OPT.scales.y,position:'left'}, y1:{...OPT.scales.y,position:'right',grid:{drawOnChartArea:false}}}}});

  mkChart('c-spot', {type:'bar', data:{labels, datasets:[
    {label:'Enemy Spot % / Scout', data:dyn.map(d=>d.spot_pct), backgroundColor:'#38bdf8'}
  ]}, options:OPT});

  // Marginal Saturation Curves
  const maxSlot = Math.max(...dyn.flatMap(d => d.marginal_curve.map(m => m.slot)), 1);
  const slotLabels = Array.from({length:maxSlot}, (_,i)=>`Scout #${i+1}`);
  mkChart('c-marginal-tiles', {type:'line', data:{labels:slotLabels, datasets:dyn.map((d,i)=>({
    label:`Budget ${d.scout_budget}`, borderColor:PALETTE[i%PALETTE.length], tension:.25, spanGaps:false,
    data:slotLabels.map((_,s)=>{const x=d.marginal_curve.find(m=>m.slot===s+1); return x?x.tiles_avg:null;})
  }))}, options:OPT});
  mkChart('c-marginal-spot', {type:'line', data:{labels:slotLabels, datasets:dyn.map((d,i)=>({
    label:`Budget ${d.scout_budget}`, borderColor:PALETTE[i%PALETTE.length], tension:.25, spanGaps:false,
    data:slotLabels.map((_,s)=>{const x=d.marginal_curve.find(m=>m.slot===s+1); return x?x.spot_pct:null;})
  }))}, options:OPT});

  // Dynamics Table
  const tdyn = document.getElementById('t-dyn');
  tdyn.innerHTML = '<thead><tr><th>Scouts</th><th>Avg Plies</th><th>P95 / Max</th><th>W / B / D %</th><th>Tiles/Sc</th><th>Spot %</th><th>Redund %</th><th>Move ms (P95)</th></tr></thead><tbody>' +
    dyn.map(d=>`<tr><td><b>${d.scout_budget}</b></td><td>${d.avg_plies}</td><td>${d.p95_plies} / ${d.max_plies}</td><td>${d.white_win_pct} / ${d.black_win_pct} / ${d.draw_pct}</td><td>${d.tiles_per_scout}</td><td>${d.spot_pct}%</td><td>${d.redundant_pct}%</td><td>${d.avg_move_ms} (${d.p95_move_ms})</td></tr>`).join('') + '</tbody>';

  // Phase & Latency by ply bucket
  const allBuckets = Array.from(new Set(dyn.flatMap(d => d.phase_curves.map(p => p.bucket))));
  mkChart('c-lat-ply', {type:'line', data:{labels:allBuckets, datasets:dyn.map((d,i)=>({
    label:`${d.scout_budget} scouts`, borderColor:PALETTE[i%PALETTE.length], tension:.25,
    data:allBuckets.map(bk=>{const x=d.phase_curves.find(p=>p.bucket===bk); return x?x.avg_move_ms:null;})
  }))}, options:OPT});
  mkChart('c-pieces-ply', {type:'line', data:{labels:allBuckets, datasets:dyn.map((d,i)=>({
    label:`${d.scout_budget} scouts`, borderColor:PALETTE[i%PALETTE.length], tension:.25,
    data:allBuckets.map(bk=>{const x=d.phase_curves.find(p=>p.bucket===bk); return x?x.avg_pieces:null;})
  }))}, options:OPT});
  mkChart('c-tiles-ply', {type:'line', data:{labels:allBuckets, datasets:dyn.map((d,i)=>({
    label:`${d.scout_budget} scouts`, borderColor:PALETTE[i%PALETTE.length], tension:.25,
    data:allBuckets.map(bk=>{const x=d.phase_curves.find(p=>p.bucket===bk); return x?x.avg_tiles_per_turn:null;})
  }))}, options:OPT});
  mkChart('c-lat-budget', {type:'bar', data:{labels, datasets:[
    {label:'Avg Move ms', data:dyn.map(d=>d.avg_move_ms), backgroundColor:'#38bdf8'},
    {label:'P95 Move ms', data:dyn.map(d=>d.p95_move_ms), backgroundColor:'#f59e0b'},
    {label:'Avg Scout ms', data:dyn.map(d=>d.avg_scout_ms), backgroundColor:'#22c55e'}
  ]}, options:OPT});

  // Selectors
  const hs = document.getElementById('hist-sel');
  const hts = document.getElementById('heat-sel');
  dyn.forEach((d,i)=>{
    hs.add(new Option(`${d.scout_budget} scouts`, i));
    hts.add(new Option(`${d.scout_budget} scouts`, i));
  });
  drawHist();
  drawHeatmaps();
}

function drawHist(){
  const d = dyn[Number(document.getElementById('hist-sel').value)||0];
  if(!d) return;
  if(histChart) histChart.destroy();
  histChart = mkChart('c-hist', {type:'bar', data:{labels:d.length_hist.map(x=>x.bin), datasets:[
    {label:`Games (${d.scout_budget} scouts)`, data:d.length_hist.map(x=>x.count), backgroundColor:'#a78bfa'}
  ]}, options:OPT});
}

function renderHeat(elId, arr, rgb){
  const el = document.getElementById(elId); el.innerHTML = '';
  const mx = Math.max(...arr, 1);
  for(let r=7; r>=0; r--){
    for(let f=0; f<8; f++){
      const sq = r*8 + f;
      const v = arr[sq] || 0;
      const intensity = v / mx;
      const cell = document.createElement('div');
      cell.className = 'heat-cell';
      cell.title = `${files[f]}${r+1}: ${v}`;
      cell.style.background = v > 0
        ? `rgba(${rgb}, ${(0.18 + intensity*0.82).toFixed(2)})`
        : ((r+f)%2===0 ? '#1b1e25' : '#252933');
      cell.textContent = v > 0 ? v : '';
      el.appendChild(cell);
    }
  }
}

function drawHeatmaps(){
  const d = dyn[Number(document.getElementById('heat-sel').value)||0];
  if(!d) return;
  renderHeat('h-scout', d.scout_heat, '56,189,248');
  renderHeat('h-cap', d.capture_heat, '245,158,11');
  renderHeat('h-reg', d.regicide_heat, '239,68,68');
}

// Asymmetric Elo
const cross = D.cross || [];
if(cross.length){
  mkChart('c-elo', {type:'bar', data:{labels:cross.map(c=>`${c.scouts_k} vs ${c.baseline}`), datasets:[
    {label:'Elo Delta', data:cross.map(c=>c.elo_delta), backgroundColor:cross.map(c=>c.elo_delta>=0?'#22c55e':'#ef4444')}
  ]}, options:OPT});
  document.getElementById('t-elo').innerHTML =
    '<thead><tr><th>Matchup</th><th>W-D-L</th><th>Score %</th><th>95% CI</th><th>Elo Δ</th><th>p-val</th></tr></thead><tbody>' +
    cross.map(c=>`<tr><td><b>${c.scouts_k} vs ${c.baseline}</b></td><td>${c.wins}-${c.draws}-${c.losses}</td><td>${c.score_pct}%</td><td>[${c.ci_low_pct}%, ${c.ci_high_pct}%]</td><td class="${c.elo_delta>=0?'ok':'bad'}">${c.elo_delta>0?'+':''}${c.elo_delta}</td><td>${c.p_value}</td></tr>`).join('') + '</tbody>';
}

// Iteration Sweep
const iters = D.iters_sweep || [];
if(!iters.length){
  document.getElementById('tab-btn-iters').style.display = 'none';
} else {
  const il = iters.map(x=>`${x.iters} iters`);
  mkChart('c-iter-lat', {type:'line', data:{labels:il, datasets:[
    {label:'Avg Move ms', data:iters.map(x=>x.avg_move_ms), borderColor:'#38bdf8', tension:.25},
    {label:'P95 Move ms', data:iters.map(x=>x.p95_move_ms), borderColor:'#f59e0b', tension:.25}
  ]}, options:OPT});
  mkChart('c-iter-len', {type:'line', data:{labels:il, datasets:[
    {label:'Avg Plies', data:iters.map(x=>x.avg_plies), borderColor:'#22c55e', yAxisID:'y', tension:.25},
    {label:'Regicide %', data:iters.map(x=>+(((x.reasons.REGICIDE||0)/Math.max(1,x.games))*100).toFixed(1)), borderColor:'#a78bfa', yAxisID:'y1', tension:.25}
  ]}, options:{...OPT, scales:{x:OPT.scales.x, y:{...OPT.scales.y,position:'left'}, y1:{...OPT.scales.y,position:'right',max:100,grid:{drawOnChartArea:false}}}}});
  document.getElementById('t-iters').innerHTML =
    '<thead><tr><th>Iters</th><th>Avg Plies</th><th>Max Plies</th><th>W/B/D %</th><th>Spot %</th><th>Move ms (P95)</th></tr></thead><tbody>' +
    iters.map(x=>`<tr><td><b>${x.iters}</b></td><td>${x.avg_plies}</td><td>${x.max_plies}</td><td>${x.white_win_pct}/${x.black_win_pct}/${x.draw_pct}</td><td>${x.spot_pct}%</td><td>${x.avg_move_ms} (${x.p95_move_ms})</td></tr>`).join('') + '</tbody>';
}
</script>
</body>
</html>"""
    html = html_template.replace("%%PAYLOAD_JSON%%", json.dumps(payload))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="Standalone Uncapped-Ply & Scout Benchmark + HTML Graphs")
    parser.add_argument("--scouts", type=str, default="1,2,3,4,5,6", help="Comma-separated scout counts")
    parser.add_argument("--baseline-scouts", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=15, help="Color-swapped pairs per config (15 pairs = 30 games)")
    parser.add_argument("--tier", choices=list(BOT_CONFIGS.keys()), default="intermediate")
    parser.add_argument("--iters-sweep", type=str, default="", help="Optional comma-separated MCTS iteration sweep (e.g. 150,350,700,1400)")
    parser.add_argument("--safety-max-plies", type=int, default=0, help="0 = truly uncapped (recommended)")
    parser.add_argument("--skip-cross", action="store_true", help="Skip asymmetric K vs baseline Elo study")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument("--out-dir", type=str, default="experiments/scout_bench")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = BOT_CONFIGS[args.tier]
    base_spec = _make_spec(f"Bot_{args.tier}", cfg["depth"], cfg["samples"], cfg["iters"])
    scouts = [max(1, min(16, int(x.strip()))) for x in args.scouts.split(",") if x.strip()]

    print("=" * 114)
    cap_txt = "UNCAPPED" if args.safety_max_plies <= 0 else f"safety={args.safety_max_plies}"
    print(f" STANDALONE SCOUT & UNCAPPED-PLY BENCHMARK | Tier={args.tier} (D{cfg['depth']}-S{cfg['samples']}-I{cfg['iters']}) | {cap_txt}")
    print("=" * 114)

    dynamics_out = []
    cross_out = []
    iters_out = []

    with mp.Pool(processes=args.workers) as pool:
        # 1. Dynamics & Saturation Sweep
        for k in scouts:
            tasks = []
            for p_idx in range(args.pairs):
                s = (202601 + k * 997 + p_idx * 41) & 0x7FFFFFFF
                tasks.append((base_spec, base_spec, k, k, s, args.safety_max_plies))
                tasks.append((base_spec, base_spec, k, k, (s + 100003) & 0x7FFFFFFF, args.safety_max_plies))
            t0 = time.perf_counter()
            records = list(pool.imap_unordered(_play_game, tasks, chunksize=2))
            agg = _aggregate_dynamics(records, scout_budget=k, iters=base_spec.iters)
            dynamics_out.append(agg)
            print(
                f"[DYNAMICS k={k:2d}] {len(records)}g in {time.perf_counter()-t0:5.1f}s | "
                f"Avg {agg['avg_plies']:5.1f} (P95 {agg['p95_plies']:5.1f}, Max {agg['max_plies']:3d}) | "
                f"W/B/D {agg['white_win_pct']:4.1f}/{agg['black_win_pct']:4.1f}/{agg['draw_pct']:4.1f}% | "
                f"Spot {agg['spot_pct']:4.1f}% | Move {agg['avg_move_ms']:5.1f}ms"
            )

        # 2. Asymmetric Cross-Scout Elo Study
        if not args.skip_cross:
            for k in scouts:
                if k == args.baseline_scouts:
                    continue
                tasks = []
                for p_idx in range(args.pairs):
                    s = (303701 + k * 1009 + p_idx * 37) & 0x7FFFFFFF
                    tasks.append((base_spec, base_spec, k, args.baseline_scouts, s, args.safety_max_plies))
                    tasks.append((base_spec, base_spec, args.baseline_scouts, k, s, args.safety_max_plies))
                records = list(pool.imap_unordered(_play_game, tasks, chunksize=2))
                w = d = l = 0
                for r in records:
                    k_is_w = (r.scout_w == k)
                    if r.winner == -1:
                        d += 1
                    elif (r.winner == 0 and k_is_w) or (r.winner == 1 and not k_is_w):
                        w += 1
                    else:
                        l += 1
                tot = max(1, w + d + l)
                pts = w + 0.5 * d
                p_hat, lo, hi = wilson_interval(pts, tot)
                elo_d = _score_to_elo(p_hat)
                pval = two_sided_z_pvalue(pts, tot, 0.5)
                cross_out.append({
                    "scouts_k": k, "baseline": args.baseline_scouts,
                    "wins": w, "draws": d, "losses": l,
                    "score_pct": round(p_hat * 100, 1),
                    "ci_low_pct": round(lo * 100, 1), "ci_high_pct": round(hi * 100, 1),
                    "elo_delta": round(elo_d, 1), "p_value": round(pval, 4),
                })
                print(f"[ELO {k:2d} vs {args.baseline_scouts}] W-D-L {w}-{d}-{l} | Score {p_hat*100:5.1f}% | Elo Δ {elo_d:+6.1f} (p={pval:.4f})")

        # 3. Optional Iteration Scaling Sweep (at baseline_scouts, uncapped plies)
        if args.iters_sweep.strip():
            iter_list = [max(50, int(x.strip())) for x in args.iters_sweep.split(",") if x.strip()]
            for it in iter_list:
                it_spec = _make_spec(f"Bot_I{it}", cfg["depth"], cfg["samples"], it)
                tasks = []
                for p_idx in range(args.pairs):
                    s = (404901 + it * 17 + p_idx * 43) & 0x7FFFFFFF
                    tasks.append((it_spec, it_spec, args.baseline_scouts, args.baseline_scouts, s, args.safety_max_plies))
                    tasks.append((it_spec, it_spec, args.baseline_scouts, args.baseline_scouts, (s + 100003) & 0x7FFFFFFF, args.safety_max_plies))
                t0 = time.perf_counter()
                records = list(pool.imap_unordered(_play_game, tasks, chunksize=2))
                agg = _aggregate_dynamics(records, scout_budget=args.baseline_scouts, iters=it)
                iters_out.append(agg)
                print(
                    f"[ITERS {it:4d}] {len(records)}g in {time.perf_counter()-t0:5.1f}s | "
                    f"Avg {agg['avg_plies']:5.1f} plies | Spot {agg['spot_pct']:4.1f}% | Move {agg['avg_move_ms']:5.1f}ms"
                )

    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tier": args.tier,
            "depth": int(cfg["depth"]),
            "samples": int(cfg["samples"]),
            "iters": int(cfg["iters"]),
            "pairs": args.pairs,
            "safety_max_plies": args.safety_max_plies,
        },
        "dynamics": dynamics_out,
        "cross": cross_out,
        "iters_sweep": iters_out,
    }

    json_path = os.path.join(args.out_dir, "results.json")
    html_path = os.path.join(args.out_dir, "report.html")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _generate_html_report(payload, html_path)

    print("=" * 114)
    print(f"[SUCCESS] Raw JSON : {json_path}")
    print(f"[SUCCESS] Graphs   : {html_path}  (open in any browser)")
    print("=" * 114)


if __name__ == "__main__":
    mp.freeze_support()
    main()