#!/usr/bin/env python3
"""
@file tests/benchmark/runner.py
@brief Unified, Publication-Grade POMDP-64 Evaluation & Benchmark Suite.
       Consolidates all engine evaluation into 6 canonical suites:
         1. ladder      : Color-invariant Round-Robin (Grandmaster, Intermediate, Novice, Random)
                          with Bradley-Terry Elo, 95% Wilson CIs, telemetry audit & replay export.
         2. matrix      : Systematic [Depth x Samples x Iterations] compute scaling sweep.
         3. gauntlet    : Challenger & exploration hyperparameter stress suite vs Anchor Champion.
         4. sensitivity : Combined 0x Knockout Ablation + Order-of-Magnitude (0x..4x) leverage sweep.
         5. belief      : Replay Belief-State Calibration (Brier Score, Top-1 Accuracy, Shannon Entropy).
         6. system      : C++ microbenchmarks + Multi-Core Amdahl hardware concurrency scaling.
"""

import os
import sys
import time
import glob
import gzip
import json
import uuid
import random
import cProfile
import pstats
import argparse
import statistics
import multiprocessing as mp
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pomdp64_engine as p64
from env.pomdp_env import POMDPChessEnv
from gameplay.backend.config import BOT_CONFIGS
from gameplay.backend.meta_manager import ANCHOR_CHAMPION
from eval.replay_logger import ReplayLogger
from eval.evolution_extractor import EvolutionExtractor
from tests.benchmark.metrics import (
    GameTelemetry,
    TelemetryAggregator,
    wilson_interval,
    two_sided_z_pvalue,
    compute_brier_score,
    shannon_entropy_bits,
)

PIECE_NAMES = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    depth: int = 0
    samples: int = 0
    iters: int = 0
    is_random: bool = False
    params: Dict[str, Any] = None


def build_agent(
    name: str,
    depth: int = 0,
    samples: int = 0,
    iters: int = 0,
    is_random: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> AgentSpec:
    merged = dict(ANCHOR_CHAMPION)
    if overrides:
        merged.update(overrides)
    return AgentSpec(
        name=name,
        depth=depth,
        samples=samples,
        iters=iters,
        is_random=is_random,
        params=merged,
    )


def configure_simulator(sim: p64.Simulator, spec: AgentSpec):
    if spec.params:
        for k, v in spec.params.items():
            if hasattr(sim.config, k):
                if isinstance(v, (list, tuple)):
                    setattr(sim.config, k, list(v))
                else:
                    setattr(sim.config, k, float(v) if isinstance(v, float) else int(v))
    sim.config.bsmcme_rollout_depth = int(spec.depth)
    sim.config.belief_max_samples = int(spec.samples)
    sim.config.bsmcme_max_iterations = int(spec.iters)
    if int(spec.samples) > 128:
        sim.config.sir_bank_max = max(int(sim.config.sir_bank_max), int(spec.samples) * 2)
        sim.config.sir_bank_mid = max(int(sim.config.sir_bank_mid), int(spec.samples))
        sim.config.scout_sample_cap = min(128, max(int(sim.config.scout_sample_cap), int(spec.samples) // 4))


def _extract_board_diagnostics(env: POMDPChessEnv, color: int) -> Tuple[float, float, float]:
    """Returns (advanced_pieces, king_3x3_defenders, king_on_open_file_flag)."""
    mat = env.get_full_state_matrix()
    # get_full_state_matrix is flipped so row 0 is rank 8 (Black back rank)
    adv = float(np.sum(mat[0:4, :] > 0)) if color == 0 else float(np.sum(mat[4:8, :] < 0))
    king_val = 6 if color == 0 else -6
    k_pos = np.argwhere(mat == king_val)
    if len(k_pos) == 0:
        return adv, 0.0, 0.0
    kr, kf = int(k_pos[0][0]), int(k_pos[0][1])
    r0, r1 = max(0, kr - 1), min(7, kr + 1)
    f0, f1 = max(0, kf - 1), min(7, kf + 1)
    patch = mat[r0:r1 + 1, f0:f1 + 1]
    shield = float((np.sum(patch > 0) if color == 0 else np.sum(patch < 0)) - 1)
    open_file = 1.0 if np.sum(np.abs(mat[:, kf]) == 1) == 0 else 0.0
    return adv, shield, open_file


# ---------------------------------------------------------------------------
# Canonical Authoritative Match Worker
# ---------------------------------------------------------------------------
def _play_canonical_match(
    args: Tuple[AgentSpec, AgentSpec, int, int, Optional[str], str]
) -> GameTelemetry:
    spec_w, spec_b, seed, max_plies, replay_dir, exp_id = args
    random.seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    env = POMDPChessEnv(scout_budget=3)
    env.reset()

    sim_w = p64.Simulator()
    sim_b = p64.Simulator()
    sim_w.reset_deduction()
    sim_b.reset_deduction()
    if not spec_w.is_random:
        configure_simulator(sim_w, spec_w)
    if not spec_b.is_random:
        configure_simulator(sim_b, spec_b)

    game_id = f"bench_{spec_w.name}_vs_{spec_b.name}_{seed}_{uuid.uuid4().hex[:6]}"
    logger = None
    if replay_dir:
        logger = ReplayLogger(replay_dir, exp_id, spec_w.name, spec_b.name)
        logger.start_new_game(
            game_id, seed,
            initial_state_bits=env.get_raw_state_bits(),
            meta_config={"white": spec_w.name, "black": spec_b.name},
        )

    ply = 0
    winner = -1
    reason = "MAX_PLIES_DRAW"
    captures = {0: 0, 1: 0}
    scouts_total = {0: 0, 1: 0}
    scouts_redundant = {0: 0, 1: 0}
    tiles_cleared = {0: 0, 1: 0}
    enemies_spotted = {0: 0, 1: 0}
    aggression = {0: [], 1: []}
    shields = {0: [], 1: []}
    open_files = {0: [], 1: []}
    decision_ms: List[float] = []

    try:
        while ply < max_plies:
            turn = env.current_turn
            spec = spec_w if turn == 0 else spec_b
            sim = sim_w if turn == 0 else sim_b

            # 1. SCOUT PHASE
            for _ in range(env.scout_budget):
                friendly = env.get_friendly_squares()
                legal_scouts = [
                    sq for sq in friendly
                    if sq not in env.scouted_origins and len(env.sim.get_scouted_moves(env.state, sq)) > 0
                ]
                if not legal_scouts:
                    break

                if spec.is_random:
                    chosen_scout = random.choice(legal_scouts)
                else:
                    chosen_scout = sim.select_ai_scout(
                        env.state, turn, int(env.active_visibility),
                        list(env.scouted_origins), legal_scouts, ply
                    )

                vis_before = int(env.active_visibility)
                _, spotted = env.execute_scout(chosen_scout)
                vis_after = int(env.active_visibility)
                new_tiles = (vis_after & ~vis_before).bit_count()

                scouts_total[turn] += 1
                tiles_cleared[turn] += new_tiles
                enemies_spotted[turn] += int(spotted)
                if new_tiles == 0:
                    scouts_redundant[turn] += 1

                if logger:
                    logger.log_step(ply, turn, chosen_scout * 65, float(spotted), {
                        "raw_state": env.get_raw_state_bits(),
                        "scout_squares": list(env.scouted_origins),
                        "visible_mask": str(vis_after),
                    })

            # 2. MOVE PHASE
            if not env.has_valid_scouted_moves():
                env.pass_turn_on_no_moves()
                ply += 1
                if env.sim.is_threefold_repetition():
                    reason = "THREEFOLD_REPETITION"
                    break
                continue

            candidates = []
            for moves in env.scouted_paths.values():
                candidates.extend(moves)

            if not candidates:
                env.pass_turn_on_no_moves()
                ply += 1
                continue

            if spec.is_random:
                chosen_move = random.choice(candidates)
            else:
                engine_seed = (seed * 10007 + ply * 37 + turn) & 0xFFFFFFFFFFFFFFFF
                td0 = time.perf_counter()
                chosen_move = sim.select_ai_move(
                    env.state, turn, int(env.active_visibility),
                    candidates, spec.depth, spec.samples, ply, engine_seed
                )
                decision_ms.append((time.perf_counter() - td0) * 1000.0)

            if chosen_move.flag in (1, 3):
                captures[turn] += 1

            act_idx = chosen_move.from_sq * 64 + chosen_move.to_sq
            _, terminated, step_info = env.execute_move(chosen_move.from_sq, chosen_move.to_sq)
            ply += 1

            adv, shd, opn = _extract_board_diagnostics(env, turn)
            aggression[turn].append(adv)
            shields[turn].append(shd)
            open_files[turn].append(opn)

            if logger:
                logger.log_step(ply, turn, act_idx, 1.0 if terminated else 0.0, {
                    "raw_state": env.get_raw_state_bits(),
                    "visible_mask": str(int(env.active_visibility)),
                })

            if terminated:
                winner = turn
                reason = "REGICIDE"
                break
            if step_info.get("threefold_repetition"):
                winner = -1
                reason = "THREEFOLD_REPETITION"
                break

        if logger:
            logger.finalize_game(reason, winner, float(enemies_spotted[0] + enemies_spotted[1]))

        elapsed = time.perf_counter() - t0
        return GameTelemetry(
            white_name=spec_w.name,
            black_name=spec_b.name,
            winner=winner,
            plies=ply,
            termination_reason=reason,
            duration_s=elapsed,
            white_captures=captures[0],
            black_captures=captures[1],
            white_scouts_total=scouts_total[0],
            black_scouts_total=scouts_total[1],
            white_scouts_redundant=scouts_redundant[0],
            black_scouts_redundant=scouts_redundant[1],
            white_tiles_cleared=tiles_cleared[0],
            black_tiles_cleared=tiles_cleared[1],
            white_enemies_spotted=enemies_spotted[0],
            black_enemies_spotted=enemies_spotted[1],
            white_aggression=float(np.mean(aggression[0])) if aggression[0] else 0.0,
            black_aggression=float(np.mean(aggression[1])) if aggression[1] else 0.0,
            white_king_shield=float(np.mean(shields[0])) if shields[0] else 0.0,
            black_king_shield=float(np.mean(shields[1])) if shields[1] else 0.0,
            white_open_file_rate=(float(np.mean(open_files[0])) * 100.0) if open_files[0] else 0.0,
            black_open_file_rate=(float(np.mean(open_files[1])) * 100.0) if open_files[1] else 0.0,
            avg_decision_ms=float(np.mean(decision_ms)) if decision_ms else 0.0,
            p95_decision_ms=float(np.percentile(decision_ms, 95)) if decision_ms else 0.0,
            game_id=game_id,
        )
    except Exception as exc:
        if logger:
            logger.finalize_game("CRASH_ABORT", -1, 0.0)
        return GameTelemetry(spec_w.name, spec_b.name, -1, ply, "ERROR", time.perf_counter() - t0, error=str(exc))


# ---------------------------------------------------------------------------
# Suite 1 & 2: Round-Robin Ladder & Compute Matrix
# ---------------------------------------------------------------------------
def run_round_robin_suite(
    specs: List[AgentSpec],
    pairs: int,
    workers: int,
    title: str,
    anchor_name: Optional[str] = None,
    replay_dir: Optional[str] = None,
):
    if replay_dir:
        os.makedirs(os.path.join(replay_dir, "replays"), exist_ok=True)

    n = len(specs)
    total_games = ((n * (n - 1)) // 2) * pairs * 2
    print("=" * 128)
    print(f" {title}")
    print(f" Agents: {n} | Paired Sets/Matchup: {pairs} ({pairs * 2} games/pair) | Total Games: {total_games} | Workers: {workers}")
    print("=" * 128)

    tasks = []
    base_seed = int(time.time() * 1000) & 0x7FFFFFFF
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            for _ in range(pairs):
                idx += 1
                s1 = (base_seed + idx * 37) & 0x7FFFFFFF
                s2 = (s1 + 100003) & 0x7FFFFFFF
                tasks.append((specs[i], specs[j], s1, 120, replay_dir, "benchmark_suite"))
                tasks.append((specs[j], specs[i], s2, 120, replay_dir, "benchmark_suite"))

    agg = TelemetryAggregator([s.name for s in specs])
    done = 0
    t0 = time.perf_counter()

    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
            done += 1
            agg.record_game(res)
            if done % 20 == 0 or done == total_games:
                rate = done / max(1e-3, time.perf_counter() - t0)
                sys.stdout.write(f"\r[BENCHMARK] {done}/{total_games} games ({rate:.2f} games/s)")
                sys.stdout.flush()

    agg.print_report(title=f"{title} — RESULTS", anchor_name=anchor_name)

    if replay_dir:
        print(f"[+] Running EvolutionExtractor on {replay_dir}...")
        try:
            EvolutionExtractor(replay_dir).process_replays()
        except Exception as e:
            print(f"[!] EvolutionExtractor note: {e}")


# ---------------------------------------------------------------------------
# Suite 3: Challenger Gauntlet vs Anchor Champion
# ---------------------------------------------------------------------------
def run_gauntlet_suite(pairs: int, workers: int):
    champion = build_agent(
        "Grandmaster_Anchor",
        depth=BOT_CONFIGS["advanced"]["depth"],
        samples=BOT_CONFIGS["advanced"]["samples"],
        iters=BOT_CONFIGS["advanced"]["iters"],
    )
    challengers = [
        build_agent("Horizon_D3_S128_I1000", depth=3, samples=128, iters=1000),
        build_agent("Horizon_D5_S128_I1000", depth=5, samples=128, iters=1000),
        build_agent("Particles_D4_S32_I1000", depth=4, samples=32, iters=1000),
        build_agent("Particles_D4_S256_I1000", depth=4, samples=256, iters=1000),
        build_agent("Iters_D4_S128_I500", depth=4, samples=128, iters=500),
        build_agent("Iters_D4_S128_I2500", depth=4, samples=128, iters=2500),
        build_agent("Explore_LowC_1.20", depth=4, samples=128, iters=1000, overrides={"bsmcme_c": 1.20}),
        build_agent("Explore_HighC_2.20", depth=4, samples=128, iters=1000, overrides={"bsmcme_c": 2.20}),
        build_agent("Risk_NoPen_0.00", depth=4, samples=128, iters=1000, overrides={"bsmcme_variance_pen": 0.00}),
        build_agent("Risk_HighPen_0.35", depth=4, samples=128, iters=1000, overrides={"bsmcme_variance_pen": 0.35}),
    ]

    total_games = len(challengers) * pairs * 2
    print("=" * 116)
    print(f" CHAMPION GAUNTLET: {champion.name} vs {len(challengers)} Challengers ({pairs * 2} paired games each)")
    print("=" * 116)

    tasks = []
    base_seed = int(time.time() * 1000) & 0x7FFFFFFF
    idx = 0
    for ch in challengers:
        for _ in range(pairs):
            idx += 1
            s1 = (base_seed + idx * 41) & 0x7FFFFFFF
            s2 = (s1 + 100003) & 0x7FFFFFFF
            tasks.append((champion, ch, s1, 120, None, "gauntlet"))
            tasks.append((ch, champion, s2, 120, None, "gauntlet"))

    stats = {ch.name: {"champ_pts": 0.0, "w": 0, "d": 0, "l": 0, "ms": []} for ch in challengers}
    done = 0
    t0 = time.perf_counter()

    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
            done += 1
            champ_is_w = (res.white_name == champion.name)
            ch_name = res.black_name if champ_is_w else res.white_name
            st = stats[ch_name]
            st["ms"].append(res.avg_decision_ms)
            if res.winner == -1:
                st["d"] += 1
                st["champ_pts"] += 0.5
            elif (res.winner == 0 and champ_is_w) or (res.winner == 1 and not champ_is_w):
                st["w"] += 1
                st["champ_pts"] += 1.0
            else:
                st["l"] += 1

            if done % 20 == 0 or done == total_games:
                rate = done / max(1e-3, time.perf_counter() - t0)
                sys.stdout.write(f"\r[GAUNTLET] {done}/{total_games} games ({rate:.2f} games/s)")
                sys.stdout.flush()

    print("\n\n" + "-" * 116)
    print(f"{'CHALLENGER':<26} {'CHAMP W-D-L':<14} {'CHAMP SCORE':<13} {'95% WILSON CI':<17} {'p-VALUE':<10} {'VERDICT'}")
    print("-" * 116)
    for ch in challengers:
        st = stats[ch.name]
        tot = max(1, st["w"] + st["d"] + st["l"])
        p, lo, hi = wilson_interval(st["champ_pts"], tot)
        pval = two_sided_z_pvalue(st["champ_pts"], tot, 0.5)
        verdict = "CHAMP SUPERIOR" if (p > 0.5 and pval < 0.05) else ("CHALLENGER SUPERIOR" if (p < 0.5 and pval < 0.05) else "EQUIVALENT (NS)")
        print(
            f"{ch.name:<26} {st['w']:>3}-{st['d']:<3}-{st['l']:<3}    "
            f"{p * 100:>6.1f}%       [{lo * 100:4.1f}%, {hi * 100:4.1f}%]   {pval:>7.4f}    {verdict}"
        )
    print("=" * 116 + "\n")


# ---------------------------------------------------------------------------
# Suite 4: Combined 0x Ablation + Order-of-Magnitude Sensitivity Sweep
# ---------------------------------------------------------------------------
def run_sensitivity_suite(pairs_per_cell: int, workers: int):
    multipliers = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    target_params = [
        "voi_capture_origin_inspection",
        "voi_king_perimeter",
        "voi_king_defense",
        "scout_entropy_weight",
        "bsmcme_c",
        "bsmcme_variance_pen",
        "castling_incentive",
        "center_king_penalty",
        "missing_shield_penalty",
        "open_file_king_penalty",
        "belief_heatmap_weight",
        "belief_heatmap_risk_floor",
    ]

    d = BOT_CONFIGS["intermediate"]["depth"]
    s = BOT_CONFIGS["intermediate"]["samples"]
    it = BOT_CONFIGS["intermediate"]["iters"]
    baseline = build_agent("Baseline_Champion", depth=d, samples=s, iters=it)

    tasks = []
    base_seed = int(time.time() * 1000) & 0x7FFFFFFF
    idx = 0
    for param in target_params:
        base_val = ANCHOR_CHAMPION[param]
        for mult in multipliers:
            if mult == 1.0:
                continue
            scaled = base_val * mult
            val = float(scaled) if isinstance(base_val, float) else int(round(scaled))
            mutant = build_agent(f"{param}@{mult}x", depth=d, samples=s, iters=it, overrides={param: val})
            for _ in range(pairs_per_cell):
                idx += 1
                s1 = (base_seed + idx * 29) & 0x7FFFFFFF
                s2 = (s1 + 100003) & 0x7FFFFFFF
                tasks.append((mutant, baseline, s1, 100, None, "sensitivity"))
                tasks.append((baseline, mutant, s2, 100, None, "sensitivity"))

    total_games = len(tasks)
    print("=" * 118)
    print(f" UNIFIED ABLATION (0.0x) & SENSITIVITY SWEEP ({len(target_params)} Params x {multipliers})")
    print(f" Total Paired Games: {total_games} ({pairs_per_cell * 2} games/cell) | Workers: {workers}")
    print("=" * 118)

    scores = {p: {m: {"pts": 0.0, "n": 0} for m in multipliers} for p in target_params}
    for p in target_params:
        scores[p][1.0] = {"pts": float(pairs_per_cell), "n": pairs_per_cell * 2}

    done = 0
    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
            done += 1
            mut_is_w = (res.white_name != baseline.name)
            tag = res.white_name if mut_is_w else res.black_name
            param, mult_str = tag.split("@")
            mult = float(mult_str.rstrip("x"))

            cell = scores[param][mult]
            cell["n"] += 1
            if res.winner == -1:
                cell["pts"] += 0.5
            elif (res.winner == 0 and mut_is_w) or (res.winner == 1 and not mut_is_w):
                cell["pts"] += 1.0

            if done % 25 == 0 or done == total_games:
                rate = done / max(1e-3, time.perf_counter() - t0)
                sys.stdout.write(f"\r[SENSITIVITY] {done}/{total_games} games ({rate:.2f} games/s)")
                sys.stdout.flush()

    print("\n\n" + "-" * 118)
    print(f"{'PARAMETER':<32} | " + " | ".join([f"{str(m) + 'x':^7}" for m in multipliers]) + " | SPREAD | CLASSIFICATION")
    print("-" * 118)
    for p in target_params:
        row_vals = []
        row_str = f"{p:<32} | "
        for m in multipliers:
            c = scores[p][m]
            pct = (c["pts"] / max(1, c["n"])) * 100.0
            row_vals.append(pct)
            row_str += f"{pct:>6.1f}% | "
        spread = max(row_vals) - min(row_vals)
        zero_drop = 50.0 - row_vals[0]
        if zero_drop >= 10.0 or spread >= 18.0:
            cls = "CRITICAL DRIVER"
        elif spread >= 9.0:
            cls = "MODERATE LEVERAGE"
        else:
            cls = "FOG-INVARIANT"
        print(f"{row_str}{spread:>5.1f}% | {cls}")
    print("=" * 118 + "\n")


# ---------------------------------------------------------------------------
# Suite 5: Formal POMDP Belief Calibration (Brier Score, Accuracy, Entropy)
# ---------------------------------------------------------------------------
def run_belief_calibration_suite(replays_dir: str, max_games: int, samples: int):
    files = sorted(glob.glob(os.path.join(replays_dir, "*.json.gz")) + glob.glob(os.path.join(replays_dir, "*.json")))
    if not files:
        print(f"[!] No replay files found in {replays_dir}. Run `--suite ladder --save-replays` first.")
        return

    selected = files[:max_games]
    spec = build_agent("BeliefAuditor", depth=3, samples=samples, iters=350)

    stats = {
        p: {
            "hidden_evals": 0,
            "mode_hits": 0,
            "brier_sum": 0.0,
            "entropy_sum": 0.0,
            "conf_sum": 0.0,
            "true_p_sum": 0.0,
        }
        for p in range(6)
    }
    total_decisions = 0

    for fpath in selected:
        opener = gzip.open if fpath.endswith(".gz") else open
        with opener(fpath, "rt", encoding="utf-8") as f:
            gdata = json.load(f)

        seed = int(gdata.get("seed", 42))
        env = POMDPChessEnv(scout_budget=3)
        env.reset()
        configure_simulator(env.sim, spec)
        ply = 0

        for step in gdata.get("history", []):
            if step.get("init_marker"):
                continue
            act = int(step.get("action_idx", -1))
            if act < 0:
                env.pass_turn_on_no_moves()
                ply += 1
                continue
            from_sq, to_sq = act // 64, act % 64
            if from_sq == to_sq:
                if from_sq in env.get_friendly_squares():
                    env.execute_scout(from_sq)
                continue

            turn = env.current_turn
            opp = turn ^ 1
            vis = int(env.active_visibility)
            cands = [m for moves in env.scouted_paths.values() for m in moves]
            if not cands:
                cands = env.sim.get_scouted_moves(env.state, from_sq)

            diag = env.sim.analyze_ai_move(env.state, turn, vis, cands, 3, samples, ply, (seed * 10007 + ply) & 0xFFFFFFFFFFFFFFFF)
            mats = diag.get_belief_matrices()
            n_part = max(1, len(mats))

            prob_spaces = np.zeros((6, 64), dtype=np.float64)
            for mat in mats:
                for r in range(8):
                    for c in range(8):
                        sq = (7 - r) * 8 + c
                        tok = mat[r, c]
                        if turn == 0 and tok < 0:
                            prob_spaces[abs(tok) - 1, sq] += 1.0 / n_part
                        elif turn == 1 and tok > 0:
                            prob_spaces[tok - 1, sq] += 1.0 / n_part

            true_pos = defaultdict(list)
            opp_occ = env.state.white_occ if opp == 0 else env.state.black_occ
            for sq in range(64):
                if (opp_occ >> sq) & 1:
                    pt = env.sim.get_piece_type_at(env.state, sq)
                    if pt >= 0:
                        true_pos[pt].append(sq)

            for pt in range(6):
                tsqs = true_pos[pt]
                hidden_tsqs = [s for s in tsqs if not ((vis >> s) & 1)]
                if not hidden_tsqs:
                    continue
                pmap = prob_spaces[pt]
                mode_sq = int(np.argmax(pmap))
                st = stats[pt]
                st["hidden_evals"] += 1
                st["brier_sum"] += compute_brier_score(pmap, tsqs)
                st["entropy_sum"] += shannon_entropy_bits(pmap)
                st["conf_sum"] += float(pmap[mode_sq])
                st["true_p_sum"] += float(np.mean([pmap[s] for s in hidden_tsqs]))
                if mode_sq in hidden_tsqs:
                    st["mode_hits"] += 1

            total_decisions += 1
            if from_sq not in env.scouted_paths:
                env.scouted_paths[from_sq] = env.sim.get_scouted_moves(env.state, from_sq)
            _, term, _ = env.execute_move(from_sq, to_sq)
            ply += 1
            if term:
                break

    print("\n" + "=" * 112)
    print(f" POMDP BELIEF-STATE CALIBRATION REPORT ({len(selected)} Games | {total_decisions} Decisions | {samples} Particles)")
    print("=" * 112)
    print(f"{'PIECE':<10} {'FOG EVALS':<11} {'BRIER SCORE':<13} {'TOP-1 ACC':<12} {'MEAN CONF':<12} {'P(TRUE SQ)':<12} {'ENTROPY (bits)'}")
    print("-" * 112)
    for pt in range(6):
        st = stats[pt]
        n_ev = max(1, st["hidden_evals"])
        print(
            f"{PIECE_NAMES[pt]:<10} {st['hidden_evals']:<11} "
            f"{st['brier_sum'] / n_ev:>8.4f}      "
            f"{(st['mode_hits'] / n_ev) * 100:>6.1f}%     "
            f"{(st['conf_sum'] / n_ev) * 100:>6.1f}%     "
            f"{(st['true_p_sum'] / n_ev) * 100:>6.1f}%     "
            f"{st['entropy_sum'] / n_ev:>8.2f}"
        )
    print("=" * 112 + "\n")


# ---------------------------------------------------------------------------
# Suite 6: C++ Engine Microbenchmarks & Multi-Core Amdahl Scaling
# ---------------------------------------------------------------------------
def _scaling_worker(args: Tuple[int, int, int, int]) -> float:
    moves, depth, iters, samples = args
    sim = p64.Simulator()
    configure_simulator(sim, build_agent("Worker", depth=depth, samples=samples, iters=iters))
    s = p64.GameState()
    sim.reset_board(s)
    vis = int(s.white_occ)
    root_moves = [m for sq in range(16) for m in sim.get_scouted_moves(s, sq)]
    t0 = time.perf_counter()
    for i in range(moves):
        sim.analyze_ai_move(s, 0, vis, root_moves, depth, samples, (i % 40) + 1, i * 10007 + 42)
    return time.perf_counter() - t0


def run_system_suite(max_cores: int, run_cprofile: bool = False):
    sim = p64.Simulator()
    configure_simulator(sim, build_agent("Bench", depth=3, samples=64, iters=350))
    s = p64.GameState()
    sim.reset_board(s)
    vis = int(s.white_occ)

    print("\n" + "=" * 104)
    print(" 1. C++ ENGINE SINGLE-THREAD MICROBENCHMARKS")
    print("=" * 104)

    n_ops = 200_000
    t0 = time.perf_counter()
    for _ in range(n_ops):
        sim.get_scouted_moves(s, 12)
    gen_mops = (n_ops / (time.perf_counter() - t0)) / 1e6

    t0 = time.perf_counter()
    for i in range(n_ops):
        sim.evaluate_state(s, 0, i % 20)
    eval_mops = (n_ops / (time.perf_counter() - t0)) / 1e6

    legal_scouts = list(range(16))
    voi_lat = []
    for _ in range(80):
        t0 = time.perf_counter()
        sim.select_ai_scout(s, 0, vis, [], legal_scouts, 2)
        voi_lat.append((time.perf_counter() - t0) * 1000.0)

    print(f" • Move Generation Throughput : {gen_mops:6.2f} M ops/sec")
    print(f" • Static Evaluation Speed    : {eval_mops:6.2f} M evals/sec")
    print(f" • Scout VOI Decision Latency : {statistics.mean(voi_lat):6.2f} ms (P95: {np.percentile(voi_lat, 95):.2f} ms)")

    root_moves = [m for sq in range(16) for m in sim.get_scouted_moves(s, sq)]
    for tier, cfg in BOT_CONFIGS.items():
        spec = build_agent(tier, depth=cfg["depth"], samples=cfg["samples"], iters=cfg["iters"])
        configure_simulator(sim, spec)
        t0 = time.perf_counter()
        sim.analyze_ai_move(s, 0, vis, root_moves, cfg["depth"], cfg["samples"], 4, 1337)
        dt = time.perf_counter() - t0
        print(f" • {cfg['label']:<18} [D{cfg['depth']}-S{cfg['samples']}-I{cfg['iters']}] : {dt * 1000:7.1f} ms ({cfg['iters'] / max(1e-6, dt):7.1f} iters/s)")

    print("\n" + "=" * 104)
    print(" 2. MULTI-CORE HARDWARE CONCURRENCY & AMDAHL SCALING")
    print("=" * 104)
    print(f"{'CORES':<8} {'SEARCHES':<12} {'WALL TIME':<12} {'THROUGHPUT (moves/s)':<24} {'SPEEDUP':<10} {'EFFICIENCY'}")
    print("-" * 104)

    tiers = sorted(list({1, 2, 4, 8, 16, max_cores} & set(range(1, max_cores + 1))))
    base_tp = None
    moves_per_core = 350
    for c in tiers:
        t0 = time.perf_counter()
        with mp.Pool(processes=c) as pool:
            pool.map(_scaling_worker, [(moves_per_core, 3, 350, 64)] * c)
        elapsed = max(1e-4, time.perf_counter() - t0)
        tot = moves_per_core * c
        tp = tot / elapsed
        if base_tp is None:
            base_tp = tp
        sp = tp / base_tp
        eff = (sp / c) * 100.0
        print(f"{c:<8} {tot:<12} {elapsed:<12.2f}s {tp:<24.1f} {sp:<10.2f}x {eff:5.1f}%")
    print("=" * 104 + "\n")

    if run_cprofile:
        prof = cProfile.Profile()
        prof.enable()
        spec = build_agent("Profile", depth=3, samples=64, iters=350)
        for g in range(4):
            _play_canonical_match((spec, spec, 42 + g, 80, None, "cprofile"))
        prof.disable()
        pstats.Stats(prof).sort_stats("cumulative").print_stats(20)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="POMDP-64 Formal Benchmark & Evaluation Suite")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=["ladder", "matrix", "gauntlet", "sensitivity", "belief", "system"],
        help="Benchmark suite to execute",
    )
    parser.add_argument("--pairs", type=int, default=100, help="Color-swapped paired sets per matchup (100 pairs = 200 games/matchup)")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2), help="Worker processes")
    parser.add_argument("--replay-dir", type=str, default="experiments/formal_benchmark", help="Replay output/input directory")
    parser.add_argument("--save-replays", action="store_true", help="Persist .json.gz replays and run EvolutionExtractor")
    parser.add_argument("--max-games", type=int, default=50, help="Max replays for belief calibration suite")
    parser.add_argument("--samples", type=int, default=128, help="Belief particle count for belief suite")
    parser.add_argument("--cprofile", action="store_true", help="Include Python cProfile hotspots in system suite")
    args = parser.parse_args()

    if args.suite == "ladder":
        specs = [
            build_agent("Grandmaster_D4", depth=BOT_CONFIGS["advanced"]["depth"], samples=BOT_CONFIGS["advanced"]["samples"], iters=BOT_CONFIGS["advanced"]["iters"]),
            build_agent("Intermediate_D3", depth=BOT_CONFIGS["intermediate"]["depth"], samples=BOT_CONFIGS["intermediate"]["samples"], iters=BOT_CONFIGS["intermediate"]["iters"]),
            build_agent("Novice_D2", depth=BOT_CONFIGS["basic"]["depth"], samples=BOT_CONFIGS["basic"]["samples"], iters=BOT_CONFIGS["basic"]["iters"]),
            build_agent("Random_Baseline", is_random=True),
        ]
        run_round_robin_suite(
            specs=specs,
            pairs=args.pairs,
            workers=args.workers,
            title="POMDP-64 CANONICAL TIER LADDER & RANDOM BASELINE",
            anchor_name="Intermediate_D3",
            replay_dir=args.replay_dir if args.save_replays else None,
        )

    elif args.suite == "matrix":
        specs = [
            build_agent(f"Grid_D{d}_S{s}_I{it}", depth=d, samples=s, iters=it)
            for d in (2, 3, 4)
            for s in (16, 64, 128)
            for it in (200, 600)
        ]
        run_round_robin_suite(
            specs=specs,
            pairs=args.pairs,
            workers=args.workers,
            title="POMDP-64 COMPUTE SCALING MATRIX [DEPTH x SAMPLES x ITERATIONS]",
            replay_dir=args.replay_dir if args.save_replays else None,
        )

    elif args.suite == "gauntlet":
        run_gauntlet_suite(pairs=args.pairs, workers=args.workers)

    elif args.suite == "sensitivity":
        run_sensitivity_suite(pairs_per_cell=args.pairs, workers=args.workers)

    elif args.suite == "belief":
        run_belief_calibration_suite(replays_dir=os.path.join(args.replay_dir, "replays"), max_games=args.max_games, samples=args.samples)

    elif args.suite == "system":
        run_system_suite(max_cores=args.workers, run_cprofile=args.cprofile)


if __name__ == "__main__":
    mp.freeze_support()
    main()