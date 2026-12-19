#!/usr/bin/env python3
"""
@file tests/benchmark/scaling.py
@brief Uncapped Compute Scaling & Saturation Frontier Sweep for POMDP-64 (v3 SPRT-Certified).
       Evaluates Depth {2..7}, Samples {16..512}, and Iterations {250..4000} using:
         1. Marginal One-Axis Frontier Sweeps (holding other axes at high budget so saturation is clean)
         2. Joint High-Compute Pareto Ladder (measuring BT-Elo vs. Wall-Clock Latency ms/move)
"""

import os
import sys
import json
import time
import math
import argparse
import itertools
import multiprocessing as mp
from typing import Dict, List, Tuple, Any
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from gameplay.backend.meta_manager import ANCHOR_CHAMPION
from tests.benchmark.runner import AgentSpec, _play_canonical_match
from tests.benchmark.metrics import TelemetryAggregator, solve_bradley_terry


def make_frontier_agent(name: str, depth: int, samples: int, iters: int) -> AgentSpec:
    """
    Builds an agent using the SPRT-certified ANCHOR_CHAMPION while ensuring
    sir_bank_max and scout_sample_cap scale cleanly when samples > 128.
    """
    params = dict(ANCHOR_CHAMPION)
    if samples > 128:
        params["sir_bank_max"] = max(int(params.get("sir_bank_max", 402)), samples * 2)
        params["sir_bank_mid"] = max(int(params.get("sir_bank_mid", 170)), samples)
        params["scout_sample_cap"] = min(128, max(int(params.get("scout_sample_cap", 53)), samples // 4))
    return AgentSpec(
        name=name,
        depth=depth,
        samples=samples,
        iters=iters,
        is_random=False,
        params=params,
    )


def _extract_agent_metrics(st: Dict[str, Any]) -> Tuple[float, float]:
    """Safely extracts (latency_ms_per_move, spot_rate_pct) from a TelemetryAggregator agent dict."""
    moves = max(1, int(st.get("moves") or st.get("total_moves") or st.get("decisions") or 1))

    if "avg_latency_ms" in st:
        lat_ms = float(st["avg_latency_ms"])
    elif "latency_ms" in st:
        lat_ms = float(st["latency_ms"])
    else:
        total_ms = float(
            st.get("move_time_ms")
            or st.get("total_move_ms")
            or st.get("move_ms")
            or st.get("search_ms")
            or st.get("time_ms")
            or 0.0
        )
        lat_ms = total_ms / moves

    scouts = max(1, int(st.get("scouts_executed") or st.get("scouts") or st.get("total_scouts") or 1))
    spots = float(st.get("enemy_pieces_spotted") or st.get("spotted_pieces") or st.get("spots") or 0.0)
    spot_pct = (spots / scouts) * 100.0
    return lat_ms, spot_pct


def run_tournament(
    specs: List[AgentSpec],
    pairs_per_match: int,
    workers: int,
    anchor_name: str,
    title: str,
) -> Tuple[TelemetryAggregator, Dict[str, Tuple[float, float]]]:
    tasks = []
    idx = 0
    for i, j in itertools.combinations(range(len(specs)), 2):
        for _ in range(pairs_per_match):
            idx += 1
            s1 = (202601 * 1009 + idx * 37) & 0x7FFFFFFF
            s2 = (s1 + 100003) & 0x7FFFFFFF
            tasks.append((specs[i], specs[j], s1, 120, None, "frontier"))
            tasks.append((specs[j], specs[i], s2, 120, None, "frontier"))

    print("\n" + "=" * 118)
    print(f" {title} ({len(specs)} Agents | {len(tasks)} Paired Games | Workers: {workers})")
    print("=" * 118)

    agg = TelemetryAggregator([sp.name for sp in specs])
    done = 0
    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=2):
            done += 1
            agg.record_game(res)
            if done % 20 == 0 or done == len(tasks):
                rate = done / max(1e-3, time.perf_counter() - t0)
                sys.stdout.write(f"\r[FRONTIER] {done}/{len(tasks)} games ({rate:.2f} games/s)")
                sys.stdout.flush()

    elos = solve_bradley_terry(agg.names, agg.W, agg.N, anchor_name=anchor_name, anchor_elo=1500.0)
    print("\n")
    return agg, elos


def print_frontier_table(
    specs: List[AgentSpec],
    agg: TelemetryAggregator,
    elos: Dict[str, Tuple[float, float]],
    sort_by_elo: bool = True,
):
    order = (
        sorted(specs, key=lambda sp: elos[sp.name][0], reverse=True)
        if sort_by_elo
        else specs
    )

    print("-" * 118)
    print(
        f"{'RANK':<5} {'CONFIG':<24} {'D / S / I':<15} {'BT-ELO (±95%)':<16} "
        f"{'SCORE %':<9} {'LATENCY':<9} {'ELO/ms':<8} {'W-D-L':<13} {'SPOT %'}"
    )
    print("-" * 118)

    metrics_map = {sp.name: _extract_agent_metrics(agg.agents[sp.name]) for sp in specs}

    # Compute Pareto frontier (non-dominated in Elo vs Latency)
    pareto_names = set()
    by_lat = sorted(specs, key=lambda sp: metrics_map[sp.name][0])
    best_elo_so_far = -1e9
    for sp in by_lat:
        e = elos[sp.name][0]
        if e > best_elo_so_far:
            pareto_names.add(sp.name)
            best_elo_so_far = e

    for rank, sp in enumerate(order, 1):
        st = agg.agents[sp.name]
        elo, ci = elos[sp.name]
        tot = max(1, st["wins"] + st["draws"] + st["losses"])
        sc = ((st["wins"] + 0.5 * st["draws"]) / tot) * 100.0
        lat_ms, spot_pct = metrics_map[sp.name]
        elo_per_ms = (elo - 1400.0) / max(0.5, lat_ms)
        tag = " *" if sp.name in pareto_names else ""
        wdl = f"{st['wins']}-{st['draws']}-{st['losses']}"
        print(
            f"#{rank:<4} {sp.name + tag:<24} {f'D{sp.depth}-S{sp.samples}-I{sp.iters}':<15} "
            f"{elo:>6.1f} ±{ci:<5.1f}   {sc:>5.1f}%   {lat_ms:>5.1f}ms   "
            f"{elo_per_ms:>6.1f}   {wdl:<13} {spot_pct:>5.1f}%"
        )
    print("-" * 118)
    print(" (* denotes Pareto-optimal latency-to-Elo frontier configurations)\n")


def main():
    parser = argparse.ArgumentParser(description="Uncapped Compute Scaling & Saturation Frontier Sweep")
    parser.add_argument("--pairs", type=int, default=25, help="Paired sets per matchup (50 games/pair)")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument("--out-dir", type=str, default="experiments/scaling_frontier")
    parser.add_argument(
        "--stage",
        choices=["all", "axes", "pareto"],
        default="all",
        help="Run single-axis saturation sweeps (axes), joint high-compute Pareto ladder (pareto), or both (all)",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summary: Dict[str, Any] = {}

    if args.stage in ("all", "axes"):
        # 1. Depth Saturation Sweep (holding S=128, I=1500 so tree isn't iteration-starved)
        depth_specs = [
            make_frontier_agent(f"Depth_D{d}_S128_I1500", depth=d, samples=128, iters=1500)
            for d in [2, 3, 4, 5, 6, 7]
        ]
        agg_d, elos_d = run_tournament(
            depth_specs, args.pairs, args.workers, "Depth_D4_S128_I1500",
            "AXIS 1: SEARCH DEPTH SATURATION FRONTIER (D2 .. D7 @ S128, I1500)"
        )
        print_frontier_table(depth_specs, agg_d, elos_d, sort_by_elo=False)
        summary["depth_axis"] = {
            sp.name: {
                "elo": round(elos_d[sp.name][0], 1),
                "ci": round(elos_d[sp.name][1], 1),
                "latency_ms": round(_extract_agent_metrics(agg_d.agents[sp.name])[0], 2),
            }
            for sp in depth_specs
        }

        # 2. Particle Sample Saturation Sweep (holding D=4, I=1500)
        sample_specs = [
            make_frontier_agent(f"Samples_D4_S{s}_I1500", depth=4, samples=s, iters=1500)
            for s in [16, 64, 128, 256, 512]
        ]
        agg_s, elos_s = run_tournament(
            sample_specs, args.pairs, args.workers, "Samples_D4_S128_I1500",
            "AXIS 2: PARTICLE SAMPLE SATURATION FRONTIER (S16 .. S512 @ D4, I1500)"
        )
        print_frontier_table(sample_specs, agg_s, elos_s, sort_by_elo=False)
        summary["samples_axis"] = {
            sp.name: {
                "elo": round(elos_s[sp.name][0], 1),
                "ci": round(elos_s[sp.name][1], 1),
                "latency_ms": round(_extract_agent_metrics(agg_s.agents[sp.name])[0], 2),
            }
            for sp in sample_specs
        }

        # 3. MCTS/DCFR Iteration Saturation Sweep (holding D=5, S=128)
        iter_specs = [
            make_frontier_agent(f"Iters_D5_S128_I{it}", depth=5, samples=128, iters=it)
            for it in [250, 600, 1200, 2500, 4000]
        ]
        agg_i, elos_i = run_tournament(
            iter_specs, args.pairs, args.workers, "Iters_D5_S128_I1200",
            "AXIS 3: SEARCH ITERATION SATURATION FRONTIER (I250 .. I4000 @ D5, S128)"
        )
        print_frontier_table(iter_specs, agg_i, elos_i, sort_by_elo=False)
        summary["iters_axis"] = {
            sp.name: {
                "elo": round(elos_i[sp.name][0], 1),
                "ci": round(elos_i[sp.name][1], 1),
                "latency_ms": round(_extract_agent_metrics(agg_i.agents[sp.name])[0], 2),
            }
            for sp in iter_specs
        }

    if args.stage in ("all", "pareto"):
        # 4. Joint High-Compute Pareto Ladder (from fast Novice up to uncapped Ultra D6-S512-I3500)
        pareto_configs = [
            ("Tier_Novice",        2,  16,  150),
            ("Tier_Intermediate",  3,  64,  350),
            ("Tier_GM_Current",    4, 128, 1000),
            ("Scale_D4_S256_I2000",4, 256, 2000),
            ("Scale_D5_S128_I2000",5, 128, 2000),
            ("Scale_D5_S256_I2500",5, 256, 2500),
            ("Scale_D6_S256_I3000",6, 256, 3000),
            ("Scale_D6_S512_I3500",6, 512, 3500),
            ("Scale_D7_S256_I3500",7, 256, 3500),
        ]
        pareto_specs = [make_frontier_agent(nm, d, s, it) for nm, d, s, it in pareto_configs]
        agg_p, elos_p = run_tournament(
            pareto_specs, args.pairs, args.workers, "Tier_GM_Current",
            "JOINT HIGH-COMPUTE PARETO LADDER (Current GM vs. Uncapped D5-D7 / S256-S512 / I2000-I3500)"
        )
        print_frontier_table(pareto_specs, agg_p, elos_p, sort_by_elo=True)
        summary["pareto_ladder"] = {
            sp.name: {
                "elo": round(elos_p[sp.name][0], 1),
                "ci": round(elos_p[sp.name][1], 1),
                "latency_ms": round(_extract_agent_metrics(agg_p.agents[sp.name])[0], 2),
            }
            for sp in pareto_specs
        }

    out_path = os.path.join(args.out_dir, "frontier_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[SUCCESS] Full scaling frontier metrics saved to {out_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()