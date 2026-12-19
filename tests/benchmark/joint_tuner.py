#!/usr/bin/env python3
"""
@file tests/benchmark/joint_tuner.py
@brief NeurIPS-Grade Constrained Multi-Parameter Joint Optimization & Verification Suite
       for POMDP-64 EngineConfig:
         1. lhs  : Maximin Space-Filling Latin Hypercube Design (Morris & Mitchell 1995)
                   with isotonic/monotonicity manifold projection, Bradley-Terry MLE,
                   and Ridge Second-Order Interaction Decomposition (X_i * X_j).
         2. spsa : Constrained Antithetic Common-Random-Numbers SPSA (Spall 1998)
                   with Polyak-Ruppert tail iterate averaging across all 58 parameters.
         3. sprt : Wald Sequential Probability Ratio Test (SPRT) trinomial W/D/L
                   statistical certification against ANCHOR_CHAMPION.
"""

import os
import sys
import json
import time
import math
import argparse
import itertools
import multiprocessing as mp
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pomdp64_engine as p64
from gameplay.backend.config import BOT_CONFIGS
from gameplay.backend.meta_manager import ANCHOR_CHAMPION
from tests.benchmark.runner import AgentSpec, _play_canonical_match
from tests.benchmark.metrics import (
    TelemetryAggregator,
    solve_bradley_terry,
    wilson_interval,
    two_sided_z_pvalue,
)


# ---------------------------------------------------------------------------
# Full 58-Dimension Behavioral Hyperparameter Space
# Tuple format: (lower_bound, upper_bound, is_integer)
# Excludes pure compute-budget caps (max_iterations, rollout_depth, max_samples)
# so optimization maximizes decision quality per unit compute.
# ---------------------------------------------------------------------------
JOINT_PARAM_SPACE: Dict[str, Tuple[float, float, bool]] = {
    # 1. Material Values (mat_vals[0..4]: Pawn, Knight, Bishop, Rook, Queen)
    "mat_val_0":                      (75,    135,   True),
    "mat_val_1":                      (250,   410,   True),
    "mat_val_2":                      (260,   430,   True),
    "mat_val_3":                      (420,   640,   True),
    "mat_val_4":                      (780,   1180,  True),

    # 2. Pawn Rank Progression Curve (pawn_rank_bonus[1..6]; ranks 0 & 7 fixed at 0)
    "pawn_rank_1":                    (0,     12,    True),
    "pawn_rank_2":                    (0,     22,    True),
    "pawn_rank_3":                    (2,     36,    True),
    "pawn_rank_4":                    (6,     55,    True),
    "pawn_rank_5":                    (12,    85,    True),
    "pawn_rank_6":                    (20,    130,   True),

    # 3. Castling & King Safety
    "castling_incentive":             (100,   750,   True),
    "center_king_penalty":            (100,   650,   True),
    "missing_shield_penalty":         (20,    200,   True),
    "open_file_king_penalty":         (40,    350,   True),

    # 4. VOI & Outcome-Coupled Active Sensing
    "voi_new_tile":                   (5,     150,   True),
    "voi_enemy_half":                 (50,    700,   True),
    "voi_king_ray":                   (200,   2800,  True),
    "voi_king_defense":               (200,   2500,  True),
    "voi_king_perimeter":             (200,   2500,  True),
    "scout_entropy_weight":           (0,     3200,  True),
    "voi_capture_origin_inspection":  (400,   4000,  True),
    "voi_advanced_target_inspection": (150,   2000,  True),
    "scout_sample_cap":               (16,    128,   True),
    "scout_divergence_cap":           (500.0, 5000.0, False),
    "scout_temperature":              (40.0,  400.0, False),
    "scout_mobility_weight":          (0.0,   75.0,  False),
    "scout_king_ray_scale":           (0.0,   1.0,   False),
    "scout_heatmap_scale":            (0.0,   1.0,   False),

    # 5. BSMCME / GRAVE / DCFR Search
    "bsmcme_c":                       (0.15,  2.00,  False),
    "bsmcme_variance_pen":            (0.00,  0.45,  False),
    "dcfr_alpha":                     (0.50,  2.50,  False),
    "dcfr_gamma":                     (0.50,  3.50,  False),
    "dcfr_optimism":                  (0.00,  1.00,  False),
    "purification_threshold":         (0.05,  0.55,  False),
    "grave_ref_threshold":            (8,     96,    True),
    "rave_equiv_k":                   (20.0,  300.0, False),

    # 6. Tactical Horizon & Rollout Policy
    "quiescence_depth":               (2,     6,     True),
    "quiescence_delta_margin":        (500,   2000,  True),
    "eval_tanh_scale":                (600.0, 2400.0, False),
    "rollout_history_prob":           (30,    100,   True),
    "king_threat_extension":          (0,     2,     True),

    # 7. Auxiliary SIR Belief Filter & Kinematic Diffusion
    "belief_max_attempt_factor":      (12,    64,    True),
    "belief_ledger_limit":            (16,    128,   True),
    "sir_bank_min":                   (64,    256,   True),
    "sir_bank_mid":                   (128,   512,   True),
    "sir_bank_max":                   (256,   768,   True),
    "sir_resample_threshold":         (0.30,  0.85,  False),
    "sir_rejuv_divisor":              (6,     32,    True),
    "apf_mismatch_decay":             (0.05,  0.65,  False),
    "obs_match_boost":                (2.0,   16.0,  False),
    "diffusion_base_steps":           (1,     6,     True),
    "diffusion_ply_divisor":          (3,     12,    True),
    "diffusion_knight_mult":          (0.80,  2.50,  False),
    "diffusion_pawn_mult":            (0.15,  1.00,  False),
    "castle_sample_min_ply":          (4,     20,    True),

    # 8. Risk Heatmap & Fog Asymmetry
    "belief_heatmap_weight":          (200.0, 3200.0, False),
    "belief_heatmap_major_multiplier":(1.0,   3.5,   False),
    "belief_heatmap_king_multiplier": (2.0,   10.0,  False),
    "belief_heatmap_risk_floor":      (0.05,  0.50,  False),
    "belief_high_value_likelihood":   (0.25,  1.00,  False),
    "exposure_penalty":               (50,    550,   True),
    "hidden_attack_bonus":            (15,    220,   True),
}

PARAM_KEYS: List[str] = list(JOINT_PARAM_SPACE.keys())


# ---------------------------------------------------------------------------
# Mathematical Manifold Projection & Constraint Enforcement
# ---------------------------------------------------------------------------
def project_to_feasible_manifold(flat_params: Dict[str, float]) -> Dict[str, Any]:
    """
    Projects raw candidate parameters onto the mathematically feasible domain:
      1. Box-clipping to [lo, hi] for all 58 coordinates.
      2. Strict chess material hierarchy: Pawn < Knight <= Bishop < Rook < Queen.
      3. Isotonic monotonicity on pawn advancement: 0 <= b_1 <= b_2 <= ... <= b_6.
      4. Ordered SIR bank hierarchy: sir_bank_min <= sir_bank_mid <= sir_bank_max.
      5. Integer rounding & packing into EngineConfig arrays (mat_vals, pawn_rank_bonus).
    """
    s: Dict[str, float] = {}
    for k in PARAM_KEYS:
        lo, hi, _ = JOINT_PARAM_SPACE[k]
        s[k] = max(lo, min(hi, float(flat_params[k])))

    # Constraint 1: Strict material ordering with minimum tactical margins
    s["mat_val_1"] = max(s["mat_val_1"], s["mat_val_0"] + 120.0)
    s["mat_val_2"] = max(s["mat_val_2"], s["mat_val_1"])
    s["mat_val_3"] = max(s["mat_val_3"], s["mat_val_2"] + 90.0)
    s["mat_val_4"] = max(s["mat_val_4"], s["mat_val_3"] + 250.0)

    # Constraint 2: Isotonic monotonicity for pawn rank progression (ranks 1..6)
    pawn_curve = np.array([s[f"pawn_rank_{r}"] for r in range(1, 7)], dtype=np.float64)
    pawn_curve = np.maximum.accumulate(pawn_curve)
    for idx, r in enumerate(range(1, 7)):
        lo, hi, _ = JOINT_PARAM_SPACE[f"pawn_rank_{r}"]
        s[f"pawn_rank_{r}"] = max(lo, min(hi, float(pawn_curve[idx])))

    # Constraint 3: Ordered SIR particle bank capacities
    s["sir_bank_mid"] = max(s["sir_bank_mid"], s["sir_bank_min"])
    s["sir_bank_max"] = max(s["sir_bank_max"], s["sir_bank_mid"])

    # Final box-clip & cast
    casted: Dict[str, Any] = {}
    for k in PARAM_KEYS:
        lo, hi, is_int = JOINT_PARAM_SPACE[k]
        val = max(lo, min(hi, s[k]))
        casted[k] = int(round(val)) if is_int else round(val, 5)

    out: Dict[str, Any] = {
        "mat_vals": [casted[f"mat_val_{i}"] for i in range(5)],
        "pawn_rank_bonus": [0] + [casted[f"pawn_rank_{r}"] for r in range(1, 7)] + [0],
    }
    for k, v in casted.items():
        if not k.startswith("mat_val_") and not k.startswith("pawn_rank_"):
            out[k] = v
    return out


def unpack_config_to_flat(cfg_dict: Dict[str, Any]) -> Dict[str, float]:
    """Unpacks an EngineConfig / ANCHOR_CHAMPION dictionary into the 58-D flat vector."""
    base = p64.EngineConfig().to_dict()
    base.update(cfg_dict)

    flat: Dict[str, float] = {}
    mat = base.get("mat_vals", [100, 320, 335, 500, 950])
    for i in range(5):
        flat[f"mat_val_{i}"] = float(mat[i])

    prb = base.get("pawn_rank_bonus", [0, 0, 3, 7, 12, 20, 33, 0])
    for r in range(1, 7):
        flat[f"pawn_rank_{r}"] = float(prb[r])

    for k in PARAM_KEYS:
        if k not in flat:
            lo, hi, _ = JOINT_PARAM_SPACE[k]
            flat[k] = max(lo, min(hi, float(base.get(k, 0.5 * (lo + hi)))))
    return flat


def build_constrained_agent(
    name: str,
    depth: int,
    samples: int,
    iters: int,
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
        is_random=False,
        params=merged,
    )


# ---------------------------------------------------------------------------
# Stage 1: Maximin Space-Filling Latin Hypercube Design + Interaction ANOVA
# ---------------------------------------------------------------------------
def generate_maximin_lhs(n_samples: int, seed: int, n_restarts: int = 40) -> List[Dict[str, Any]]:
    """
    Constructs a Maximin Latin Hypercube Design (Morris & Mitchell 1995) over [0, 1]^D,
    projected onto the feasible constraint manifold.
    """
    rng = np.random.default_rng(seed)
    d = len(PARAM_KEYS)
    best_u = None
    best_min_dist = -1.0

    for _ in range(n_restarts):
        u = np.zeros((n_samples, d), dtype=np.float64)
        for j in range(d):
            perm = rng.permutation(n_samples)
            u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / n_samples

        # Pairwise Euclidean distance matrix
        diff = u[:, None, :] - u[None, :, :]
        dist_mat = np.sqrt(np.sum(diff ** 2, axis=-1))
        np.fill_diagonal(dist_mat, np.inf)
        min_d = float(np.min(dist_mat))
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_u = u

    designs: List[Dict[str, Any]] = []
    for i in range(n_samples):
        raw_flat: Dict[str, float] = {}
        for j, k in enumerate(PARAM_KEYS):
            lo, hi, _ = JOINT_PARAM_SPACE[k]
            raw_flat[k] = lo + best_u[i, j] * (hi - lo)
        designs.append(project_to_feasible_manifold(raw_flat))
    return designs


def analyze_second_order_interactions(
    designs: List[Dict[str, Any]],
    elos: List[float],
    top_k: int = 15,
):
    """
    Fits an L2-regularized second-order polynomial response surface:
      y = beta_0 + sum_i beta_i x_i + sum_{i < j} gamma_{ij} x_i x_j
    and reports Leave-One-Out Cross-Validated R^2 and top interaction synergies.
    """
    n = len(designs)
    d = len(PARAM_KEYS)
    if n < 25:
        print("[!] Increase --candidates >= 40 for reliable second-order interaction decomposition.")
        return

    X = np.zeros((n, d), dtype=np.float64)
    for i, cfg in enumerate(designs):
        flat = unpack_config_to_flat(cfg)
        for j, k in enumerate(PARAM_KEYS):
            lo, hi, _ = JOINT_PARAM_SPACE[k]
            X[i, j] = 2.0 * (flat[k] - lo) / max(1e-9, hi - lo) - 1.0

    y = np.asarray(elos, dtype=np.float64) - np.mean(elos)

    cols = [X[:, j] for j in range(d)]
    names = list(PARAM_KEYS)
    for j1, j2 in itertools.combinations(range(d), 2):
        cols.append(X[:, j1] * X[:, j2])
        names.append(f"{PARAM_KEYS[j1]}  x  {PARAM_KEYS[j2]}")

    Phi = np.column_stack(cols)
    lam = 8.0
    K = Phi @ Phi.T + lam * np.eye(n)
    K_inv = np.linalg.inv(K)
    alpha_dual = K_inv @ y
    coef = Phi.T @ alpha_dual

    # Exact LOOCV residuals via hat-matrix diagonal trick: e_loo_i = alpha_i / K_inv_{ii}
    loo_err = alpha_dual / np.diag(K_inv)
    r2_loo = 1.0 - (np.sum(loo_err ** 2) / max(1e-9, np.sum(y ** 2)))

    ranked = sorted(zip(names, coef), key=lambda kv: abs(kv[1]), reverse=True)
    print("\n" + "=" * 102)
    print(f" SECOND-ORDER RESPONSE SURFACE & INTERACTION DECOMPOSITION (LOOCV R^2 = {r2_loo:.3f})")
    print("=" * 102)
    print(f"{'TERM / PAIRWISE INTERACTION':<70} {'ELO EFFECT':>12} {'COUPLING TYPE'}")
    print("-" * 102)
    for name, w in ranked[:top_k]:
        kind = "INTERACTION" if "  x  " in name else "MAIN EFFECT"
        sign = "+" if w > 0 else "-"
        print(f"{name:<70} {w:>+10.2f}   {kind} ({sign})")
    print("=" * 102 + "\n")


def run_lhs_screening(
    n_candidates: int,
    degree: int,
    pairs_per_match: int,
    workers: int,
    out_dir: str,
    seed: int,
):
    os.makedirs(out_dir, exist_ok=True)
    d = BOT_CONFIGS["intermediate"]["depth"]
    s = BOT_CONFIGS["intermediate"]["samples"]
    it = BOT_CONFIGS["intermediate"]["iters"]

    anchor = build_constrained_agent("Anchor_Default", depth=d, samples=s, iters=it)
    designs = generate_maximin_lhs(n_candidates, seed=seed)
    specs = [anchor] + [
        build_constrained_agent(f"LHS_{i:02d}", depth=d, samples=s, iters=it, overrides=cfg)
        for i, cfg in enumerate(designs)
    ]

    # Balanced k-regular graph tournament where every candidate plays Anchor + k random peers
    rng = np.random.default_rng(seed)
    n_tot = len(specs)
    edges = set()
    for i in range(1, n_tot):
        edges.add((0, i))
        pool_peers = [p for p in range(1, n_tot) if p != i]
        chosen = rng.choice(pool_peers, size=min(degree, len(pool_peers)), replace=False)
        for p in chosen:
            edges.add((min(i, int(p)), max(i, int(p))))

    tasks = []
    idx = 0
    for i, j in sorted(edges):
        for _ in range(pairs_per_match):
            idx += 1
            s1 = (seed * 1009 + idx * 37) & 0x7FFFFFFF
            s2 = (s1 + 100003) & 0x7FFFFFFF
            tasks.append((specs[i], specs[j], s1, 110, None, "lhs_screen"))
            tasks.append((specs[j], specs[i], s2, 110, None, "lhs_screen"))

    print("=" * 112)
    print(f" STAGE 1: MAXIMIN LATIN HYPERCUBE JOINT DESIGN ({n_candidates} Vectors x {len(PARAM_KEYS)}D | {len(tasks)} Games)")
    print("=" * 112)

    agg = TelemetryAggregator([sp.name for sp in specs])
    done = 0
    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
            done += 1
            agg.record_game(res)
            if done % 25 == 0 or done == len(tasks):
                rate = done / max(1e-3, time.perf_counter() - t0)
                sys.stdout.write(f"\r[LHS-58D] {done}/{len(tasks)} games ({rate:.2f} games/s)")
                sys.stdout.flush()

    elos = solve_bradley_terry(agg.names, agg.W, agg.N, anchor_name="Anchor_Default", anchor_elo=1500.0)
    ranked_cands = sorted(range(n_candidates), key=lambda i: elos[f"LHS_{i:02d}"][0], reverse=True)

    print("\n\n" + "-" * 112)
    print(f"{'RANK':<6} {'CANDIDATE':<14} {'BT-ELO (±95%)':<16} {'SCORE %':<10} {'KEY JOINT PARAMETERS'}")
    print("-" * 112)
    for r, idx_c in enumerate(ranked_cands[:12], 1):
        nm = f"LHS_{idx_c:02d}"
        elo, ci = elos[nm]
        st = agg.agents[nm]
        tot = max(1, st["wins"] + st["draws"] + st["losses"])
        sc = ((st["wins"] + 0.5 * st["draws"]) / tot) * 100.0
        cfg = designs[idx_c]
        summary = (
            f"c={cfg['bsmcme_c']:.2f}, var={cfg['bsmcme_variance_pen']:.2f}, "
            f"hm={cfg['belief_heatmap_weight']:.0f}, cap_voi={cfg['voi_capture_origin_inspection']}, "
            f"dcfr_a={cfg['dcfr_alpha']:.2f}, qd={cfg['quiescence_depth']}, mat={cfg['mat_vals']}"
        )
        print(f"#{r:<5} {nm:<14} {elo:>6.1f} ±{ci:<5.1f}   {sc:>6.1f}%   {summary}")

    cand_elos = [elos[f"LHS_{i:02d}"][0] for i in range(n_candidates)]
    analyze_second_order_interactions(designs, cand_elos, top_k=15)

    best_idx = ranked_cands[0]
    out_path = os.path.join(out_dir, "lhs_best.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_candidate": f"LHS_{best_idx:02d}",
            "best_elo": elos[f"LHS_{best_idx:02d}"][0],
            "best_params": designs[best_idx],
            "all_results": [
                {"name": f"LHS_{i:02d}", "elo": elos[f"LHS_{i:02d}"][0], "params": designs[i]}
                for i in ranked_cands
            ],
        }, f, indent=2)
    print(f"[SUCCESS] Saved best constrained 58-D LHS configuration to {out_path}")


# ---------------------------------------------------------------------------
# Stage 2: Constrained Antithetic CRN SPSA with Polyak-Ruppert Averaging
# ---------------------------------------------------------------------------
def run_spsa_optimization(
    steps: int,
    pairs_per_step: int,
    workers: int,
    out_dir: str,
    init_json: str = "",
    seed: int = 2026,
):
    os.makedirs(out_dir, exist_ok=True)
    d_dim = len(PARAM_KEYS)

    if init_json and os.path.exists(init_json):
        with open(init_json, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        src = loaded.get("best_params", loaded)
        theta_flat = unpack_config_to_flat(src)
    else:
        theta_flat = unpack_config_to_flat(ANCHOR_CHAMPION)

    # Normalize to [0, 1]^D
    theta_norm = np.array(
        [(theta_flat[k] - JOINT_PARAM_SPACE[k][0]) / max(1e-9, JOINT_PARAM_SPACE[k][1] - JOINT_PARAM_SPACE[k][0]) for k in PARAM_KEYS],
        dtype=np.float64,
    )

    # Spall (1998) asymptotic SPSA step-size schedules
    a0 = 0.040
    c0 = 0.075
    A_stab = max(10.0, 0.12 * steps)
    alpha_exp = 0.602
    gamma_exp = 0.101

    d = BOT_CONFIGS["intermediate"]["depth"]
    s = BOT_CONFIGS["intermediate"]["samples"]
    it = BOT_CONFIGS["intermediate"]["iters"]

    rng = np.random.default_rng(seed)
    history = []
    tail_start = max(1, int(0.70 * steps))
    tail_iterates: List[np.ndarray] = []

    def norm_to_projected_cfg(vec: np.ndarray) -> Dict[str, Any]:
        raw = {}
        for idx_k, key in enumerate(PARAM_KEYS):
            lo, hi, _ = JOINT_PARAM_SPACE[key]
            raw[key] = lo + vec[idx_k] * (hi - lo)
        return project_to_feasible_manifold(raw)

    print("=" * 112)
    print(f" STAGE 2: CONSTRAINED ANTITHETIC CRN-SPSA ({d_dim}D | {steps} Steps | {pairs_per_step * 2} Games/Step)")
    print("=" * 112)

    with mp.Pool(processes=workers) as pool:
        for k_step in range(1, steps + 1):
            ak = a0 / ((A_stab + k_step) ** alpha_exp)
            ck = c0 / (k_step ** gamma_exp)

            delta = rng.choice([-1.0, 1.0], size=d_dim)
            t_plus = np.clip(theta_norm + ck * delta, 0.0, 1.0)
            t_minus = np.clip(theta_norm - ck * delta, 0.0, 1.0)

            cfg_plus = norm_to_projected_cfg(t_plus)
            cfg_minus = norm_to_projected_cfg(t_minus)

            agent_plus = build_constrained_agent(f"SPSA_Plus_{k_step}", depth=d, samples=s, iters=it, overrides=cfg_plus)
            agent_minus = build_constrained_agent(f"SPSA_Minus_{k_step}", depth=d, samples=s, iters=it, overrides=cfg_minus)

            # Common Random Numbers (CRN): identical seeds across color-swapped pairs
            tasks = []
            for p_idx in range(pairs_per_step):
                crn_seed = (seed * 7919 + k_step * 997 + p_idx * 37) & 0x7FFFFFFF
                tasks.append((agent_plus, agent_minus, crn_seed, 110, None, "spsa"))
                tasks.append((agent_minus, agent_plus, crn_seed, 110, None, "spsa"))

            plus_pts = 0.0
            total_g = len(tasks)
            for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
                plus_is_w = (res.white_name == agent_plus.name)
                if res.winner == -1:
                    plus_pts += 0.5
                elif (res.winner == 0 and plus_is_w) or (res.winner == 1 and not plus_is_w):
                    plus_pts += 1.0

            win_rate_plus = plus_pts / max(1, total_g)
            diff = (2.0 * win_rate_plus) - 1.0

            g_hat = diff / (2.0 * ck * delta)
            theta_norm = np.clip(theta_norm + ak * g_hat, 0.0, 1.0)

            if k_step >= tail_start:
                tail_iterates.append(theta_norm.copy())

            current_cfg = norm_to_projected_cfg(theta_norm)
            history.append({
                "step": k_step,
                "win_rate_plus": round(win_rate_plus, 4),
                "ak": round(ak, 5),
                "ck": round(ck, 5),
                "params": current_cfg,
            })

            print(
                f"[Step {k_step:03d}/{steps:03d}] theta+ WR: {win_rate_plus * 100:5.1f}% | "
                f"c={current_cfg['bsmcme_c']:.2f}, var={current_cfg['bsmcme_variance_pen']:.2f}, "
                f"hm={current_cfg['belief_heatmap_weight']:.0f}, cap_voi={current_cfg['voi_capture_origin_inspection']}, "
                f"dcfr_a={current_cfg['dcfr_alpha']:.2f}, mat={current_cfg['mat_vals']}"
            )

            if k_step % 10 == 0 or k_step == steps:
                polyak_vec = np.mean(tail_iterates, axis=0) if tail_iterates else theta_norm
                polyak_cfg = norm_to_projected_cfg(polyak_vec)
                ckpt_path = os.path.join(out_dir, "spsa_checkpoint.json")
                with open(ckpt_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "best_params": polyak_cfg,
                        "last_step_params": current_cfg,
                        "polyak_tail_samples": len(tail_iterates),
                        "history": history,
                    }, f, indent=2)

    polyak_vec = np.mean(tail_iterates, axis=0) if tail_iterates else theta_norm
    final_cfg = norm_to_projected_cfg(polyak_vec)
    print("\n" + "=" * 112)
    print(f" FINAL POLYAK-RUPPERT AVERAGED 58-D CONFIG (Averaged over final {len(tail_iterates)} steps)")
    print("=" * 112)
    print(json.dumps(final_cfg, indent=2))


# ---------------------------------------------------------------------------
# Stage 3: Wald Sequential Probability Ratio Test (SPRT) Certification
# ---------------------------------------------------------------------------
def run_sprt_verification(
    candidate_json: str,
    elo0: float,
    elo1: float,
    alpha: float,
    beta: float,
    max_pairs: int,
    workers: int,
    seed: int,
):
    """
    Trinomial W/D/L Sequential Probability Ratio Test (Wald 1945 / Fishtest standard)
    certifying H1 (Elo = elo1) vs H0 (Elo = elo0) against ANCHOR_CHAMPION.
    """
    with open(candidate_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    cand_params = project_to_feasible_manifold(unpack_config_to_flat(loaded.get("best_params", loaded)))

    d = BOT_CONFIGS["advanced"]["depth"]
    s = BOT_CONFIGS["advanced"]["samples"]
    it = BOT_CONFIGS["advanced"]["iters"]

    cand = build_constrained_agent("Candidate_58D", depth=d, samples=s, iters=it, overrides=cand_params)
    anchor = build_constrained_agent("Anchor_Champion", depth=d, samples=s, iters=it)

    lower_bound = math.log(beta / (1.0 - alpha))
    upper_bound = math.log((1.0 - beta) / alpha)

    def elo_to_score(elo_diff: float) -> float:
        return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)

    wins = draws = losses = 0
    llr = 0.0
    verdict = "INCONCLUSIVE (MAX GAMES REACHED)"

    print("=" * 108)
    print(f" STAGE 3: WALD SPRT CERTIFICATION | H0: Elo+{elo0:.1f} vs H1: Elo+{elo1:.1f} | Bounds [{lower_bound:.2f}, {upper_bound:.2f}]")
    print("=" * 108)

    batch_pairs = max(4, workers // 2)
    with mp.Pool(processes=workers) as pool:
        pair_idx = 0
        while pair_idx < max_pairs:
            cur_batch = min(batch_pairs, max_pairs - pair_idx)
            tasks = []
            for _ in range(cur_batch):
                pair_idx += 1
                s1_seed = (seed * 65537 + pair_idx * 41) & 0x7FFFFFFF
                tasks.append((cand, anchor, s1_seed, 120, None, "sprt"))
                tasks.append((anchor, cand, s1_seed, 120, None, "sprt"))

            for res in pool.imap_unordered(_play_canonical_match, tasks, chunksize=4):
                cand_is_w = (res.white_name == cand.name)
                if res.winner == -1:
                    draws += 1
                elif (res.winner == 0 and cand_is_w) or (res.winner == 1 and not cand_is_w):
                    wins += 1
                else:
                    losses += 1

            n_tot = wins + draws + losses
            if n_tot >= 10:
                w_rate = max(1e-6, wins / n_tot)
                d_rate = max(1e-6, draws / n_tot)
                l_rate = max(1e-6, losses / n_tot)
                # Trinomial variance v = w*(1 - s)^2 + d*(0.5 - s)^2 + l*(0 - s)^2
                s_emp = w_rate + 0.5 * d_rate
                var_emp = max(1e-4, w_rate * (1.0 - s_emp) ** 2 + d_rate * (0.5 - s_emp) ** 2 + l_rate * (0.0 - s_emp) ** 2)
                llr = n_tot * (s1 - s0) * (2.0 * s_emp - s0 - s1) / (2.0 * var_emp)

            pts = wins + 0.5 * draws
            p_hat, ci_lo, ci_hi = wilson_interval(pts, max(1, n_tot))
            sys.stdout.write(
                f"\r[SPRT] Games: {n_tot:4d} | W-D-L: {wins}-{draws}-{losses} | "
                f"Score: {p_hat * 100:5.1f}% [{ci_lo * 100:4.1f}%, {ci_hi * 100:4.1f}%] | "
                f"LLR: {llr:+.2f} / [{lower_bound:.2f}, {upper_bound:.2f}]"
            )
            sys.stdout.flush()

            if llr >= upper_bound:
                verdict = "H1 ACCEPTED (CANDIDATE CERTIFIED SUPERIOR)"
                break
            if llr <= lower_bound:
                verdict = "H0 ACCEPTED (NO STATISTICALLY SIGNIFICANT GAIN)"
                break

    print(f"\n\n[VERDICT] {verdict} (Final LLR = {llr:+.3f}, Games = {wins + draws + losses})\n")


def main():
    parser = argparse.ArgumentParser(description="NeurIPS-Grade 58-D Constrained Joint Tuner & SPRT Suite")
    parser.add_argument("--mode", choices=["lhs", "spsa", "sprt"], required=True)
    parser.add_argument("--candidates", type=int, default=72, help="LHS joint candidate count")
    parser.add_argument("--degree", type=int, default=6, help="Peer opponents per candidate in LHS sparse tournament")
    parser.add_argument("--steps", type=int, default=100, help="SPSA iterations")
    parser.add_argument("--pairs", type=int, default=20, help="Color-swapped paired sets per match/step")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument("--out-dir", type=str, default="experiments/joint_tuning_58d")
    parser.add_argument("--init-json", type=str, default="", help="JSON checkpoint for SPSA init or SPRT candidate")
    parser.add_argument("--elo0", type=float, default=0.0, help="SPRT H0 Elo margin")
    parser.add_argument("--elo1", type=float, default=25.0, help="SPRT H1 Elo margin")
    parser.add_argument("--max-pairs", type=int, default=400, help="Max paired games for SPRT")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.mode == "lhs":
        run_lhs_screening(args.candidates, args.degree, args.pairs, args.workers, args.out_dir, args.seed)
    elif args.mode == "spsa":
        run_spsa_optimization(args.steps, args.pairs, args.workers, args.out_dir, args.init_json, args.seed)
    else:
        if not args.init_json:
            raise ValueError("--init-json is required for --mode sprt")
        run_sprt_verification(args.init_json, args.elo0, args.elo1, 0.05, 0.05, args.max_pairs, args.workers, args.seed)


if __name__ == "__main__":
    mp.freeze_support()
    main()