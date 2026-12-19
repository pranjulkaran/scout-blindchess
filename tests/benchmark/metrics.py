"""
@file tests/benchmark/metrics.py
@brief Statistical solvers (Bradley-Terry MLE, Wilson 95% CIs, exact p-values),
       POMDP belief calibration metrics (Brier Score, ECE, Shannon Entropy),
       and automated tactical telemetry auditing.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import numpy as np


@dataclass
class GameTelemetry:
    white_name: str
    black_name: str
    winner: int                 # 0: White, 1: Black, -1: Draw
    plies: int
    termination_reason: str
    duration_s: float
    white_captures: int = 0
    black_captures: int = 0
    white_scouts_total: int = 0
    black_scouts_total: int = 0
    white_scouts_redundant: int = 0   # Scouts that revealed 0 new fog tiles
    black_scouts_redundant: int = 0
    white_tiles_cleared: int = 0      # Total new fog squares illuminated
    black_tiles_cleared: int = 0
    white_enemies_spotted: int = 0    # Total hidden enemy pieces spotted
    black_enemies_spotted: int = 0
    white_aggression: float = 0.0
    black_aggression: float = 0.0
    white_king_shield: float = 0.0
    black_king_shield: float = 0.0
    white_open_file_rate: float = 0.0
    black_open_file_rate: float = 0.0
    white_vetoes: int = 0
    black_vetoes: int = 0
    avg_decision_ms: float = 0.0
    p95_decision_ms: float = 0.0
    game_id: str = ""
    error: Optional[str] = None


def wilson_interval(successes: float, total: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Computes empirical score rate and 95% Wilson score confidence interval."""
    if total <= 0:
        return 0.50, 0.0, 1.0
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    centre = (p + (z ** 2) / (2.0 * total)) / denom
    spread = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return p, max(0.0, centre - spread), min(1.0, centre + spread)


def two_sided_z_pvalue(successes: float, total: int, null_p: float = 0.5) -> float:
    """Two-sided normal-approximation p-value testing score != 50%."""
    if total <= 0:
        return 1.0
    p_hat = successes / total
    se = math.sqrt(null_p * (1.0 - null_p) / total)
    if se <= 1e-12:
        return 1.0
    z = abs(p_hat - null_p) / se
    return math.erfc(z / math.sqrt(2.0))


def solve_bradley_terry(
    names: List[str],
    win_matrix: np.ndarray,
    total_matrix: np.ndarray,
    anchor_name: Optional[str] = None,
    anchor_elo: float = 1500.0,
    max_iter: int = 400,
) -> Dict[str, Tuple[float, float]]:
    """
    Minorization-Maximization MLE solver for latent Bradley-Terry strength.
    Sums bidirectional pair games (total_matrix[i, j] + total_matrix[j, i])
    to match total wins across both White and Black legs.
    """
    n = len(names)
    gamma = np.ones(n, dtype=np.float64)

    for _ in range(max_iter):
        old_gamma = gamma.copy()
        for i in range(n):
            wins_i = float(np.sum(win_matrix[i, :])) + 1e-6
            denom = 0.0
            for j in range(n):
                if i != j:
                    pair_games = float(total_matrix[i, j] + total_matrix[j, i])
                    if pair_games > 0.0:
                        denom += pair_games / (gamma[i] + gamma[j])
            gamma[i] = max(1e-9, wins_i / max(1e-9, denom))

        if anchor_name and anchor_name in names:
            gamma /= gamma[names.index(anchor_name)]
        else:
            gamma /= np.exp(np.mean(np.log(np.maximum(gamma, 1e-9))))

        if np.max(np.abs(gamma - old_gamma)) < 1e-8:
            break

    elos: Dict[str, Tuple[float, float]] = {}
    for i, name in enumerate(names):
        elo = anchor_elo + (400.0 / math.log(10.0)) * math.log(max(gamma[i], 1e-9))
        matches_i = float(np.sum(total_matrix[i, :]) + np.sum(total_matrix[:, i]))
        ci_spread = (1.96 * 400.0 / math.log(10.0)) / math.sqrt(max(matches_i, 1.0))
        elos[name] = (round(elo, 1), round(ci_spread, 1))
    return elos


def compute_brier_score(prob_dist_64: np.ndarray, true_squares: List[int]) -> float:
    """
    Proper Brier scoring rule over the 64-square belief distribution:
    BS = sum_{sq=0..63} (p_sq - y_sq)^2, where y_sq = 1/k for k surviving instances.
    """
    if not true_squares:
        return 0.0
    target = np.zeros(64, dtype=np.float64)
    weight = 1.0 / len(true_squares)
    for sq in true_squares:
        if 0 <= sq < 64:
            target[sq] = weight
    p = np.asarray(prob_dist_64, dtype=np.float64)
    p_sum = float(np.sum(p))
    if p_sum > 0:
        p = p / p_sum
    return float(np.sum((p - target) ** 2))


def shannon_entropy_bits(prob_dist_64: np.ndarray) -> float:
    """Computes Shannon entropy H(X) in bits over a 64-square belief map."""
    p = np.asarray(prob_dist_64, dtype=np.float64)
    p = p[p > 1e-12]
    if p.size == 0:
        return 0.0
    p = p / np.sum(p)
    return float(-np.sum(p * np.log2(p)))


class TelemetryAggregator:
    """Aggregates match outcomes, POMDP scouting efficiency, and heuristic balance diagnostics."""

    def __init__(self, agent_names: List[str]):
        self.names = list(agent_names)
        self.idx = {name: i for i, name in enumerate(self.names)}
        n = len(self.names)
        self.W = np.zeros((n, n), dtype=np.float64)
        self.N = np.zeros((n, n), dtype=np.float64)
        self.h2h = {a: {b: {"W": 0, "D": 0, "L": 0} for b in self.names} for a in self.names}
        self.records: List[GameTelemetry] = []

        self.agents: Dict[str, Dict[str, Any]] = {
            name: {
                "wins": 0, "draws": 0, "losses": 0,
                "white_wins": 0, "black_wins": 0,
                "white_games": 0, "black_games": 0,
                "win_plies": [], "all_plies": [],
                "durations": [], "decision_ms": [],
                "scouts_total": 0, "scouts_redundant": 0,
                "tiles_cleared": 0, "enemies_spotted": 0,
                "captures": 0,
                "aggression": [], "king_shield": [],
                "open_file": [], "vetoes": 0,
            }
            for name in self.names
        }

    def record_game(self, res: GameTelemetry):
        self.records.append(res)
        w, b = res.white_name, res.black_name
        iw, ib = self.idx[w], self.idx[b]
        self.N[iw, ib] += 1.0

        sw, sb = self.agents[w], self.agents[b]
        sw["white_games"] += 1
        sb["black_games"] += 1
        sw["all_plies"].append(res.plies)
        sb["all_plies"].append(res.plies)
        sw["durations"].append(res.duration_s)
        sb["durations"].append(res.duration_s)
        if res.avg_decision_ms > 0:
            sw["decision_ms"].append(res.avg_decision_ms)
            sb["decision_ms"].append(res.avg_decision_ms)

        sw["scouts_total"] += res.white_scouts_total
        sw["scouts_redundant"] += res.white_scouts_redundant
        sw["tiles_cleared"] += res.white_tiles_cleared
        sw["enemies_spotted"] += res.white_enemies_spotted
        sw["captures"] += res.white_captures
        sw["aggression"].append(res.white_aggression)
        sw["king_shield"].append(res.white_king_shield)
        sw["open_file"].append(res.white_open_file_rate)
        sw["vetoes"] += res.white_vetoes

        sb["scouts_total"] += res.black_scouts_total
        sb["scouts_redundant"] += res.black_scouts_redundant
        sb["tiles_cleared"] += res.black_tiles_cleared
        sb["enemies_spotted"] += res.black_enemies_spotted
        sb["captures"] += res.black_captures
        sb["aggression"].append(res.black_aggression)
        sb["king_shield"].append(res.black_king_shield)
        sb["open_file"].append(res.black_open_file_rate)
        sb["vetoes"] += res.black_vetoes

        if res.winner == 0:
            self.W[iw, ib] += 1.0
            sw["wins"] += 1
            sw["white_wins"] += 1
            sw["win_plies"].append(res.plies)
            sb["losses"] += 1
            self.h2h[w][b]["W"] += 1
            self.h2h[b][w]["L"] += 1
        elif res.winner == 1:
            self.W[ib, iw] += 1.0
            sb["wins"] += 1
            sb["black_wins"] += 1
            sb["win_plies"].append(res.plies)
            sw["losses"] += 1
            self.h2h[b][w]["W"] += 1
            self.h2h[w][b]["L"] += 1
        else:
            self.W[iw, ib] += 0.5
            self.W[ib, iw] += 0.5
            sw["draws"] += 1
            sb["draws"] += 1
            self.h2h[w][b]["D"] += 1
            self.h2h[b][w]["D"] += 1

    def print_report(self, title: str, anchor_name: Optional[str] = None):
        elos = solve_bradley_terry(self.names, self.W, self.N, anchor_name=anchor_name)
        ranked = sorted(self.names, key=lambda nm: elos[nm][0], reverse=True)

        print("\n" + "=" * 128)
        print(f" {title}")
        print("=" * 128)
        print(
            f"{'RANK':<5} {'AGENT':<24} {'BT-ELO (±95%)':<15} {'SCORE %':<9} "
            f"{'95% WILSON CI':<17} {'W-D-L':<13} {'W/B WIN %':<13} {'FOG CLEAR %':<12} {'MATE PLY'}"
        )
        print("-" * 128)

        for rank, nm in enumerate(ranked, 1):
            st = self.agents[nm]
            tot = max(1, st["wins"] + st["draws"] + st["losses"])
            pts = st["wins"] + 0.5 * st["draws"]
            score_p, ci_lo, ci_hi = wilson_interval(pts, tot)
            elo, elo_ci = elos[nm]

            w_pct = (st["white_wins"] / max(1, st["white_games"])) * 100.0
            b_pct = (st["black_wins"] / max(1, st["black_games"])) * 100.0
            fog_clear_pct = (1.0 - (st["scouts_redundant"] / max(1, st["scouts_total"]))) * 100.0
            avg_mate = float(np.mean(st["win_plies"])) if st["win_plies"] else 0.0

            print(
                f"#{rank:<4} {nm:<24} {elo:>6.1f} ±{elo_ci:<5.1f}  "
                f"{score_p * 100:>6.1f}%   [{ci_lo * 100:4.1f}%, {ci_hi * 100:4.1f}%]   "
                f"{st['wins']:<3}-{st['draws']:<3}-{st['losses']:<3}   "
                f"{w_pct:4.1f}/{b_pct:4.1f}%   {fog_clear_pct:>7.1f}%     {avg_mate:5.1f}"
            )

        print("\n" + "-" * 128)
        print(" HEAD-TO-HEAD CROSSTABLE (ROW vs COLUMN: W-D-L)")
        print("-" * 128)
        header = "".join([f"{n[:13]:>15}" for n in ranked])
        print(f"{'':<24}" + header)
        for r in ranked:
            cells = []
            for c in ranked:
                if r == c:
                    cells.append(f"{'---':>15}")
                else:
                    m = self.h2h[r][c]
                    cells.append(f"{m['W']}-{m['D']}-{m['L']}".rjust(15))
            print(f"{r:<24}" + "".join(cells))

        print("\n" + "-" * 128)
        print(" POMDP TACTICAL & HEURISTIC TELEMETRY AUDIT")
        print("-" * 128)
        for nm in ranked:
            if "Random" in nm:
                continue
            st = self.agents[nm]
            scouts = max(1, st["scouts_total"])
            redundant_pct = (st["scouts_redundant"] / scouts) * 100.0
            tiles_per_scout = st["tiles_cleared"] / scouts
            spot_rate = (st["enemies_spotted"] / scouts) * 100.0
            avg_agg = float(np.mean(st["aggression"])) if st["aggression"] else 0.0
            avg_shd = float(np.mean(st["king_shield"])) if st["king_shield"] else 0.0
            avg_opn = float(np.mean(st["open_file"])) if st["open_file"] else 0.0
            avg_ms = float(np.mean(st["decision_ms"])) if st["decision_ms"] else 0.0
            print(
                f" • {nm:<20} | Lat: {avg_ms:5.1f}ms | Redundant Scout: {redundant_pct:4.1f}% "
                f"({tiles_per_scout:4.2f} tiles/scout, {spot_rate:4.1f}% spots) | "
                f"Adv: {avg_agg:4.2f} | Shield: {avg_shd:4.2f} | Open-King: {avg_opn:4.1f}%"
            )
        print("=" * 128 + "\n")