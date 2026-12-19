"""
@file evolution_extractor.py
@brief Turn-by-turn evolution pattern, Bradley-Terry MLE, and Glicko-2 extractor for POMDP-64 replays.
Aggregates color-dependent invariants, pure matrix transitions, and dynamic uncertainty bounds.
"""

import os
import gzip
import json
import math
import argparse
from datetime import datetime
from collections import defaultdict
import numpy as np  # type: ignore

# POMDP-64 Board & Piece Constants
FOG = -128
PIECE_WEIGHTS = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
CENTER_SQUARES = {27, 28, 35, 36}  # d4, e4, d5, e5

GLICKO_SCALE = 173.7177928

def decode_state(turn):
    """Decodes 8x8 matrix from full_state or 13-element bitboard state_bits."""
    if "full_state" in turn and isinstance(turn["full_state"], list):
        return np.array(turn["full_state"], dtype=np.int16)
    
    bits = turn.get("state_bits") or turn.get("raw_state")
    if bits and isinstance(bits, list) and len(bits) >= 12:
        matrix = np.zeros((8, 8), dtype=np.int16)
        vals = [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6]
        for i in range(12):
            bb = int(bits[i])
            val = vals[i]
            while bb > 0:
                lsb = bb & (-bb)
                sq = (lsb.bit_length() - 1)
                matrix[sq // 8, sq % 8] = val
                bb -= lsb
        return matrix
    return None

def normalize_sq(sq, color):
    """Normalize square to actor perspective: rank 0 is home backrank."""
    if color == 0:
        return sq
    r, f = sq // 8, sq % 8
    return (7 - r) * 8 + f

class Glicko2Agent:
    """Standard Glicko-2 rating tracking agent (Mark Glickman)."""
    def __init__(self, tau=0.5, default_r=1500.0, default_rd=350.0, default_vol=0.06):
        self.r = default_r
        self.rd = default_rd
        self.vol = default_vol
        self.tau = tau

    @property
    def mu(self):
        return (self.r - 1500.0) / GLICKO_SCALE

    @property
    def phi(self):
        return self.rd / GLICKO_SCALE

    def update(self, opp_r, opp_rd, outcome):
        """Sequential single-match update step (Illinois algorithm for volatility root)."""
        mu = self.mu
        phi = self.phi
        mu_j = (opp_r - 1500.0) / GLICKO_SCALE
        phi_j = opp_rd / GLICKO_SCALE

        g_phi_j = 1.0 / math.sqrt(1.0 + (3.0 * phi_j**2) / (math.pi**2))
        e = 1.0 / (1.0 + math.exp(-g_phi_j * (mu - mu_j)))

        v = 1.0 / (g_phi_j**2 * e * (1.0 - e))
        delta = v * (g_phi_j * (outcome - e))

        # Root finding for new volatility sigma'
        a = math.log(self.vol**2)
        def f(x):
            ex = math.exp(x)
            num = ex * (delta**2 - phi**2 - v - ex)
            den = 2.0 * ((phi**2 + v + ex)**2)
            return (num / den) - ((x - a) / (self.tau**2))

        A = a
        if delta**2 > (phi**2 + v):
            B = math.log(delta**2 - phi**2 - v)
        else:
            k = 1
            while f(a - k * self.tau) < 0:
                k += 1
            B = a - k * self.tau

        fa = f(A)
        fb = f(B)
        while abs(B - A) > 1e-6:
            C = A + (A - B) * fa / (fb - fa)
            fc = f(C)
            if fc * fb <= 0:
                A = B
                fa = fb
            else:
                fa /= 2.0
            B = C
            fb = fc

        new_vol = math.exp(A / 2.0)
        phi_star = math.sqrt(phi**2 + new_vol**2)

        new_phi = 1.0 / math.sqrt((1.0 / phi_star**2) + (1.0 / v))
        new_mu = mu + (new_phi**2) * (g_phi_j * (outcome - e))

        self.r = round(1500.0 + GLICKO_SCALE * new_mu, 2)
        self.rd = round(GLICKO_SCALE * new_phi, 2)
        self.vol = round(new_vol, 5)

class EvolutionExtractor:
    def __init__(self, experiment_dir):
        self.replays_dir = os.path.join(experiment_dir, "replays")
        self.output_file = os.path.join(experiment_dir, "evolution_patterns.json")
        
        self.glicko_agents = defaultdict(Glicko2Agent)
        self.glicko_history = defaultdict(list)
        
        # Color-specific Glicko tracking
        self.glicko_white = defaultdict(Glicko2Agent)
        self.glicko_black = defaultdict(Glicko2Agent)

        # Pairwise match outcomes: h2h[white_agent][black_agent] = {"w": white_wins, "b": black_wins, "d": draws}
        self.h2h_matrix = defaultdict(lambda: defaultdict(lambda: {"w": 0, "b": 0, "d": 0, "total": 0}))

        # Deep spatial, combat, and invariance stats
        self.agent_stats = defaultdict(lambda: {
            "games_played": {"all": 0, "white": 0, "black": 0},
            "wins": {"all": 0, "white": 0, "black": 0},
            "draws": {"all": 0, "white": 0, "black": 0},
            "losses": {"all": 0, "white": 0, "black": 0},
            "terminations": defaultdict(int),
            "total_turns": {"all": 0, "white": 0, "black": 0},
            "scouts": {"all": 0, "white": 0, "black": 0},
            "moves": {"all": 0, "white": 0, "black": 0},
            "illegals": {"all": 0, "white": 0, "black": 0},
            "fog_cleared": {"all": 0, "white": 0, "black": 0},
            "captures": {"all": 0, "white": 0, "black": 0},
            "center_control_events": {"white": 0, "black": 0},
            "scout_heatmap": {"white": [0]*64, "black": [0]*64},
            
            "paths": {
                "all": defaultdict(lambda: {"count": 0, "reward": 0.0}),
                "white": defaultdict(lambda: {"count": 0, "reward": 0.0}),
                "black": defaultdict(lambda: {"count": 0, "reward": 0.0}),
                "normalized": defaultdict(lambda: {"count": 0, "reward": 0.0})
            },
            
            "phase_paths": {
                c: {"early": defaultdict(int), "mid": defaultdict(int), "late": defaultdict(int)}
                for c in ["all", "white", "black"]
            },
            
            "step_data": defaultdict(lambda: {
                "count": {"all": 0, "white": 0, "black": 0},
                "scouts": {"all": 0, "white": 0, "black": 0},
                "moves": {"all": 0, "white": 0, "black": 0},
                "illegals": {"all": 0, "white": 0, "black": 0},
                "rewards": {"all": [], "white": [], "black": []},
                "fog_cleared": {"all": 0, "white": 0, "black": 0},
                "captures": {"all": 0, "white": 0, "black": 0},
                "material": {"all": [], "white": [], "black": []},
                "paths": {
                    "all": defaultdict(int),
                    "white": defaultdict(int),
                    "black": defaultdict(int),
                    "normalized": defaultdict(int)
                }
            })
        })

    def process_replays(self):
        if not os.path.exists(self.replays_dir):
            print(f"[ERROR] Replays directory not found: {self.replays_dir}")
            return

        replay_files = [f for f in os.listdir(self.replays_dir) if f.endswith(".json.gz") or f.endswith(".json")]
        if not replay_files:
            print("[WARN] No replay files found.")
            return

        games_with_meta = []
        for filename in replay_files:
            filepath = os.path.join(self.replays_dir, filename)
            try:
                opener = gzip.open if filename.endswith(".gz") else open
                with opener(filepath, "rt", encoding="utf-8") as f:
                    game = json.load(f)
                    ts = game.get("timestamp") or ""
                    games_with_meta.append((ts, filename, game))
            except Exception as e:
                print(f"[WARN] Failed to load {filename}: {e}")

        games_with_meta.sort(key=lambda x: x[0])
        print(f"[INFO] Processing {len(games_with_meta)} replays with Bradley-Terry & Glicko-2...")

        for game_idx, (_, _, game) in enumerate(games_with_meta, start=1):
            self._process_game(game, game_idx)

        self._export_data()

    def _process_game(self, game, match_seq):
        w_agent = game.get("white_agent", "Unknown_W")
        b_agent = game.get("black_agent", "Unknown_B")
        winner = game.get("winner", -1)
        reason = game.get("termination_reason", "UNKNOWN")

        # Update Head-to-Head pairwise counts
        h2h_cell = self.h2h_matrix[w_agent][b_agent]
        h2h_cell["total"] += 1
        if winner == 0:
            h2h_cell["w"] += 1
            s_white, s_black = 1.0, 0.0
        elif winner == 1:
            h2h_cell["b"] += 1
            s_white, s_black = 0.0, 1.0
        else:
            h2h_cell["d"] += 1
            s_white, s_black = 0.5, 0.5

        # Update Online Glicko-2
        gw = self.glicko_agents[w_agent]
        gb = self.glicko_agents[b_agent]
        w_old_r, w_old_rd = gw.r, gw.rd
        b_old_r, b_old_rd = gb.r, gb.rd

        gw.update(b_old_r, b_old_rd, s_white)
        gb.update(w_old_r, w_old_rd, s_black)

        # Color-specific Glicko-2
        self.glicko_white[w_agent].update(b_old_r, b_old_rd, s_white)
        self.glicko_black[b_agent].update(w_old_r, w_old_rd, s_black)

        self.glicko_history[w_agent].append({
            "match": match_seq, "r": gw.r, "rd": gw.rd, "vol": gw.vol, "side": "white"
        })
        self.glicko_history[b_agent].append({
            "match": match_seq, "r": gb.r, "rd": gb.rd, "vol": gb.vol, "side": "black"
        })

        # Process stats overview
        for agent, color_str, is_winner in [(w_agent, "white", winner == 0), (b_agent, "black", winner == 1)]:
            st = self.agent_stats[agent]
            st["games_played"]["all"] += 1
            st["games_played"][color_str] += 1
            st["terminations"][reason] += 1
            if is_winner:
                st["wins"]["all"] += 1
                st["wins"][color_str] += 1
            elif winner == -1:
                st["draws"]["all"] += 1
                st["draws"][color_str] += 1
            else:
                st["losses"]["all"] += 1
                st["losses"][color_str] += 1

        prev_state = None

        for turn_idx, turn in enumerate(game.get("history", [])):
            if turn.get("init_marker", False):
                prev_state = decode_state(turn)
                continue

            current_turn = turn.get("turn", 0)
            color_str = "white" if current_turn == 0 else "black"
            active_agent = w_agent if current_turn == 0 else b_agent
            step_num = turn.get("step", turn_idx)
            action = turn.get("action_idx", 0)
            reward = float(turn.get("reward", 0.0))
            is_illegal = turn.get("error") is not None

            from_sq, to_sq = action // 64, action % 64
            is_scout = (from_sq == to_sq)

            path_key = f"{from_sq}->{to_sq}"
            norm_from = normalize_sq(from_sq, current_turn)
            norm_to = normalize_sq(to_sq, current_turn)
            norm_path_key = f"{norm_from}->{norm_to}"

            st = self.agent_stats[active_agent]
            st["total_turns"]["all"] += 1
            st["total_turns"][color_str] += 1

            for c_key in ["all", color_str]:
                st["paths"][c_key][path_key]["count"] += 1
                st["paths"][c_key][path_key]["reward"] += reward
            st["paths"]["normalized"][norm_path_key]["count"] += 1
            st["paths"]["normalized"][norm_path_key]["reward"] += reward

            if is_illegal:
                st["illegals"]["all"] += 1
                st["illegals"][color_str] += 1
            elif is_scout:
                st["scouts"]["all"] += 1
                st["scouts"][color_str] += 1
                st["scout_heatmap"][color_str][from_sq] += 1
            else:
                st["moves"]["all"] += 1
                st["moves"][color_str] += 1

            phase = "early" if step_num <= 20 else ("mid" if step_num <= 50 else "late")
            st["phase_paths"]["all"][phase][path_key] += 1
            st["phase_paths"][color_str][phase][path_key] += 1

            s_data = st["step_data"][step_num]
            for c_key in ["all", color_str]:
                s_data["count"][c_key] += 1
                s_data["rewards"][c_key].append(reward)
                if is_illegal:
                    s_data["illegals"][c_key] += 1
                elif is_scout:
                    s_data["scouts"][c_key] += 1
                else:
                    s_data["moves"][c_key] += 1
                s_data["paths"][c_key][path_key] += 1
            s_data["paths"]["normalized"][norm_path_key] += 1

            curr_state = decode_state(turn)
            if curr_state is not None:
                my_pieces = curr_state[curr_state > 0] if current_turn == 0 else curr_state[curr_state < 0]
                mat_val = sum(PIECE_WEIGHTS.get(abs(int(p)), 0) for p in my_pieces)
                s_data["material"]["all"].append(mat_val)
                s_data["material"][color_str].append(mat_val)

                for sq in CENTER_SQUARES:
                    r, f = sq // 8, sq % 8
                    val = curr_state[r, f]
                    if (current_turn == 0 and val > 0) or (current_turn == 1 and val < 0):
                        st["center_control_events"][color_str] += 1

                if prev_state is not None:
                    prev_fog = int(np.sum(prev_state == FOG))
                    curr_fog = int(np.sum(curr_state == FOG))
                    if curr_fog < prev_fog:
                        diff = prev_fog - curr_fog
                        st["fog_cleared"]["all"] += diff
                        st["fog_cleared"][color_str] += diff
                        s_data["fog_cleared"]["all"] += diff
                        s_data["fog_cleared"][color_str] += diff

                    enemy_sign = -1 if current_turn == 0 else 1
                    prev_enemy = prev_state * enemy_sign > 0
                    curr_enemy = curr_state * enemy_sign > 0
                    if np.sum(curr_enemy) < np.sum(prev_enemy):
                        caps = int(np.sum(prev_enemy) - np.sum(curr_enemy))
                        st["captures"]["all"] += caps
                        st["captures"][color_str] += caps
                        s_data["captures"]["all"] += caps
                        s_data["captures"][color_str] += caps

            prev_state = curr_state

    def _fit_bradley_terry_with_white_advantage(self, max_iter=100, tol=1e-6):
        """
        Fits Bradley-Terry latent strengths gamma_i and White advantage alpha via Minorization-Maximization (MM).
        Log-odds model: P(i beats j as White) = (alpha * gamma_i) / (alpha * gamma_i + gamma_j)
        """
        agents = sorted(list(self.agent_stats.keys()))
        n = len(agents)
        if n < 2:
            return {}, 1.0, {}

        idx = {ag: i for i, ag in enumerate(agents)}
        
        W_white = np.zeros((n, n), dtype=np.float64)
        N_white = np.zeros((n, n), dtype=np.float64)

        for w_ag in agents:
            for b_ag, cell in self.h2h_matrix[w_ag].items():
                if b_ag in idx:
                    i, j = idx[w_ag], idx[b_ag]
                    score = cell["w"] + 0.5 * cell["d"]
                    W_white[i, j] = score
                    N_white[i, j] = cell["total"]

        gamma = np.ones(n, dtype=np.float64)
        alpha = 1.05  

        total_white_wins = float(np.sum(W_white))

        for _ in range(max_iter):
            old_gamma = gamma.copy()
            old_alpha = alpha

            for i in range(n):
                wins_i = np.sum(W_white[i, :]) + np.sum(N_white[:, i] - W_white[:, i]) + 1e-6
                denom = 0.0
                for j in range(n):
                    if i == j:
                        continue
                    if N_white[i, j] > 0:
                        denom += (alpha * N_white[i, j]) / (alpha * gamma[i] + gamma[j])
                    if N_white[j, i] > 0:
                        denom += N_white[j, i] / (alpha * gamma[j] + gamma[i])
                
                gamma[i] = max(1e-9, wins_i / max(1e-9, denom))

            alpha_denom = 0.0
            for i in range(n):
                for j in range(n):
                    if N_white[i, j] > 0:
                        alpha_denom += (gamma[i] * N_white[i, j]) / (alpha * gamma[i] + gamma[j])
            alpha = max(1e-9, total_white_wins / max(1e-9, alpha_denom))

            geo_mean = np.exp(np.mean(np.log(np.maximum(gamma, 1e-9))))
            gamma /= max(1e-9, geo_mean)

            if np.max(np.abs(gamma - old_gamma)) < tol and abs(alpha - old_alpha) < tol:
                break

        bt_ratings = {}
        for ag, i in idx.items():
            safe_gamma = max(1e-9, gamma[i])
            bt_ratings[ag] = round(1500.0 + (400.0 / math.log(10.0)) * math.log(safe_gamma), 2)

        p_white = np.zeros((n, n), dtype=np.float64)
        p_black = np.zeros((n, n), dtype=np.float64)
        empirical = np.zeros((n, n), dtype=np.float64)
        residual = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            for j in range(n):
                if i != j:
                    p_white[i, j] = round((alpha * gamma[i]) / (alpha * gamma[i] + gamma[j]), 4)
                    p_black[i, j] = round(gamma[i] / (gamma[i] + alpha * gamma[j]), 4)
                    tot = N_white[i, j] + N_white[j, i]
                    if tot > 0:
                        emp_score = (W_white[i, j] + (N_white[j, i] - W_white[j, i])) / tot
                        empirical[i, j] = round(emp_score, 4)
                        p_neutral = (p_white[i, j] + p_black[i, j]) / 2.0
                        residual[i, j] = round(emp_score - p_neutral, 4)

        matrices = {
            "agents": agents,
            "p_white": p_white.tolist(),
            "p_black": p_black.tolist(),
            "empirical": empirical.tolist(),
            "residual": residual.tolist()
        }

        return bt_ratings, round(alpha, 4), matrices

    def _export_data(self):
        bt_ratings, white_adv, matrices = self._fit_bradley_terry_with_white_advantage()
        white_adv_elo = round((400.0 / math.log(10.0)) * math.log(white_adv), 2) if white_adv > 0 else 0.0

        export_payload = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "total_agents": len(self.agent_stats),
                "bradley_terry": {
                    "white_advantage_factor": white_adv,
                    "white_advantage_elo": white_adv_elo
                }
            },
            "matrices": matrices,
            "glicko_rankings": {},
            "head_to_head": self.h2h_matrix,
            "agents": {}
        }

        # Glicko-2 Leaderboard & Uncertainty Envelopes
        for agent, g_obj in sorted(self.glicko_agents.items(), key=lambda x: x[1].r, reverse=True):
            st = self.agent_stats[agent]
            g_all = max(1, st["games_played"]["all"])
            g_w = max(1, st["games_played"]["white"])
            g_b = max(1, st["games_played"]["black"])

            export_payload["glicko_rankings"][agent] = {
                "glicko_rating": g_obj.r,
                "rating_deviation": g_obj.rd,
                "volatility": g_obj.vol,
                "ci_lower": round(g_obj.r - 2.0 * g_obj.rd, 2),
                "ci_upper": round(g_obj.r + 2.0 * g_obj.rd, 2),
                "bt_mle_elo": bt_ratings.get(agent, 1500.0),
                "white_glicko": self.glicko_white[agent].r,
                "black_glicko": self.glicko_black[agent].r,
                "games": g_all,
                "win_rate": round(st["wins"]["all"] / g_all, 4),
                "white_win_rate": round(st["wins"]["white"] / g_w, 4),
                "black_win_rate": round(st["wins"]["black"] / g_b, 4),
                "draw_rate": round(st["draws"]["all"] / g_all, 4),
                "history": self.glicko_history[agent]
            }

        # Format Agent Deep Profiles
        for agent, data in self.agent_stats.items():
            g_all = max(1, data["games_played"]["all"])
            g_w = max(1, data["games_played"]["white"])
            g_b = max(1, data["games_played"]["black"])

            formatted_paths = {}
            for c in ["all", "white", "black", "normalized"]:
                sorted_p = sorted(data["paths"][c].items(), key=lambda x: x[1]["count"], reverse=True)[:80]
                formatted_paths[c] = [
                    {"from": int(k.split("->")[0]), "to": int(k.split("->")[1]), "count": v["count"], "avg_reward": round(v["reward"]/max(1, v["count"]), 4)}
                    for k, v in sorted_p
                ]

            formatted_phases = {}
            for c in ["all", "white", "black"]:
                formatted_phases[c] = {}
                for ph in ["early", "mid", "late"]:
                    s_phase = sorted(data["phase_paths"][c][ph].items(), key=lambda x: x[1], reverse=True)[:25]
                    formatted_phases[c][ph] = [
                        {"from": int(k.split("->")[0]), "to": int(k.split("->")[1]), "count": v}
                        for k, v in s_phase
                    ]

            # Invariant Divergence Metric (Total Variation Distance)
            w_raw = {k: v["count"] for k, v in data["paths"]["white"].items()}
            b_norm = {k: v["count"] for k, v in data["paths"]["normalized"].items()}
            all_keys = set(w_raw.keys()) | set(b_norm.keys())
            sum_w = max(1, sum(w_raw.values()))
            sum_b = max(1, sum(b_norm.values()))
            tvd = 0.5 * sum(abs(w_raw.get(k, 0)/sum_w - b_norm.get(k, 0)/sum_b) for k in all_keys) if all_keys else 0.0

            formatted_timeline = {}
            for step_num in sorted(data["step_data"].keys()):
                s_info = data["step_data"][step_num]
                st_cnt = max(1, s_info["count"]["all"])

                step_paths = {}
                for c in ["all", "white", "black", "normalized"]:
                    top_paths = sorted(s_info["paths"][c].items(), key=lambda x: x[1], reverse=True)[:8]
                    step_paths[c] = [{"from": int(k.split("->")[0]), "to": int(k.split("->")[1]), "count": v} for k, v in top_paths]

                formatted_timeline[int(step_num)] = {
                    "count": s_info["count"],
                    "scout_rate": round(s_info["scouts"]["all"] / st_cnt, 4),
                    "move_rate": round(s_info["moves"]["all"] / st_cnt, 4),
                    "illegal_rate": round(s_info["illegals"]["all"] / st_cnt, 4),
                    "avg_reward": round(float(np.mean(s_info["rewards"]["all"])) if s_info["rewards"]["all"] else 0.0, 4),
                    "avg_fog_cleared": round(s_info["fog_cleared"]["all"] / st_cnt, 4),
                    "avg_captures": round(s_info["captures"]["all"] / st_cnt, 4),
                    "avg_material": round(float(np.mean(s_info["material"]["all"])) if s_info["material"]["all"] else 0.0, 2),
                    "paths": step_paths
                }

            export_payload["agents"][agent] = {
                "summary": {
                    "games": data["games_played"],
                    "wins": data["wins"],
                    "draws": data["draws"],
                    "losses": data["losses"],
                    "scout_rate": {
                        "all": round(data["scouts"]["all"] / max(1, data["total_turns"]["all"]), 4),
                        "white": round(data["scouts"]["white"] / max(1, data["total_turns"]["white"]), 4),
                        "black": round(data["scouts"]["black"] / max(1, data["total_turns"]["black"]), 4)
                    },
                    "illegal_rate": round(data["illegals"]["all"] / max(1, data["total_turns"]["all"]), 4),
                    "avg_fog_cleared": {
                        "all": round(data["fog_cleared"]["all"] / g_all, 2),
                        "white": round(data["fog_cleared"]["white"] / g_w, 2),
                        "black": round(data["fog_cleared"]["black"] / g_b, 2)
                    },
                    "avg_captures": round(data["captures"]["all"] / g_all, 2),
                    "center_control_frequency": {
                        "white": round(data["center_control_events"]["white"] / max(1, data["total_turns"]["white"]), 4),
                        "black": round(data["center_control_events"]["black"] / max(1, data["total_turns"]["black"]), 4)
                    },
                    "symmetry_divergence_score": round(float(tvd), 4)
                },
                "scout_heatmap": data["scout_heatmap"],
                "terminations": data["terminations"],
                "paths": formatted_paths,
                "phase_paths": formatted_phases,
                "timeline": formatted_timeline
            }

        with open(self.output_file, "w") as f:
            json.dump(export_payload, f, indent=2)
        print(f"[SUCCESS] Bradley-Terry matrices and Glicko-2 dynamics written to {self.output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, help="Path to experiment workspace")
    args = parser.parse_args()

    exp_path = args.exp if args.exp else input("Enter experiment workspace [experiments/exp027]: ").strip() or "experiments/exp027"
    extractor = EvolutionExtractor(exp_path)
    extractor.process_replays()