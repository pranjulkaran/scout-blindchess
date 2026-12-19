"""
@file backend/meta_manager.py
@brief 15-Slot dynamic meta-heuristic evolutionary pool with damped Gaussian mutation.
"""

import math
import json
import random
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, Tuple

try:
    from database.db import engine, BotMetaProfile, MetaMatchLog
except (ImportError, ModuleNotFoundError):
    try:
        from gameplay.database.db import engine, BotMetaProfile, MetaMatchLog
    except (ImportError, ModuleNotFoundError):
        engine, BotMetaProfile, MetaMatchLog = None, None, None

from sqlmodel import Session, select  # type: ignore

POOL_SIZE = 15
TOP_TIER_COUNT = 5     # Ranks 1..5  -> advanced (Grandmaster)
MID_TIER_COUNT = 5     # Ranks 6..10 -> intermediate
LOW_TIER_COUNT = 5     # Ranks 11..15 -> basic (Novice / incubation)

# SPRT-Certified 58-D Joint Optimum (Maximin LHS + Antithetic CRN-SPSA + Polyak-Ruppert Averaging)
# Certified superior over prior anchor: 47-0-13 (78.3% score, Wald LLR = +3.369)
ANCHOR_CHAMPION: Dict[str, Any] = {
    # --- MATERIAL & PAWN GEOMETRY ---
    "mat_vals": [134, 297, 297, 555, 857],
    "pawn_rank_bonus": [0, 3, 5, 5, 38, 38, 73, 0],

    # --- KING SAFETY & BACK-RANK STRUCTURE ---
    "castling_incentive": 364,
    "center_king_penalty": 302,
    "missing_shield_penalty": 134,
    "open_file_king_penalty": 246,

    # --- OUTCOME-COUPLED ACTIVE SENSING & VOI ---
    "voi_new_tile": 52,
    "voi_enemy_half": 258,
    "voi_king_ray": 1091,
    "voi_king_defense": 1996,
    "voi_king_perimeter": 1894,
    "scout_entropy_weight": 8,
    "voi_capture_origin_inspection": 2638,
    "voi_advanced_target_inspection": 1605,
    "scout_sample_cap": 53,
    "scout_divergence_cap": 1653.56775,
    "scout_temperature": 191.63186,
    "scout_mobility_weight": 48.88784,
    "scout_king_ray_scale": 0.73059,
    "scout_heatmap_scale": 0.24663,

    # --- BSMCME / GRAVE / ROOT DCFR SEARCH ---
    "bsmcme_c": 0.62851,
    "bsmcme_variance_pen": 0.40464,
    "dcfr_alpha": 0.95698,
    "dcfr_gamma": 1.48909,
    "dcfr_optimism": 0.11962,
    "purification_threshold": 0.46569,
    "grave_ref_threshold": 50,
    "rave_equiv_k": 100.56324,

    # --- TACTICAL HORIZON & ROLLOUT POLICY ---
    "quiescence_depth": 5,
    "quiescence_delta_margin": 1691,
    "eval_tanh_scale": 2329.15522,
    "rollout_history_prob": 69,
    "king_threat_extension": 1,

    # --- AUXILIARY SIR PARTICLE FILTER & DIFFUSION ---
    "belief_max_attempt_factor": 59,
    "belief_ledger_limit": 71,
    "sir_bank_min": 71,
    "sir_bank_mid": 170,
    "sir_bank_max": 402,
    "sir_resample_threshold": 0.64169,
    "sir_rejuv_divisor": 29,
    "apf_mismatch_decay": 0.58791,
    "obs_match_boost": 11.92945,
    "diffusion_base_steps": 5,
    "diffusion_ply_divisor": 7,
    "diffusion_knight_mult": 1.60656,
    "diffusion_pawn_mult": 0.35178,
    "castle_sample_min_ply": 6,

    # --- RISK HEATMAP & VISIBILITY ASYMMETRY ---
    "belief_heatmap_weight": 2258.31355,
    "belief_heatmap_major_multiplier": 2.73667,
    "belief_heatmap_king_multiplier": 4.53289,
    "belief_heatmap_risk_floor": 0.24778,
    "belief_high_value_likelihood": 0.50566,
    "exposure_penalty": 219,
    "hidden_attack_bonus": 56,
}

# Mutate active performance drivers in a tight trust region around the SPRT-certified 58-D optimum
PARAM_SPECS: Dict[str, Tuple[Any, Any, Any, float]] = {
    # Search, DCFR & Root Purification
    "bsmcme_c":                       (0.45, 0.85, 0.02, 0.04),
    "bsmcme_variance_pen":            (0.25, 0.50, 0.02, 0.03),
    "dcfr_alpha":                     (0.75, 1.25, 0.02, 0.05),
    "purification_threshold":         (0.35, 0.55, 0.02, 0.03),
    "grave_ref_threshold":            (32,   72,   4,    6.0),

    # Active VOI & Risk Heatmap Drivers
    "voi_capture_origin_inspection":  (2000, 3200, 100,  150.0),
    "voi_king_perimeter":             (1400, 2400, 100,  120.0),
    "voi_king_defense":               (1500, 2500, 100,  120.0),
    "voi_advanced_target_inspection": (1200, 2000, 100,  100.0),
    "belief_heatmap_weight":          (1800.0, 2800.0, 50.0, 120.0),
    "belief_heatmap_risk_floor":      (0.18, 0.32, 0.01, 0.02),

    # Auxiliary SIR Calibration
    "sir_resample_threshold":         (0.50, 0.75, 0.02, 0.03),
    "obs_match_boost":                (8.0,  15.0, 0.5,  1.0),

    # King Safety & Fog Exposure
    "castling_incentive":             (275,  450,  25,   30.0),
    "center_king_penalty":            (225,  375,  25,   25.0),
    "exposure_penalty":               (160,  280,  15,   20.0),
}


def generate_damped_seed(base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(base_cfg)
    for p, (low, high, step, sigma) in PARAM_SPECS.items():
        val = base_cfg.get(p, ANCHOR_CHAMPION.get(p, low))
        nudge = random.gauss(0, sigma * 0.75)
        new_val = val + nudge
        if isinstance(step, float):
            quantized = round(round(new_val / step) * step, 4)
            cfg[p] = max(low, min(high, quantized))
        else:
            quantized = int(round(new_val / step) * step)
            cfg[p] = max(low, min(high, quantized))
    return cfg


def mutate_meta(parent_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mutated = dict(ANCHOR_CHAMPION)
    mutated.update(parent_cfg)
    traits = random.sample(list(PARAM_SPECS.keys()), k=random.randint(2, 3))
    for p in traits:
        low, high, step, sigma = PARAM_SPECS[p]
        curr = mutated.get(p, ANCHOR_CHAMPION.get(p, low))
        nudge = random.gauss(0, sigma)
        new_val = curr + nudge
        if isinstance(step, float):
            quantized = round(round(new_val / step) * step, 4)
            mutated[p] = max(low, min(high, quantized))
        else:
            quantized = int(round(new_val / step) * step)
            mutated[p] = max(low, min(high, quantized))
    return mutated


def wilson_lower_bound(wins: float, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.50
    p = wins / total
    denom = 1.0 + (z**2) / total
    centre = p + (z**2) / (2.0 * total)
    spread = z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)
    return max(0.0, (centre - spread) / denom)


class DynamicMetaManager:
    def __init__(self):
        self.lock = asyncio.Lock()
        self._initialized = False

    def _ensure_pool_initialized(self):
        if engine is None:
            self._initialized = True
            return

        try:
            from database.db import SQLModel
        except (ImportError, ModuleNotFoundError):
            try:
                from gameplay.database.db import SQLModel
            except (ImportError, ModuleNotFoundError):
                self._initialized = True
                return

        SQLModel.metadata.create_all(engine)

        with Session(engine) as session:
            count = session.exec(select(BotMetaProfile)).all()
            if len(count) < POOL_SIZE:
                for i in range(len(count), POOL_SIZE):
                    initial_tier = "advanced" if i < TOP_TIER_COUNT else ("intermediate" if i < TOP_TIER_COUNT + MID_TIER_COUNT else "basic")
                    initial_cfg = generate_damped_seed(ANCHOR_CHAMPION) if i > 0 else dict(ANCHOR_CHAMPION)
                    meta = BotMetaProfile(
                        meta_id=f"meta_{i+1:02d}",
                        tier_assignment=initial_tier,
                        config_json=json.dumps(initial_cfg),
                        games_played=0,
                        wins_vs_human=0,
                        losses_vs_human=0,
                        draws_vs_human=0,
                        win_rate=0.50,
                        generation=1,
                        last_updated=datetime.now(timezone.utc)
                    )
                    session.add(meta)
                session.commit()
        self._initialized = True

    async def get_meta_for_tier(self, tier: str) -> Dict[str, Any]:
        async with self.lock:
            if not self._initialized:
                self._ensure_pool_initialized()

            if engine is None:
                return {"meta_id": "meta_anchor", "params": dict(ANCHOR_CHAMPION)}

            with Session(engine) as session:
                metas = session.exec(
                    select(BotMetaProfile)
                    .where(BotMetaProfile.is_active == True)
                    .where(BotMetaProfile.tier_assignment == tier)
                ).all()

                if not metas or random.random() < 0.15:
                    all_metas = session.exec(select(BotMetaProfile)).all()
                    chosen = random.choice(all_metas) if all_metas else None
                else:
                    chosen = random.choice(metas)

                if chosen is None:
                    return {"meta_id": "meta_fallback", "params": dict(ANCHOR_CHAMPION)}

                return {
                    "meta_id": chosen.meta_id,
                    "params": json.loads(chosen.config_json)
                }

    async def register_game_result(self, meta_id: str, bot_won: bool, is_draw: bool, ply_count: int, human_user: str, tier: str):
        if engine is None:
            return

        async with self.lock:
            if not self._initialized:
                self._ensure_pool_initialized()

            with Session(engine) as session:
                meta = session.exec(select(BotMetaProfile).where(BotMetaProfile.meta_id == meta_id)).first()
                if not meta:
                    return

                meta.games_played += 1
                if is_draw:
                    meta.draws_vs_human += 1
                elif bot_won:
                    meta.wins_vs_human += 1
                else:
                    meta.losses_vs_human += 1

                pts = meta.wins_vs_human + 0.5 * meta.draws_vs_human
                meta.win_rate = pts / max(1, meta.games_played)
                meta.last_updated = datetime.now(timezone.utc)
                session.add(meta)

                log = MetaMatchLog(
                    match_id=f"log_{int(datetime.now(timezone.utc).timestamp())}_{random.randint(100, 999)}",
                    meta_id=meta_id,
                    bot_tier=tier,
                    bot_color=1,
                    human_username=human_user,
                    bot_won=bot_won,
                    is_draw=is_draw,
                    ply_count=ply_count
                )
                session.add(log)
                session.commit()


class BackgroundEvolutionDaemon:
    def __init__(self, cycle_interval_seconds: int = 180):
        self.interval = cycle_interval_seconds
        self.running = False

    async def start(self):
        if engine is None:
            return
        self.running = True
        while self.running:
            try:
                await asyncio.to_thread(self._evolution_cycle)
            except Exception as e:
                print(f"[EVOLUTION DAEMON ERROR] {e}")
            await asyncio.sleep(self.interval)

    def _evolution_cycle(self):
        if engine is None:
            return

        with Session(engine) as session:
            metas = session.exec(select(BotMetaProfile)).all()
            if len(metas) < POOL_SIZE:
                return

            scored = []
            for m in metas:
                eff_wins = m.wins_vs_human + 0.5 * m.draws_vs_human
                score = wilson_lower_bound(eff_wins, m.games_played)
                scored.append((score, m))

            scored.sort(key=lambda x: x[0], reverse=True)

            for _, m in scored[:TOP_TIER_COUNT]:
                m.tier_assignment = "advanced"
                session.add(m)

            for _, m in scored[TOP_TIER_COUNT:TOP_TIER_COUNT + MID_TIER_COUNT]:
                m.tier_assignment = "intermediate"
                session.add(m)

            champion_cfg = json.loads(scored[0][1].config_json)
            for _, m in scored[TOP_TIER_COUNT + MID_TIER_COUNT:]:
                m.tier_assignment = "basic"
                if m.games_played >= 6 and (m.win_rate < 0.20):
                    m.config_json = json.dumps(mutate_meta(champion_cfg))
                    m.games_played = 0
                    m.wins_vs_human = 0
                    m.losses_vs_human = 0
                    m.draws_vs_human = 0
                    m.win_rate = 0.50
                    m.generation += 1
                    m.last_updated = datetime.now(timezone.utc)
                session.add(m)

            session.commit()


meta_manager = DynamicMetaManager()
evolution_daemon = BackgroundEvolutionDaemon()