"""
@file pomdp_env.py
@brief POMDP Chess Environment with Core Authoritative Execution and Bitboard Exporter.
"""

import numpy as np  # type: ignore
import pomdp64_engine as backend


class POMDPChessEnv:
    def __init__(self, scout_budget: int = 3):
        self.sim = backend.Simulator()
        self.state = backend.GameState()
        self.scout_budget = scout_budget
        self.ply_count = 0
        self.reset()

    def reset(self) -> np.ndarray:
        self.sim.reset_board(self.state)
        self.current_turn = self.state.turn
        self.phase = "SCOUT"
        self.scouted_origins = set()
        self.scouted_paths = {}
        self.ply_count = 0

        self.active_visibility = self.sim.get_visibility_mask(self.state, self.current_turn)
        self.historical_visibility = {
            0: int(self.sim.get_visibility_mask(self.state, 0)),
            1: int(self.sim.get_visibility_mask(self.state, 1))
        }

        return self._get_raw_perspective()

    def get_raw_state_bits(self) -> list:
        return self.state.get_raw_bits()

    def _get_raw_perspective(self) -> np.ndarray:
        raw_obs = backend.generate_observation_tensor(self.state, self.active_visibility)
        return np.flipud(raw_obs)

    def get_full_state_matrix(self) -> np.ndarray:
        full_visibility = (1 << 64) - 1
        raw_obs = backend.generate_observation_tensor(self.state, full_visibility)
        return np.flipud(raw_obs)

    def get_friendly_squares(self) -> list:
        occ = self.state.white_occ if self.current_turn == 0 else self.state.black_occ
        return [sq for sq in range(64) if (occ >> sq) & 1]

    def has_valid_scouted_moves(self) -> bool:
        return any(len(moves) > 0 for moves in self.scouted_paths.values())

    def pass_turn_on_no_moves(self):
        self.sim.pass_turn(self.state)
        self.current_turn = self.state.turn
        self.phase = "SCOUT"
        self.scouted_origins = set()
        self.scouted_paths = {}
        self.active_visibility = self.sim.get_visibility_mask(self.state, self.current_turn)
        self.historical_visibility[self.current_turn] |= int(self.active_visibility)

    def execute_scout(self, from_sq: int) -> tuple:
        if self.phase != "SCOUT" or from_sq in self.scouted_origins:
            return self._get_raw_perspective(), 0

        if from_sq not in self.get_friendly_squares():
            return self._get_raw_perspective(), 0

        valid_moves = self.sim.get_scouted_moves(self.state, from_sq)
        self.scouted_origins.add(from_sq)
        self.scouted_paths[from_sq] = valid_moves

        los_mask = self.active_visibility | (1 << from_sq)
        for move in valid_moves:
            los_mask |= (1 << move.to_sq)

        raw_historical = self.historical_visibility[self.current_turn]
        raw_los = int(los_mask.item() if hasattr(los_mask, 'item') else los_mask)

        enemy_occ = self.state.black_occ if self.current_turn == 0 else self.state.white_occ
        raw_enemy = int(enemy_occ.item() if hasattr(enemy_occ, 'item') else enemy_occ)

        newly_revealed = (raw_los ^ raw_historical) & raw_los
        info_gain = (newly_revealed & raw_enemy).bit_count()

        self.active_visibility = los_mask
        self.historical_visibility[self.current_turn] |= raw_los

        if len(self.scouted_origins) >= self.scout_budget:
            self.phase = "MOVE"

        return self._get_raw_perspective(), info_gain

    def execute_move(self, from_sq: int, to_sq: int, promote_to: str = "Q") -> tuple:
        if from_sq not in self.scouted_paths:
            return self._get_raw_perspective(), False, {"error": "PHYSICS_VIOLATION"}

        matching_moves = [m for m in self.scouted_paths[from_sq] if m.to_sq == to_sq]
        if not matching_moves:
            return self._get_raw_perspective(), False, {"error": "PHYSICS_VIOLATION"}

        clean_promo = promote_to.strip().upper() if isinstance(promote_to, str) else "Q"
        if clean_promo not in ("Q", "R", "B", "N"):
            clean_promo = "Q"

        promotion_moves = [m for m in matching_moves if hasattr(m, 'flag') and m.flag >= 6]
        if promotion_moves:
            flag_map = {"Q": 9, "R": 8, "B": 7, "N": 6}
            target_flag = flag_map.get(clean_promo, 9)
            chosen_promo = [m for m in promotion_moves if m.flag == target_flag]
            move_cmd = chosen_promo[0] if chosen_promo else promotion_moves[0]
        else:
            move_cmd = matching_moves[0]

        terminated = self.sim.execute_authoritative_move(self.state, move_cmd, int(self.ply_count))
        threefold = self.sim.is_threefold_repetition()
        self.ply_count += 1

        self.current_turn = self.state.turn
        self.phase = "SCOUT"
        self.scouted_origins = set()
        self.scouted_paths = {}

        self.active_visibility = self.sim.get_visibility_mask(self.state, self.current_turn)
        self.historical_visibility[self.current_turn] |= int(self.active_visibility)

        return self._get_raw_perspective(), terminated, {
            "error": None,
            "raw_state": self.get_raw_state_bits(),
            "threefold_repetition": bool(threefold),
        }