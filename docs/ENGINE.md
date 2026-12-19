# C++20 Engine Reference (`pomdp64_engine`)

## 1. Core Data Structures

### `GameState`
- `uint64_t pieces[2][6]` — bitboards indexed by color (`0=WHITE`, `1=BLACK`) and piece (`0=PAWN`, `1=KNIGHT`, `2=BISHOP`, `3=ROOK`, `4=QUEEN`, `5=KING`).
- `uint64_t white_occ, black_occ` — cached occupancy bitboards.
- `uint64_t metadata`:
  - Bit `0`: side to move (`0=WHITE`, `1=BLACK`)
  - Bits `1–4`: castling rights (`WK=1`, `WQ=2`, `BK=4`, `BQ=8`)
  - Bits `5–10`: en passant target square (`0–63`)
  - Bit `11`: en passant valid flag
- `uint64_t hash` — incremental Zobrist hash (seeded with `0x88884444ULL`).

### `Move` Flags
| Value | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `MOVE_QUIET` | Quiet move |
| `1` | `MOVE_CAPTURE` | Standard capture |
| `2` | `MOVE_DOUBLE_PAWN_PUSH` | Two-square pawn advance (sets EP) |
| `3` | `MOVE_EN_PASSANT` | En passant capture |
| `4` | `MOVE_KING_CASTLE` | Kingside castling |
| `5` | `MOVE_QUEEN_CASTLE` | Queenside castling |
| `6–9` | `MOVE_PROMOTE_{N,B,R,Q}` | Promotion |

### Memory & Sliding Attacks
- **Magic Bitboards:** Precomputed at `Simulator()` construction (`rook_attack_table` ~102K entries, `bishop_attack_table` ~5.2K entries) for branchless $O(1)$ bishop/rook/queen attack and sightline masks.
- **Node Arena:** Preallocated vector of `MAX_BSMCME_NODES = 1,048,576` `BSMCMENode` structs; reset in $O(1)$ per search via `arena_head = 0`.
- **In-Place Make/Unmake:** `UndoState` stores metadata, Zobrist hash, captured piece, and captured square for zero-allocation quiescence and rollout checks.

---

## 2. `EngineConfig` Reference (Default vs SPRT-Certified `ANCHOR_CHAMPION`)

`ANCHOR_CHAMPION` (in `gameplay/backend/meta_manager.py`) was produced by Maximin LHS + antithetic CRN-SPSA + Polyak-Ruppert averaging and SPRT-certified superior to the prior anchor (`47-0-13`, `78.3%` score, `LLR = +3.369`).

| Group | Parameter | C++ Default | `ANCHOR_CHAMPION` | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| Material | `mat_vals` | `[100,320,335,500,950]` | `[134,297,297,555,857]` | Material weights `[P,N,B,R,Q]` |
| Pawns | `pawn_rank_bonus` | `[0,0,3,7,12,20,33,0]` | `[0,3,5,5,38,38,73,0]` | Advancement bonus (ranks 0..7) |
| King Safety | `castling_incentive` | `450` | `364` | Castled-position bonus |
| | `center_king_penalty` | `350` | `302` | Central king penalty (ply > 4) |
| | `missing_shield_penalty` | `85` | `134` | Per missing pawn shield slot |
| | `open_file_king_penalty` | `175` | `246` | King on fully open file |
| VOI / Scout | `voi_new_tile` | `40` | `52` | Per newly cleared fog square |
| | `voi_enemy_half` | `337` | `258` | Per visible enemy-half square |
| | `voi_king_ray` | `1418` | `1091` | Vision overlapping king corridors |
| | `voi_king_defense` | `1239` | `1996` | Defensive king-corridor bonus |
| | `voi_king_perimeter` | `1255` | `1894` | Unobserved king-shield perimeter |
| | `scout_entropy_weight` | `1560` | `8` | Normalized entropy-reduction weight |
| | `voi_capture_origin_inspection` | `1787` | `2638` | Inspect suspected capture origins |
| | `voi_advanced_target_inspection` | `837` | `1605` | Inspect infiltrating enemies |
| | `scout_sample_cap` | `64` | `53` | Max particles for VOI estimation |
| | `scout_divergence_cap` | `2500.0` | `1653.56775` | Cap on outcome divergence utility |
| | `scout_temperature` | `160.0` | `191.63186` | Softmax scout temperature |
| | `scout_mobility_weight` | `25.0` | `48.88784` | Per legal move from scout origin |
| | `scout_king_ray_scale` | `0.25` | `0.73059` | Scale on `voi_king_ray` |
| | `scout_heatmap_scale` | `0.25` | `0.24663` | Scale on heatmap VOI term |
| Search / DCFR | `bsmcme_c` | `0.82` | `0.62851` | UCB1-Tuned exploration constant |
| | `bsmcme_variance_pen` | `0.22` | `0.40464` | Variance risk aversion penalty |
| | `dcfr_alpha` | `1.5` | `0.95698` | Positive regret discount exponent |
| | `dcfr_gamma` | `2.0` | `1.48909` | Strategy-sum discount exponent |
| | `dcfr_optimism` | `0.5` | `0.11962` | Optimistic regret prediction factor |
| | `purification_threshold` | `0.30` | `0.46569` | Root strategy pruning threshold |
| | `grave_ref_threshold` | `32` | `50` | Ancestor visits for GRAVE fallback |
| | `rave_equiv_k` | `100.0` | `100.56324` | RAVE equivalence schedule $k$ |
| Tactical | `quiescence_depth` | `4` | `5` | Capture/promo quiescence depth |
| | `quiescence_delta_margin` | `1100` | `1691` | Stand-pat delta pruning margin |
| | `eval_tanh_scale` | `1200.0` | `2329.15522` | Reward tanh scaling factor |
| | `rollout_history_prob` | `80` | `69` | % chance to follow history in rollout |
| | `king_threat_extension` | `1` | `1` | Extra rollout ply if in check |
| APF / SIR | `belief_max_attempt_factor` | `32` | `59` | Attempt multiplier for direct sampling |
| | `belief_ledger_limit` | `64` | `71` | Observation ledger deque capacity |
| | `sir_bank_min / mid / max` | `128 / 256 / 512` | `71 / 170 / 402` | Dynamic SIR particle bank tiers |
| | `sir_resample_threshold` | `0.55` | `0.64169` | $N_{\mathrm{eff}} / N$ resampling trigger |
| | `sir_rejuv_divisor` | `16` | `29` | Fraction $N / d$ rejuvenated |
| | `apf_mismatch_decay` | `0.25` | `0.58791` | Stage-1 APF mismatch decay $\delta$ |
| | `obs_match_boost` | `8.0` | `11.92945` | Prior boost on observed match |
| | `diffusion_base_steps` | `3` | `5` | Base fog random-walk steps |
| | `diffusion_ply_divisor` | `6` | `7` | Ply divisor for diffusion depth |
| | `diffusion_knight_mult` | `1.45` | `1.60656` | Knight diffusion step weight |
| | `diffusion_pawn_mult` | `0.40` | `0.35178` | Pawn diffusion step weight |
| | `castle_sample_min_ply` | `10` | `6` | Earliest ply to sample castled king |
| Heatmap / Fog | `belief_heatmap_weight` | `1250.0` | `2258.31355` | Risk heatmap VOI weight |
| | `belief_heatmap_major_multiplier` | `1.8` | `2.73667` | Major-piece risk multiplier |
| | `belief_heatmap_king_multiplier` | `5.5` | `4.53289` | King risk multiplier |
| | `belief_heatmap_risk_floor` | `0.22` | `0.24778` | Min attack probability threshold |
| | `belief_high_value_likelihood` | `0.70` | `0.50566` | Stage-2 heavy-piece likelihood $\lambda$ |
| | `exposure_penalty` | `260` | `219` | Visibly hanging heavy piece penalty |
| | `hidden_attack_bonus` | `90` | `56` | Undetected attack on undefended piece |

### Production Compute Tiers (`gameplay/backend/config.py`)
| Tier | Label | `depth` | `samples` | `iters` |
| :--- | :--- | :---: | :---: | :---: |
| `basic` | Novice Bot | `2` | `16` | `150` |
| `intermediate` | Intermediate Bot | `3` | `64` | `350` |
| `advanced` | Grandmaster Bot | `6` | `512` | `3500` |

*(For `samples > 128`, the backend dynamically scales `sir_bank_max >= 2 * samples`, `sir_bank_mid >= samples`, and `scout_sample_cap = min(128, max(cap, samples // 4))`.)*

---

## 3. pybind11 Python API (`pomdp64_engine`)

- `Simulator.reset_board(state)` / `reset_deductions()` (alias `reset_deduction()`)
- `Simulator.get_scouted_moves(state, from_sq) -> list[Move]` — returns legal moves clipped by sliding vision mask.
- `Simulator.execute_authoritative_move(state, move, ply_count) -> bool` — applies move, updates hash history & capture deductions; returns `True` on king capture.
- `Simulator.pass_turn(state)` / `is_king_captured(state, color)` / `is_threefold_repetition()`
- `Simulator.get_visibility_mask(state, color) -> uint64`
- `Simulator.make_observation_state(true_state, observer_color, visible_mask) -> GameState`
- `Simulator.validate_observation_state(obs_state, observer_color, visible_mask) -> bool`
- `Simulator.select_ai_scout(s, color, visible_mask, scouted_origins, legal_scout_sqs, ply_count=0) -> int`
- `Simulator.analyze_scouts(s, color, visible_mask, legal_scout_sqs, ply_count=0) -> list[ScoutAnalysis]`
- `Simulator.select_ai_move(s, color, visible_mask, legal_moves, depth, num_samples, ply_count=0, seed=0) -> Move`
- `Simulator.analyze_ai_move(...) -> DecisionDiagnostics`
- `Simulator.evaluate_state(s, color, ply_count=0) -> int`
- `Simulator.register_observation_history(s, visible_mask, ply_count)`
- `Simulator.get_piece_counts(state, color) -> list[int]` (`[P,N,B,R,Q]`)
- `Simulator.get_piece_type_at(state, sq) -> int` (`0..5` or `-1`)
- `generate_observation_tensor(state, visible_mask) -> np.ndarray[int8, (8,8)]`
- `get_aggregated_risk_heatmap(diag) -> list[float]` (length 64)

Heavy methods release the Python GIL (`py::call_guard<py::gil_scoped_release>`) so FastAPI's event loop stays responsive during worker-thread searches.

### Build Command
```bash
python -m engine.build_engine
```

---

## 4. Known Edge Cases & Design Notes

1. **Queenside castling blind square (`b1`/`b8`):** Legality is checked against the authoritative `total_occ` (so players can never castle through a hidden enemy piece), but scouting the King only adds `move.to_sq` (`d1`, `c1`), leaving `b1`/`b8` visually in fog when `e1→c1` is legal. Likewise, missing a castle dot leaks that something occupies a back-rank corridor square.
2. **Deeper-ply ISMCTS castling reuse:** Reusing a castling child node at deeper tree plies checks `!(friendly >> cand_m.to)` without re-verifying rook presence or intermediate blockers. Never affects root move legality.
3. **Promoted extra Queens in belief sampling:** `PIECE_MAX = {8,2,2,2,1,1}` caps tracked hidden Queens at 1 even after a pawn promotes to a second Queen.
4. **En passant capture tracking:** `execute_authoritative_move` passes `move.to` rather than the captured pawn's square to `record_piece_captured`; the fallback still decrements alive pawn count correctly.
5. **Diffusion walk clamping:** In `sample_direct_unlocked`, `target_walk` scales linearly with `ply_count / diffusion_ply_divisor`. Without the `std::min(16, ...)` clamp, rare 120+ ply games show move-latency spikes (`29–57 ms` vs `4 ms` in opening).
6. **Thread ownership:** One `Simulator` instance should not be mutated from multiple threads simultaneously; `select_ai_scout`, `analyze_scouts`, and `analyze_ai_move` read `deductions.*` outside `deduction_mutex`.