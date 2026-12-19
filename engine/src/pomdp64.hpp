/**
 * @file engine/src/pomdp64.hpp
 * @brief Belief-State Monte Carlo Move Evaluation with Auxiliary SIR Particle Filtering,
 *        Magic Bitboards, In-Place Unmake, 4-Ply Quiescence, GRAVE, and Root DCFR.
 */

#ifndef POMDP64_HPP
#define POMDP64_HPP

#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <array>
#include <deque>
#include <limits>

namespace pomdp64 {

enum Colors { WHITE = 0, BLACK = 1 };
enum Pieces { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5 };

constexpr int MAX_MOVES = 256;
constexpr int SIR_BANK_SIZE = 512;
constexpr int SIR_BANK_MIN = 256;
constexpr int SIR_BANK_MAX = 1536;

struct alignas(64) EngineConfig {
    int mat_vals[5] = {100, 320, 335, 500, 950};

    // Minimalist pawn rank progression
    int pawn_rank_bonus[8] = {0, 0, 3, 7, 12, 20, 33, 0};

    // Castling & King Safety Tuning Parameters
    int castling_incentive      = 450;
    int center_king_penalty     = 350;
    int missing_shield_penalty  = 85;
    int open_file_king_penalty  = 175;

    // VOI & Active Sensing Parameters
    int voi_new_tile                   = 40;
    int voi_enemy_half                 = 337;
    int voi_king_ray                   = 1418;
    int voi_king_defense               = 1239;
    int voi_king_perimeter             = 1255;
    int scout_entropy_weight           = 1560;
    int voi_capture_origin_inspection  = 1787;
    int voi_advanced_target_inspection = 837;

    // Outcome-Coupled Scouting Hyperparameters (previously hardcoded)
    int scout_sample_cap        = 64;
    double scout_divergence_cap = 2500.0;
    double scout_temperature    = 160.0;
    double scout_mobility_weight= 25.0;
    double scout_king_ray_scale = 0.25;
    double scout_heatmap_scale  = 0.25;

    // BSMCME / GRAVE / DCFR Search Tuning
    double bsmcme_c               = 0.82;
    int bsmcme_max_iterations     = 1422;
    int bsmcme_rollout_depth      = 8;
    double bsmcme_variance_pen    = 0.22;
    double dcfr_alpha             = 1.5;
    double dcfr_gamma             = 2.0;
    double dcfr_optimism          = 0.5;
    double purification_threshold = 0.30;
    int grave_ref_threshold       = 32;
    double rave_equiv_k           = 100.0;

    // Tactical Horizon & Rollout Policy (previously hardcoded)
    int quiescence_depth          = 4;
    int quiescence_delta_margin   = 1100;
    double eval_tanh_scale        = 1200.0;
    int rollout_history_prob      = 80;
    int king_threat_extension     = 1;

    // Sampling Priors, Auxiliary SIR Filter & Diffusion Buffers
    int belief_max_samples          = 1028;
    int belief_max_attempt_factor   = 32;
    int belief_ledger_limit         = 64;
    int sir_bank_min                = 128;
    int sir_bank_mid                = 256;
    int sir_bank_max                = 512;
    double sir_resample_threshold   = 0.55;
    int sir_rejuv_divisor           = 16;
    double apf_mismatch_decay       = 0.25;
    double obs_match_boost          = 8.0;
    int diffusion_base_steps        = 3;
    int diffusion_ply_divisor       = 6;
    double diffusion_knight_mult    = 1.45;
    double diffusion_pawn_mult      = 0.40;
    int castle_sample_min_ply       = 10;

    // Heatmap Risk Thresholds
    double belief_heatmap_weight            = 1250.0;
    double belief_heatmap_major_multiplier  = 1.8;
    double belief_heatmap_king_multiplier   = 5.5;
    double belief_heatmap_risk_floor        = 0.22;

    // Belief calibration likelihood multiplier
    double belief_high_value_likelihood     = 0.70;

    // Opponent-visibility tuning
    int exposure_penalty                    = 260;
    int hidden_attack_bonus                 = 90;
};

constexpr uint64_t RANK_1 = 0x00000000000000FFULL;
constexpr uint64_t RANK_2 = 0x000000000000FF00ULL;
constexpr uint64_t RANK_7 = 0x00FF000000000000ULL;
constexpr uint64_t RANK_8 = 0xFF00000000000000ULL;

constexpr uint8_t MOVE_QUIET = 0;
constexpr uint8_t MOVE_CAPTURE = 1;
constexpr uint8_t MOVE_DOUBLE_PAWN_PUSH = 2;
constexpr uint8_t MOVE_EN_PASSANT = 3;
constexpr uint8_t MOVE_KING_CASTLE = 4;
constexpr uint8_t MOVE_QUEEN_CASTLE = 5;
constexpr uint8_t MOVE_PROMOTE_KNIGHT = 6;
constexpr uint8_t MOVE_PROMOTE_BISHOP = 7;
constexpr uint8_t MOVE_PROMOTE_ROOK = 8;
constexpr uint8_t MOVE_PROMOTE_QUEEN = 9;

struct Move {
    uint8_t from;
    uint8_t to;
    uint8_t piece;
    uint8_t flag;

    bool operator==(const Move& o) const {
        return from == o.from && to == o.to && piece == o.piece && flag == o.flag;
    }
};

struct UndoState {
    uint64_t prev_metadata;
    uint64_t prev_hash;
    int8_t captured_piece;
    uint8_t captured_sq;
};

struct GameState {
    uint64_t pieces[2][6];
    uint64_t white_occ;
    uint64_t black_occ;
    uint64_t metadata;
    uint64_t hash;

    std::vector<uint64_t> get_raw_bits() const {
        std::vector<uint64_t> raw(13);
        int idx = 0;
        for (int c = 0; c < 2; ++c) {
            for (int p = 0; p < 6; ++p) {
                raw[idx++] = pieces[c][p];
            }
        }
        raw[12] = metadata;
        return raw;
    }
};

inline uint8_t get_castling_rights(const GameState& s) { return (s.metadata >> 1) & 0x0F; }
inline void set_castling_rights(GameState& s, uint8_t rights) { s.metadata = (s.metadata & ~(0x0FULL << 1)) | ((uint64_t)(rights & 0x0F) << 1); }
inline void clear_castling_for_side(GameState& s, int color) { s.metadata &= (color == WHITE) ? ~(3ULL << 1) : ~(3ULL << 3); }

inline void clear_ep(GameState& s) { s.metadata &= ~((1ULL << 11) | (0x3FULL << 5)); }
inline void set_ep(GameState& s, int sq) {
    s.metadata &= ~((1ULL << 11) | (0x3FULL << 5));
    s.metadata |= (1ULL << 11) | ((uint64_t)(sq & 0x3F) << 5);
}
inline bool is_ep_valid(const GameState& s) { return (s.metadata & (1ULL << 11)) != 0; }
inline int get_ep_square(const GameState& s) { return (s.metadata >> 5) & 0x3F; }

struct TrackedPieceState {
    int last_known_sq;
    int last_seen_ply;
    bool is_alive;
};

struct DeductionTracker {
    int last_cleared_ply[64];
    uint64_t persistent_cleared_mask;
    TrackedPieceState tracked_pieces[2][6][8];
    uint64_t candidate_attacker_origins[2];
    uint64_t pawn_capture_origins_mask[2];
    uint64_t recent_capture_squares[2];
    uint64_t infiltrating_piece_mask[2];
    int observed_capture_events[2];

    void reset() {
        for (int i = 0; i < 64; ++i) last_cleared_ply[i] = -1;
        persistent_cleared_mask = 0ULL;
        candidate_attacker_origins[0] = candidate_attacker_origins[1] = 0ULL;
        pawn_capture_origins_mask[0] = pawn_capture_origins_mask[1] = 0ULL;
        recent_capture_squares[0] = recent_capture_squares[1] = 0ULL;
        infiltrating_piece_mask[0] = infiltrating_piece_mask[1] = 0ULL;
        observed_capture_events[0] = observed_capture_events[1] = 0;

        for (int i = 0; i < 8; ++i) tracked_pieces[0][PAWN][i] = {8 + i, 0, true};
        tracked_pieces[0][KNIGHT][0] = {1, 0, true};  tracked_pieces[0][KNIGHT][1] = {6, 0, true};
        tracked_pieces[0][BISHOP][0] = {2, 0, true};  tracked_pieces[0][BISHOP][1] = {5, 0, true};
        tracked_pieces[0][ROOK][0]   = {0, 0, true};  tracked_pieces[0][ROOK][1]   = {7, 0, true};
        tracked_pieces[0][QUEEN][0]  = {3, 0, true};
        tracked_pieces[0][KING][0]   = {4, 0, true};

        for (int i = 0; i < 8; ++i) tracked_pieces[1][PAWN][i] = {48 + i, 0, true};
        tracked_pieces[1][KNIGHT][0] = {57, 0, true}; tracked_pieces[1][KNIGHT][1] = {62, 0, true};
        tracked_pieces[1][BISHOP][0] = {58, 0, true}; tracked_pieces[1][BISHOP][1] = {61, 0, true};
        tracked_pieces[1][ROOK][0]   = {56, 0, true}; tracked_pieces[1][ROOK][1]   = {63, 0, true};
        tracked_pieces[1][QUEEN][0]  = {59, 0, true};
        tracked_pieces[1][KING][0]   = {60, 0, true};
    }
};

struct ObservationEvent {
    uint64_t visible_mask = 0ULL;
    uint64_t white_occ = 0ULL;
    uint64_t black_occ = 0ULL;
    uint64_t known_empty = 0ULL;
    int ply = 0;
    int observer_color = WHITE;
};

struct RobustBeliefState {
    std::deque<ObservationEvent> ledger;
    uint64_t last_visible[2] = {0ULL, 0ULL};
    int last_consistent_ply = 0;

    void clear() {
        ledger.clear();
        last_visible[0] = last_visible[1] = 0ULL;
        last_consistent_ply = 0;
    }
};

struct SIRParticleBank {
    std::vector<GameState> particles[2];
    std::vector<double> weights[2];
    int last_ply[2] = {-1, -1};
    bool initialized[2] = {false, false};

    void clear() {
        for (int c = 0; c < 2; ++c) {
            particles[c].clear();
            weights[c].clear();
            last_ply[c] = -1;
            initialized[c] = false;
        }
    }
};

struct BSMCMENode {
    Move move;
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    uint32_t visits;
    float total_reward;
    float sum_squared_reward;
    float min_reward;
    float max_reward;
    uint16_t decisive_wins;
    uint8_t player_just_moved;
    bool rejected_king_danger;
    bool lands_defended;

    // GRAVE local AMAF statistics per tree node
    uint32_t amaf_visits;
    float amaf_reward;

    void reset() {
        move = {0, 0, 0, 0};
        player_just_moved = 255;
        parent = -1;
        first_child = -1;
        next_sibling = -1;
        visits = 0;
        total_reward = 0.0f;
        sum_squared_reward = 0.0f;
        min_reward = 1e9f;
        max_reward = -1e9f;
        decisive_wins = 0;
        rejected_king_danger = false;
        lands_defended = false;
        amaf_visits = 0;
        amaf_reward = 0.0f;
    }

    float variance() const {
        if (visits <= 1) return 0.25f;
        float mean = total_reward / visits;
        float var = (sum_squared_reward / visits) - (mean * mean);
        return std::max(0.0f, var);
    }
};

struct MoveAnalysis {
    Move move;
    double mean_score;
    int min_score;
    int max_score;
    int decisive_wins;
    double utility;
    bool rejected_king_danger;
    bool rejected_hanging_major;
    bool lands_defended;
    bool captures_active_attacker;
    bool blocks_advanced_piece;
};

struct ScoutAnalysis {
    int square;
    int total_voi;
    int new_tiles;
    bool scouts_king_perimeter;
    bool under_threat;
    bool targets_recent_capture_zone;
};

struct DecisionDiagnostics {
    Move selected_move;
    std::vector<MoveAnalysis> candidates;
    std::vector<GameState> belief_samples;
    uint64_t unobserved_attack_mask;
    uint64_t candidate_attacker_origins[2];
    uint64_t recent_capture_squares[2];
    uint64_t infiltrating_piece_mask[2];
    std::array<double, 64> aggregated_risk_heatmap{};
    uint64_t pawn_capture_origins_mask[2];
    int observed_capture_events[2];
};

class Simulator {
public:
    Simulator();

    EngineConfig config;
    mutable DeductionTracker deductions;
    mutable RobustBeliefState robust_belief;
    mutable SIRParticleBank sir_filter;
    mutable std::mutex deduction_mutex;
    mutable std::vector<uint64_t> hash_history;

    static constexpr int MAX_BSMCME_NODES = 1048576;
    mutable std::vector<BSMCMENode> bsmcme_arena;
    mutable int arena_head = 0;

    mutable std::vector<uint32_t> node_avail;
    mutable std::vector<double> history_score;
    mutable std::vector<uint32_t> history_visits;

    int allocate_node() const;

    void reset_board(GameState& s) const;
    void reset_deductions() const;
    void squash_occupancy(GameState& s) const;
    GameState make_observation_state(const GameState& true_state, int observer_color, uint64_t visible_mask) const;
    bool validate_observation_state(const GameState& observation_state, int observer_color, uint64_t visible_mask) const;

    void apply_move(GameState& s, const Move& move) const;
    UndoState make_move_in_place(GameState& s, const Move& move) const;
    void unmake_move_in_place(GameState& s, const Move& move, const UndoState& undo) const;

    bool attempt_move(GameState& s, const Move& move) const;
    void pass_turn(GameState& s) const;
    bool is_threefold_repetition() const;

    bool execute_authoritative_move(GameState& s, const Move& move, int ply_count);

    int generate_pseudo_moves(const GameState& s, int color, Move* out) const;
    int generate_pseudo_captures(const GameState& s, int color, Move* out) const;
    int generate_moves_for_square(const GameState& s, int color, int from_sq, Move* out) const;

    uint64_t get_rook_vision(int sq, uint64_t occ) const;
    uint64_t get_bishop_vision(int sq, uint64_t occ) const;
    uint64_t get_queen_vision(int sq, uint64_t occ) const;

    bool is_square_attacked(const GameState& s, int sq, int attacker) const;
    bool is_in_check(const GameState& s, int color) const;
    bool is_king_captured(const GameState& s, int color) const;
    uint64_t get_visibility_mask(const GameState& s, int color) const;

    int evaluate_state(const GameState& s, int color, int ply_count = 0) const;
    int evaluate_state_vis(const GameState& s, int color, int ply_count, uint64_t opp_visible_mask) const;

    int quiescence_eval(GameState& s, int root_color, int ply_count, int q_depth, int alpha, int beta) const;

    std::vector<GameState> sample_determinizations(const GameState& s, int observer_color, uint64_t visible_mask, int num_samples, int ply_count, uint64_t seed) const;

    int select_ai_scout(const GameState& s, int color, uint64_t visible_mask,
                        const std::vector<int>& scouted_origins,
                        const std::vector<int>& legal_scout_sqs,
                        int ply_count = 0) const;

    Move select_ai_move(const GameState& s, int color, uint64_t visible_mask,
                        const std::vector<Move>& legal_moves,
                        int depth, int num_samples,
                        int ply_count = 0, uint64_t seed = 0ULL) const;

    DecisionDiagnostics analyze_ai_move(const GameState& s, int color, uint64_t visible_mask,
                                        const std::vector<Move>& legal_moves,
                                        int depth, int num_samples,
                                        int ply_count = 0, uint64_t seed = 0ULL) const;

    std::vector<ScoutAnalysis> analyze_scouts(const GameState& s, int color, uint64_t visible_mask,
                                              const std::vector<int>& legal_scout_sqs,
                                              int ply_count = 0) const;

    int count_king_escapes(const GameState& s, int king_color) const;
    uint64_t get_attack_coverage(const GameState& s, int attacking_color) const;

    void register_observation_history(const GameState& s, uint64_t visible_mask, int ply_count) const;
    void record_piece_captured(int victim_sq, int victim_type, int victim_color) const;

    bool belief_state_valid(const GameState& candidate, int observer_color, uint64_t visible_mask) const;
    uint64_t retro_deduce_positions(int piece, int color, int from_sq, int elapsed_plies,
                                    uint64_t impossible_mask, uint64_t known_occ) const;
    double expected_belief_reduction(const std::vector<GameState>& particles, int scout_sq,
                                    int color, uint64_t visible_mask) const;
    double outcome_coupled_scout_utility(const std::vector<GameState>& particles, int scout_sq,
                                         int color, uint64_t visible_mask) const;

    uint64_t compute_hash(const GameState& s) const;

private:
    void init_ray_masks();
    void init_attack_masks();
    void init_magic_tables();
    void init_zobrist();

    // Magic Bitboard structures for O(1) sliding attacks
    struct MagicEntry {
        uint64_t mask;
        uint64_t magic;
        uint32_t offset;
        uint8_t shift;
    };
    MagicEntry rook_magics[64];
    MagicEntry bishop_magics[64];
    std::vector<uint64_t> rook_attack_table;
    std::vector<uint64_t> bishop_attack_table;

    uint64_t compute_rook_attacks_slow(int sq, uint64_t occ) const;
    uint64_t compute_bishop_attacks_slow(int sq, uint64_t occ) const;

    uint8_t knight_dist[64][64];
    uint8_t king_dist[64][64];
    void init_distance_tables();

    size_t compute_dynamic_bank_size(const GameState& obs, int observer_color, uint64_t visible_mask) const;
    double score_prior_move(const GameState& s, const Move& m, int mover_color) const;
    void roughen_particle_unlocked(GameState& pt, int observer_color, int enemy_color,
                                   uint64_t visible_mask, uint64_t known_empty,
                                   std::mt19937& rng) const;

    std::vector<GameState> sample_direct_unlocked(const GameState& obs, int observer_color, uint64_t visible_mask, int target_samples, int ply_count, uint64_t seed) const;
    void propagate_sir_filter_locked(const GameState& obs, int observer_color, uint64_t visible_mask, int ply_count, uint64_t seed, bool force_resample = false) const;
    std::vector<GameState> sample_determinizations_impl(const GameState& s, int observer_color, uint64_t visible_mask, int num_samples, int ply_count, uint64_t seed, bool force_refresh) const;

    std::array<double, 64> compute_belief_heatmap(const std::vector<GameState>& particles, int opp_color) const;
    int evaluate_positional(const GameState& s, int color, int ply_count) const;
    bool move_exposes_heavy(const GameState& after, const Move& m, int color) const;

    bool is_path_clear(int from_sq, int to_sq, uint64_t known_occ) const;
    bool is_kinematically_reachable(int piece, int from_sq, int to_sq, int plies_available, int color, uint64_t known_occ) const;

    uint64_t ray_up[64], ray_down[64], ray_left[64], ray_right[64];
    uint64_t ray_ur[64], ray_ul[64], ray_dr[64], ray_dl[64];
    uint64_t diagonal_mask[64], orthogonal_mask[64];
    uint64_t knight_attacks[64], king_attacks[64], pawn_attacks[2][64];

    uint64_t zobrist_pieces[2][6][64];
    uint64_t zobrist_turn;
    uint64_t zobrist_castling[16];
    uint64_t zobrist_ep[8];
};

} // namespace pomdp64
#endif // POMDP64_HPP