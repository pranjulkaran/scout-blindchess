/**
 * @file engine/src/pomdp64.cpp
 * @brief Auxiliary SIR Particle Filtering + Magic Bitboards + In-Place Unmake +
 *        Configurable Quiescence + Outcome-Coupled Scouting + O(1) GRAVE + Root DCFR.
 */

#include "pomdp64.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <random>

namespace pomdp64 {

namespace {

constexpr int PHASE_WEIGHTS[6] = {0, 1, 1, 2, 4, 0};

constexpr int PESTO_MG[6][64] = {
    // PAWN
    {
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    // KNIGHT
    {
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23
    },
    // BISHOP
    {
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,  7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    // ROOK
    {
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80,  67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26
    },
    // QUEEN
    {
         -28,   0,  29,  12,  59,  44,  43,  45,
         -24, -39,  -5,   1, -16,  57,  28,  54,
         -13, -17,   7,   8,  29,  56,  47,  57,
         -27, -27, -16, -16,  -1,  17,  -2,   1,
          -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
          -1, -18,  -9,  10, -15, -25, -31, -50
    },
    // KING
    {
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,  37, -28, -20, -36, -12,   4,   5,
         27,  15, -20, -36, -42, -29,  21,  24
    }
};

constexpr int PESTO_EG[6][64] = {
    // PAWN
    {
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 199, 199, 190, 185, 193, 170, 154,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    // KNIGHT
    {
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    // BISHOP
    {
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    // ROOK
    {
         13,  10,  18,  15,  12,  12,   8,   5,
         11,  13,  13,  11,  -3,   3,   8,   3,
          7,   7,   7,   5,   4,  -3,  -5,  -3,
          4,   3,  13,   1,   2,   1,  -1,   2,
          3,   5,  8,   4,  -5,  -6,  -8, -11,
         -4,   0,  -5,  -1,  -7, -12,  -8, -16,
         -6,  -6,   0,   2,  -9,  -9, -11,  -3,
         -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    // QUEEN
    {
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    // KING
    {
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

static inline uint64_t clip_positive(uint64_t ray, uint64_t blockers, const uint64_t* table) {
    return blockers ? ray ^ table[__builtin_ctzll(blockers)] : ray;
}

static inline uint64_t clip_negative(uint64_t ray, uint64_t blockers, const uint64_t* table) {
    return blockers ? ray ^ table[63 - __builtin_clzll(blockers)] : ray;
}

static uint64_t index_to_blocker(int index, int bits, uint64_t mask) {
    uint64_t result = 0ULL;
    for (int i = 0; i < bits; ++i) {
        int bit_pos = __builtin_ctzll(mask);
        mask &= mask - 1;
        if (index & (1 << i)) result |= (1ULL << bit_pos);
    }
    return result;
}

} // namespace

Simulator::Simulator() {
    init_ray_masks();
    init_attack_masks();
    init_magic_tables();
    init_distance_tables();
    init_zobrist();
    deductions.reset();
    robust_belief.clear();
    sir_filter.clear();
    bsmcme_arena.resize(MAX_BSMCME_NODES);

    node_avail.resize(MAX_BSMCME_NODES, 0);
    history_score.resize(4096, 0.0);
    history_visits.resize(4096, 0);

    arena_head = 0;
}

int Simulator::allocate_node() const {
    if (arena_head >= MAX_BSMCME_NODES) return -1;
    int idx = arena_head++;
    bsmcme_arena[idx].reset();
    return idx;
}

void Simulator::init_distance_tables() {
    for (int src = 0; src < 64; ++src) {
        for (int dst = 0; dst < 64; ++dst) {
            knight_dist[src][dst] = 255;
            int r1 = src >> 3, f1 = src & 7;
            int r2 = dst >> 3, f2 = dst & 7;
            king_dist[src][dst] = std::max(std::abs(r1 - r2), std::abs(f1 - f2));
        }

        std::vector<int> q;
        q.push_back(src);
        knight_dist[src][src] = 0;
        size_t head = 0;
        while (head < q.size()) {
            int curr = q[head++];
            uint64_t att = knight_attacks[curr];
            while (att) {
                int nxt = __builtin_ctzll(att);
                if (knight_dist[src][nxt] == 255) {
                    knight_dist[src][nxt] = knight_dist[src][curr] + 1;
                    q.push_back(nxt);
                }
                att &= att - 1;
            }
        }
    }
}

bool Simulator::is_path_clear(int from_sq, int to_sq, uint64_t known_occ) const {
    if (from_sq == to_sq) return true;

    uint64_t mask = ~(1ULL << to_sq);
    uint64_t obs = known_occ & mask;

    if ((from_sq & 7) == (to_sq & 7)) {
        if (from_sq < to_sq) return ((ray_up[from_sq] ^ ray_up[to_sq]) & obs) == 0;
        else return ((ray_down[from_sq] ^ ray_down[to_sq]) & obs) == 0;
    }
    if ((from_sq >> 3) == (to_sq >> 3)) {
        if (from_sq < to_sq) return ((ray_right[from_sq] ^ ray_right[to_sq]) & obs) == 0;
        else return ((ray_left[from_sq] ^ ray_left[to_sq]) & obs) == 0;
    }
    if (std::abs((from_sq & 7) - (to_sq & 7)) == std::abs((from_sq >> 3) - (to_sq >> 3))) {
        if (from_sq < to_sq) {
            if ((from_sq & 7) < (to_sq & 7)) return ((ray_ur[from_sq] ^ ray_ur[to_sq]) & obs) == 0;
            else return ((ray_ul[from_sq] ^ ray_ul[to_sq]) & obs) == 0;
        } else {
            if ((from_sq & 7) < (to_sq & 7)) return ((ray_dr[from_sq] ^ ray_dr[to_sq]) & obs) == 0;
            else return ((ray_dl[from_sq] ^ ray_dl[to_sq]) & obs) == 0;
        }
    }
    return true;
}

bool Simulator::is_kinematically_reachable(int piece, int from_sq, int to_sq, int plies_available, int color, uint64_t known_occ) const {
    if (from_sq == to_sq) return true;
    if (plies_available <= 0) return false;

    int r_from = from_sq >> 3, f_from = from_sq & 7;
    int r_to   = to_sq >> 3,   f_to   = to_sq & 7;
    int rank_dir = (color == WHITE) ? 1 : -1;

    switch (piece) {
        case KING:   return king_dist[from_sq][to_sq] <= plies_available;
        case KNIGHT: return knight_dist[from_sq][to_sq] <= plies_available;
        case PAWN: {
            if (r_to == 0 || r_to == 7) return false;
            int delta_r = (r_to - r_from) * rank_dir;
            int delta_f = std::abs(f_to - f_from);
            if (delta_r < 0) return false;
            if (delta_r == 0 && delta_f > 0) return false;
            int home_r = (color == WHITE) ? 1 : 6;
            int max_forward = plies_available + (r_from == home_r ? 1 : 0);
            if (delta_r > max_forward) return false;
            if (delta_f > delta_r || delta_f > plies_available) return false;
            if (delta_f == 0) {
                int step_dir = (color == WHITE) ? 8 : -8;
                int curr_sq = from_sq + step_dir;
                for (int step = 1; step <= delta_r; ++step) {
                    if (known_occ & (1ULL << curr_sq)) return false;
                    curr_sq += step_dir;
                }
            }
            return true;
        }
        case BISHOP: {
            if (((r_from + f_from) & 1) != ((r_to + f_to) & 1)) return false;
            if (plies_available == 1) return is_path_clear(from_sq, to_sq, known_occ);
            return get_bishop_vision(from_sq, known_occ) != 0ULL;
        }
        case ROOK: {
            if (plies_available == 1) {
                if (r_from != r_to && f_from != f_to) return false;
                return is_path_clear(from_sq, to_sq, known_occ);
            }
            return get_rook_vision(from_sq, known_occ) != 0ULL;
        }
        case QUEEN: {
            if (plies_available == 1) {
                bool straight = (r_from == r_to || f_from == f_to);
                bool diagonal = (std::abs(r_from - r_to) == std::abs(f_from - f_to));
                if (!straight && !diagonal) return false;
                return is_path_clear(from_sq, to_sq, known_occ);
            }
            return get_queen_vision(from_sq, known_occ) != 0ULL;
        }
    }
    return false;
}

void Simulator::init_zobrist() {
    std::mt19937_64 rng(0x88884444ULL);
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            for (int s = 0; s < 64; ++s) zobrist_pieces[c][p][s] = rng();
        }
    }
    zobrist_turn = rng();
    for (int i = 0; i < 16; ++i) zobrist_castling[i] = rng();
    for (int i = 0; i < 8; ++i) zobrist_ep[i] = rng();
}

uint64_t Simulator::compute_hash(const GameState& s) const {
    uint64_t h = 0;
    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) {
            uint64_t bb = s.pieces[c][p];
            while (bb) {
                h ^= zobrist_pieces[c][p][__builtin_ctzll(bb)];
                bb &= bb - 1;
            }
        }
    }
    if (s.metadata & 1ULL) h ^= zobrist_turn;
    h ^= zobrist_castling[get_castling_rights(s)];
    if (is_ep_valid(s)) {
        int ep_sq = get_ep_square(s);
        h ^= zobrist_ep[ep_sq & 7];
    }
    return h;
}

void Simulator::init_ray_masks() {
    for (int s = 0; s < 64; ++s) {
        int f = s & 7, r = s >> 3;
        ray_up[s] = ray_down[s] = ray_left[s] = ray_right[s] = 0ULL;
        ray_ur[s] = ray_ul[s] = ray_dr[s] = ray_dl[s] = 0ULL;
        for (int rr = r + 1; rr < 8; ++rr)  ray_up[s]    |= 1ULL << (rr * 8 + f);
        for (int rr = r - 1; rr >= 0; --rr) ray_down[s]  |= 1ULL << (rr * 8 + f);
        for (int ff = f + 1; ff < 8; ++ff)  ray_right[s] |= 1ULL << (r * 8 + ff);
        for (int ff = f - 1; ff >= 0; --ff) ray_left[s]  |= 1ULL << (r * 8 + ff);
        for (int rr = r + 1, ff = f + 1; rr < 8 && ff < 8; ++rr, ++ff)   ray_ur[s] |= 1ULL << (rr * 8 + ff);
        for (int rr = r + 1, ff = f - 1; rr < 8 && ff >= 0; ++rr, --ff)  ray_ul[s] |= 1ULL << (rr * 8 + ff);
        for (int rr = r - 1, ff = f + 1; rr >= 0 && ff < 8; --rr, ++ff)  ray_dr[s] |= 1ULL << (rr * 8 + ff);
        for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; --rr, --ff) ray_dl[s] |= 1ULL << (rr * 8 + ff);

        diagonal_mask[s] = ray_ur[s] | ray_ul[s] | ray_dr[s] | ray_dl[s];
        orthogonal_mask[s] = ray_up[s] | ray_down[s] | ray_left[s] | ray_right[s];
    }
}

uint64_t Simulator::compute_rook_attacks_slow(int sq, uint64_t occ) const {
    return clip_positive(ray_up[sq], occ & ray_up[sq], ray_up) |
           clip_positive(ray_right[sq], occ & ray_right[sq], ray_right) |
           clip_negative(ray_down[sq], occ & ray_down[sq], ray_down) |
           clip_negative(ray_left[sq], occ & ray_left[sq], ray_left);
}

uint64_t Simulator::compute_bishop_attacks_slow(int sq, uint64_t occ) const {
    return clip_positive(ray_ur[sq], occ & ray_ur[sq], ray_ur) |
           clip_positive(ray_ul[sq], occ & ray_ul[sq], ray_ul) |
           clip_negative(ray_dr[sq], occ & ray_dr[sq], ray_dr) |
           clip_negative(ray_dl[sq], occ & ray_dl[sq], ray_dl);
}

void Simulator::init_magic_tables() {
    rook_attack_table.clear();
    bishop_attack_table.clear();
    rook_attack_table.reserve(102400);
    bishop_attack_table.reserve(5248);

    std::mt19937_64 rng(0x123456789ABCDEF0ULL);
    auto sparse_rand = [&]() -> uint64_t {
        return rng() & rng() & rng();
    };

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;

        uint64_t r_mask = 0ULL;
        for (int rr = r + 1; rr <= 6; ++rr) r_mask |= (1ULL << (rr * 8 + f));
        for (int rr = r - 1; rr >= 1; --rr) r_mask |= (1ULL << (rr * 8 + f));
        for (int ff = f + 1; ff <= 6; ++ff) r_mask |= (1ULL << (r * 8 + ff));
        for (int ff = f - 1; ff >= 1; --ff) r_mask |= (1ULL << (r * 8 + ff));

        int r_bits = __builtin_popcountll(r_mask);
        int r_size = 1 << r_bits;
        std::vector<uint64_t> r_occ(r_size), r_att(r_size);
        for (int i = 0; i < r_size; ++i) {
            r_occ[i] = index_to_blocker(i, r_bits, r_mask);
            r_att[i] = compute_rook_attacks_slow(sq, r_occ[i]);
        }

        std::vector<uint64_t> used(r_size);
        std::vector<uint32_t> epoch(r_size, 0);
        uint32_t cur_epoch = 0;
        while (true) {
            uint64_t magic = sparse_rand();
            if (__builtin_popcountll((r_mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            cur_epoch++;
            bool fail = false;
            for (int i = 0; i < r_size; ++i) {
                uint32_t idx = static_cast<uint32_t>((r_occ[i] * magic) >> (64 - r_bits));
                if (epoch[idx] != cur_epoch) {
                    epoch[idx] = cur_epoch;
                    used[idx] = r_att[i];
                } else if (used[idx] != r_att[i]) {
                    fail = true;
                    break;
                }
            }
            if (!fail) {
                rook_magics[sq] = {r_mask, magic, static_cast<uint32_t>(rook_attack_table.size()), static_cast<uint8_t>(64 - r_bits)};
                rook_attack_table.insert(rook_attack_table.end(), used.begin(), used.end());
                break;
            }
        }

        uint64_t b_mask = diagonal_mask[sq] & 0x007E7E7E7E7E7E00ULL;
        int b_bits = __builtin_popcountll(b_mask);
        int b_size = 1 << b_bits;
        std::vector<uint64_t> b_occ(b_size), b_att(b_size);
        for (int i = 0; i < b_size; ++i) {
            b_occ[i] = index_to_blocker(i, b_bits, b_mask);
            b_att[i] = compute_bishop_attacks_slow(sq, b_occ[i]);
        }

        used.assign(b_size, 0ULL);
        epoch.assign(b_size, 0);
        cur_epoch = 0;
        while (true) {
            uint64_t magic = sparse_rand();
            if (__builtin_popcountll((b_mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            cur_epoch++;
            bool fail = false;
            for (int i = 0; i < b_size; ++i) {
                uint32_t idx = static_cast<uint32_t>((b_occ[i] * magic) >> (64 - b_bits));
                if (epoch[idx] != cur_epoch) {
                    epoch[idx] = cur_epoch;
                    used[idx] = b_att[i];
                } else if (used[idx] != b_att[i]) {
                    fail = true;
                    break;
                }
            }
            if (!fail) {
                bishop_magics[sq] = {b_mask, magic, static_cast<uint32_t>(bishop_attack_table.size()), static_cast<uint8_t>(64 - b_bits)};
                bishop_attack_table.insert(bishop_attack_table.end(), used.begin(), used.end());
                break;
            }
        }
    }
}

void Simulator::init_attack_masks() {
    constexpr int knight_delta[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
    constexpr int king_delta[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int s = 0; s < 64; ++s) {
        knight_attacks[s] = king_attacks[s] = pawn_attacks[WHITE][s] = pawn_attacks[BLACK][s] = 0ULL;
        int f = s & 7, r = s >> 3;
        for (const auto& d : knight_delta) {
            int nf = f + d[0], nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) knight_attacks[s] |= 1ULL << (nr * 8 + nf);
        }
        for (const auto& d : king_delta) {
            int nf = f + d[0], nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) king_attacks[s] |= 1ULL << (nr * 8 + nf);
        }
        if (r < 7) {
            if (f > 0) pawn_attacks[WHITE][s] |= 1ULL << ((r + 1) * 8 + (f - 1));
            if (f < 7) pawn_attacks[WHITE][s] |= 1ULL << ((r + 1) * 8 + (f + 1));
        }
        if (r > 0) {
            if (f > 0) pawn_attacks[BLACK][s] |= 1ULL << ((r - 1) * 8 + (f - 1));
            if (f < 7) pawn_attacks[BLACK][s] |= 1ULL << ((r - 1) * 8 + (f + 1));
        }
    }
}

void Simulator::reset_deductions() const {
    std::lock_guard<std::mutex> guard(deduction_mutex);
    deductions.reset();
    robust_belief.clear();
    sir_filter.clear();
}

void Simulator::reset_board(GameState& s) const {
    std::lock_guard<std::mutex> guard(deduction_mutex);

    for (int c = 0; c < 2; ++c) {
        for (int p = 0; p < 6; ++p) s.pieces[c][p] = 0ULL;
    }
    s.pieces[WHITE][PAWN]   = 0x000000000000FF00ULL;
    s.pieces[WHITE][KNIGHT] = 0x0000000000000042ULL;
    s.pieces[WHITE][BISHOP] = 0x0000000000000024ULL;
    s.pieces[WHITE][ROOK]   = 0x0000000000000081ULL;
    s.pieces[WHITE][QUEEN]  = 0x0000000000000008ULL;
    s.pieces[WHITE][KING]   = 0x0000000000000010ULL;

    s.pieces[BLACK][PAWN]   = 0x00FF000000000000ULL;
    s.pieces[BLACK][KNIGHT] = 0x4200000000000000ULL;
    s.pieces[BLACK][BISHOP] = 0x2400000000000000ULL;
    s.pieces[BLACK][ROOK]   = 0x8100000000000000ULL;
    s.pieces[BLACK][QUEEN]  = 0x0800000000000000ULL;
    s.pieces[BLACK][KING]   = 0x1000000000000000ULL;

    squash_occupancy(s);
    s.metadata = 0ULL;
    set_castling_rights(s, 0xF);
    s.hash = compute_hash(s);
    deductions.reset();
    sir_filter.clear();
    hash_history.clear();
    hash_history.push_back(s.hash);
}

void Simulator::squash_occupancy(GameState& s) const {
    s.white_occ = s.pieces[WHITE][PAWN] | s.pieces[WHITE][KNIGHT] | s.pieces[WHITE][BISHOP] |
                  s.pieces[WHITE][ROOK] | s.pieces[WHITE][QUEEN]  | s.pieces[WHITE][KING];
    s.black_occ = s.pieces[BLACK][PAWN] | s.pieces[BLACK][KNIGHT] | s.pieces[BLACK][BISHOP] |
                  s.pieces[BLACK][ROOK] | s.pieces[BLACK][QUEEN]  | s.pieces[BLACK][KING];
}

GameState Simulator::make_observation_state(const GameState& true_state, int observer_color, uint64_t visible_mask) const {
    GameState obs{};
    if (observer_color != WHITE && observer_color != BLACK) return obs;
    const int enemy = observer_color ^ 1;
    for (int p = 0; p < 6; ++p) {
        obs.pieces[observer_color][p] = true_state.pieces[observer_color][p];
        obs.pieces[enemy][p] = true_state.pieces[enemy][p] & visible_mask;
    }
    obs.metadata = true_state.metadata & 1ULL;
    squash_occupancy(obs);
    obs.hash = compute_hash(obs);
    return obs;
}

bool Simulator::validate_observation_state(const GameState& observation_state, int observer_color, uint64_t visible_mask) const {
    if (observer_color != WHITE && observer_color != BLACK) return false;
    const int enemy = observer_color ^ 1;
    uint64_t enemy_bits = 0ULL, white = 0ULL, black = 0ULL;
    for (int p = 0; p < 6; ++p) {
        enemy_bits |= observation_state.pieces[enemy][p];
        white |= observation_state.pieces[WHITE][p];
        black |= observation_state.pieces[BLACK][p];
    }
    if (enemy_bits & ~visible_mask) return false;
    if (observation_state.metadata & ~1ULL) return false;
    if (white & black) return false;
    return observation_state.white_occ == white &&
           observation_state.black_occ == black;
}

uint64_t Simulator::get_rook_vision(int sq, uint64_t occ) const {
    const MagicEntry& m = rook_magics[sq];
    uint32_t idx = static_cast<uint32_t>(((occ & m.mask) * m.magic) >> m.shift);
    return rook_attack_table[m.offset + idx];
}

uint64_t Simulator::get_bishop_vision(int sq, uint64_t occ) const {
    const MagicEntry& m = bishop_magics[sq];
    uint32_t idx = static_cast<uint32_t>(((occ & m.mask) * m.magic) >> m.shift);
    return bishop_attack_table[m.offset + idx];
}

uint64_t Simulator::get_queen_vision(int sq, uint64_t occ) const {
    return get_bishop_vision(sq, occ) | get_rook_vision(sq, occ);
}

void Simulator::apply_move(GameState& s, const Move& move) const {
    int color = (s.metadata & 1ULL) ? BLACK : WHITE;
    int enemy = color ^ 1;
    int from = move.from, to = move.to, piece = move.piece;

    uint64_t h = s.hash;
    h ^= zobrist_castling[get_castling_rights(s)];
    if (is_ep_valid(s)) h ^= zobrist_ep[get_ep_square(s) & 7];

    if (move.flag == MOVE_KING_CASTLE) {
        if (color == WHITE) {
            s.pieces[WHITE][KING] &= ~(1ULL << 4);  s.pieces[WHITE][KING] |=  (1ULL << 6);
            s.pieces[WHITE][ROOK] &= ~(1ULL << 7);  s.pieces[WHITE][ROOK] |=  (1ULL << 5);
            h ^= zobrist_pieces[WHITE][KING][4] ^ zobrist_pieces[WHITE][KING][6];
            h ^= zobrist_pieces[WHITE][ROOK][7] ^ zobrist_pieces[WHITE][ROOK][5];
        } else {
            s.pieces[BLACK][KING] &= ~(1ULL << 60); s.pieces[BLACK][KING] |=  (1ULL << 62);
            s.pieces[BLACK][ROOK] &= ~(1ULL << 63); s.pieces[BLACK][ROOK] |=  (1ULL << 61);
            h ^= zobrist_pieces[BLACK][KING][60] ^ zobrist_pieces[BLACK][KING][62];
            h ^= zobrist_pieces[BLACK][ROOK][63] ^ zobrist_pieces[BLACK][ROOK][61];
        }
        clear_castling_for_side(s, color);
        clear_ep(s);
        squash_occupancy(s);
        h ^= zobrist_castling[get_castling_rights(s)];
        s.hash = h;
        return;
    }

    if (move.flag == MOVE_QUEEN_CASTLE) {
        if (color == WHITE) {
            s.pieces[WHITE][KING] &= ~(1ULL << 4);  s.pieces[WHITE][KING] |=  (1ULL << 2);
            s.pieces[WHITE][ROOK] &= ~(1ULL << 0);  s.pieces[WHITE][ROOK] |=  (1ULL << 3);
            h ^= zobrist_pieces[WHITE][KING][4] ^ zobrist_pieces[WHITE][KING][2];
            h ^= zobrist_pieces[WHITE][ROOK][0] ^ zobrist_pieces[WHITE][ROOK][3];
        } else {
            s.pieces[BLACK][KING] &= ~(1ULL << 60); s.pieces[BLACK][KING] |=  (1ULL << 58);
            s.pieces[BLACK][ROOK] &= ~(1ULL << 56); s.pieces[BLACK][ROOK] |=  (1ULL << 59);
            h ^= zobrist_pieces[BLACK][KING][60] ^ zobrist_pieces[BLACK][KING][58];
            h ^= zobrist_pieces[BLACK][ROOK][56] ^ zobrist_pieces[BLACK][ROOK][59];
        }
        clear_castling_for_side(s, color);
        clear_ep(s);
        squash_occupancy(s);
        h ^= zobrist_castling[get_castling_rights(s)];
        s.hash = h;
        return;
    }

    s.pieces[color][piece] &= ~(1ULL << from);
    h ^= zobrist_pieces[color][piece][from];

    for (int p = 0; p < 6; ++p) {
        if ((s.pieces[enemy][p] >> to) & 1ULL) {
            s.pieces[enemy][p] &= ~(1ULL << to);
            h ^= zobrist_pieces[enemy][p][to];
            break;
        }
    }

    if (to == 0)  s.metadata &= ~(1ULL << 2);
    if (to == 7)  s.metadata &= ~(1ULL << 1);
    if (to == 56) s.metadata &= ~(1ULL << 4);
    if (to == 63) s.metadata &= ~(1ULL << 3);

    if (move.flag == MOVE_EN_PASSANT) {
        int captured_sq = (color == WHITE) ? (to - 8) : (to + 8);
        s.pieces[enemy][PAWN] &= ~(1ULL << captured_sq);
        h ^= zobrist_pieces[enemy][PAWN][captured_sq];
    }

    if (move.flag >= MOVE_PROMOTE_KNIGHT) {
        int promo = QUEEN;
        if (move.flag == MOVE_PROMOTE_KNIGHT) promo = KNIGHT;
        else if (move.flag == MOVE_PROMOTE_BISHOP) promo = BISHOP;
        else if (move.flag == MOVE_PROMOTE_ROOK) promo = ROOK;
        s.pieces[color][promo] |= (1ULL << to);
        h ^= zobrist_pieces[color][promo][to];
    } else {
        s.pieces[color][piece] |= (1ULL << to);
        h ^= zobrist_pieces[color][piece][to];
    }

    if (piece == KING) clear_castling_for_side(s, color);
    if (piece == ROOK) {
        if (color == WHITE) {
            if (from == 0) s.metadata &= ~(1ULL << 2);
            if (from == 7) s.metadata &= ~(1ULL << 1);
        } else {
            if (from == 56) s.metadata &= ~(1ULL << 4);
            if (from == 63) s.metadata &= ~(1ULL << 3);
        }
    }

    clear_ep(s);
    if (move.flag == MOVE_DOUBLE_PAWN_PUSH) set_ep(s, (from + to) / 2);

    h ^= zobrist_castling[get_castling_rights(s)];
    if (is_ep_valid(s)) h ^= zobrist_ep[get_ep_square(s) & 7];
    s.hash = h;
    squash_occupancy(s);
}

UndoState Simulator::make_move_in_place(GameState& s, const Move& move) const {
    UndoState u;
    u.prev_metadata = s.metadata;
    u.prev_hash = s.hash;
    u.captured_piece = -1;
    u.captured_sq = move.to;

    int color = (s.metadata & 1ULL) ? BLACK : WHITE;
    int enemy = color ^ 1;

    if (move.flag == MOVE_EN_PASSANT) {
        u.captured_piece = PAWN;
        u.captured_sq = static_cast<uint8_t>((color == WHITE) ? (move.to - 8) : (move.to + 8));
    } else if (move.flag != MOVE_KING_CASTLE && move.flag != MOVE_QUEEN_CASTLE) {
        for (int p = 0; p < 6; ++p) {
            if ((s.pieces[enemy][p] >> move.to) & 1ULL) {
                u.captured_piece = static_cast<int8_t>(p);
                break;
            }
        }
    }

    apply_move(s, move);
    s.metadata ^= 1ULL;
    s.hash ^= zobrist_turn;
    return u;
}

void Simulator::unmake_move_in_place(GameState& s, const Move& move, const UndoState& undo) const {
    s.metadata = undo.prev_metadata;
    s.hash = undo.prev_hash;

    int color = (s.metadata & 1ULL) ? BLACK : WHITE;
    int enemy = color ^ 1;

    if (move.flag == MOVE_KING_CASTLE) {
        if (color == WHITE) {
            s.pieces[WHITE][KING] &= ~(1ULL << 6);  s.pieces[WHITE][KING] |= (1ULL << 4);
            s.pieces[WHITE][ROOK] &= ~(1ULL << 5);  s.pieces[WHITE][ROOK] |= (1ULL << 7);
        } else {
            s.pieces[BLACK][KING] &= ~(1ULL << 62); s.pieces[BLACK][KING] |= (1ULL << 60);
            s.pieces[BLACK][ROOK] &= ~(1ULL << 61); s.pieces[BLACK][ROOK] |= (1ULL << 63);
        }
        squash_occupancy(s);
        return;
    }

    if (move.flag == MOVE_QUEEN_CASTLE) {
        if (color == WHITE) {
            s.pieces[WHITE][KING] &= ~(1ULL << 2);  s.pieces[WHITE][KING] |= (1ULL << 4);
            s.pieces[WHITE][ROOK] &= ~(1ULL << 3);  s.pieces[WHITE][ROOK] |= (1ULL << 0);
        } else {
            s.pieces[BLACK][KING] &= ~(1ULL << 58); s.pieces[BLACK][KING] |= (1ULL << 60);
            s.pieces[BLACK][ROOK] &= ~(1ULL << 59); s.pieces[BLACK][ROOK] |= (1ULL << 56);
        }
        squash_occupancy(s);
        return;
    }

    if (move.flag >= MOVE_PROMOTE_KNIGHT) {
        int promo = QUEEN;
        if (move.flag == MOVE_PROMOTE_KNIGHT) promo = KNIGHT;
        else if (move.flag == MOVE_PROMOTE_BISHOP) promo = BISHOP;
        else if (move.flag == MOVE_PROMOTE_ROOK) promo = ROOK;
        s.pieces[color][promo] &= ~(1ULL << move.to);
    } else {
        s.pieces[color][move.piece] &= ~(1ULL << move.to);
    }

    s.pieces[color][move.piece] |= (1ULL << move.from);

    if (undo.captured_piece >= 0) {
        s.pieces[enemy][undo.captured_piece] |= (1ULL << undo.captured_sq);
    }

    squash_occupancy(s);
}

bool Simulator::attempt_move(GameState& s, const Move& move) const {
    apply_move(s, move);
    s.metadata ^= 1ULL;
    s.hash ^= zobrist_turn;
    return true;
}

void Simulator::pass_turn(GameState& s) const {
    std::lock_guard<std::mutex> guard(deduction_mutex);
    s.metadata ^= 1ULL;
    s.hash = compute_hash(s);
    hash_history.push_back(s.hash);
}

bool Simulator::is_threefold_repetition() const {
    std::lock_guard<std::mutex> guard(deduction_mutex);
    if (hash_history.size() < 5) return false;
    uint64_t current = hash_history.back();
    int count = 0;
    for (uint64_t h : hash_history) {
        if (h == current) {
            if (++count >= 3) return true;
        }
    }
    return false;
}

bool Simulator::execute_authoritative_move(GameState& s, const Move& move, int ply_count) {
    int moving_color = static_cast<int>(s.metadata & 1ULL);
    int victim_color = moving_color ^ 1;
    uint64_t victim_vis_before = get_visibility_mask(s, victim_color);

    int victim_piece = -1;
    for (int p = 0; p < 6; ++p) {
        if ((s.pieces[victim_color][p] >> move.to) & 1ULL) {
            victim_piece = p;
            break;
        }
    }
    if (move.flag == MOVE_EN_PASSANT) victim_piece = PAWN;

    apply_move(s, move);
    s.metadata ^= 1ULL;
    s.hash ^= zobrist_turn;

    std::lock_guard<std::mutex> guard(deduction_mutex);
    hash_history.push_back(s.hash);

    deductions.recent_capture_squares[victim_color] &= ~(1ULL << move.to);
    deductions.candidate_attacker_origins[victim_color] &= ~(1ULL << move.to);
    deductions.infiltrating_piece_mask[victim_color] &= ~(1ULL << move.to);

    if (victim_piece != -1) {
        record_piece_captured(move.to, victim_piece, victim_color);
        deductions.recent_capture_squares[moving_color] |= (1ULL << move.to);

        uint64_t victim_known_occ = (s.white_occ | s.black_occ) & victim_vis_before;
        uint64_t observable_attackers = 0ULL;
        observable_attackers |= knight_attacks[move.to];
        observable_attackers |= get_bishop_vision(move.to, victim_known_occ);
        observable_attackers |= get_rook_vision(move.to, victim_known_occ);
        observable_attackers |= pawn_attacks[victim_color][move.to];
        deductions.candidate_attacker_origins[moving_color] |= observable_attackers;
    }

    return is_king_captured(s, victim_color);
}

int Simulator::generate_pseudo_moves(const GameState& s, int color, Move* out) const {
    Move* list = out;
    uint64_t friendly = (color == WHITE) ? s.white_occ : s.black_occ;
    uint64_t enemy    = (color == WHITE) ? s.black_occ : s.white_occ;
    uint64_t total_occ = s.white_occ | s.black_occ;

    for (int piece = KNIGHT; piece <= KING; ++piece) {
        uint64_t bb = s.pieces[color][piece];
        while (bb) {
            int from = __builtin_ctzll(bb);
            uint64_t attacks = 0ULL;
            switch (piece) {
                case KNIGHT: attacks = knight_attacks[from]; break;
                case BISHOP: attacks = get_bishop_vision(from, total_occ); break;
                case ROOK:   attacks = get_rook_vision(from, total_occ); break;
                case QUEEN:  attacks = get_queen_vision(from, total_occ); break;
                case KING:
                    attacks = king_attacks[from];
                    if (color == WHITE && from == 4) {
                        uint64_t rights = get_castling_rights(s);
                        if ((rights & 1) && !(total_occ & ((1ULL << 5) | (1ULL << 6)))) {
                            *list++ = {4, 6, KING, MOVE_KING_CASTLE};
                        }
                        if ((rights & 2) && !(total_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)))) {
                            *list++ = {4, 2, KING, MOVE_QUEEN_CASTLE};
                        }
                    }
                    if (color == BLACK && from == 60) {
                        uint64_t rights = get_castling_rights(s);
                        if ((rights & (1 << 2)) && !(total_occ & ((1ULL << 61) | (1ULL << 62)))) {
                            *list++ = {60, 62, KING, MOVE_KING_CASTLE};
                        }
                        if ((rights & (1 << 3)) && !(total_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59)))) {
                            *list++ = {60, 58, KING, MOVE_QUEEN_CASTLE};
                        }
                    }
                    break;
            }
            attacks &= ~friendly;
            while (attacks) {
                int to = __builtin_ctzll(attacks);
                uint8_t flag = (enemy & (1ULL << to)) ? MOVE_CAPTURE : MOVE_QUIET;
                *list++ = {(uint8_t)from, (uint8_t)to, (uint8_t)piece, flag};
                attacks &= attacks - 1;
            }
            bb &= bb - 1;
        }
    }

    uint64_t pawns = s.pieces[color][PAWN];
    while (pawns) {
        int from = __builtin_ctzll(pawns);
        uint64_t moves = 0ULL;
        if (color == WHITE) {
            int push = from + 8;
            if (push < 64 && !(total_occ & (1ULL << push))) moves |= (1ULL << push);
            if (((1ULL << from) & RANK_2) && !(total_occ & (1ULL << push)) && !(total_occ & (1ULL << (from + 16)))) moves |= (1ULL << (from + 16));
            moves |= pawn_attacks[WHITE][from] & enemy;
        } else {
            int push = from - 8;
            if (push >= 0 && !(total_occ & (1ULL << push))) moves |= (1ULL << push);
            if (((1ULL << from) & RANK_7) && !(total_occ & (1ULL << push)) && !(total_occ & (1ULL << (from - 16)))) moves |= (1ULL << (from - 16));
            moves |= pawn_attacks[BLACK][from] & enemy;
        }

        while (moves) {
            int to = __builtin_ctzll(moves);
            uint8_t flag = (enemy & (1ULL << to)) ? MOVE_CAPTURE : MOVE_QUIET;
            if ((color == WHITE && to >= 56) || (color == BLACK && to <= 7)) {
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_KNIGHT};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_BISHOP};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_ROOK};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_QUEEN};
            } else {
                if (color == WHITE && (to - from == 16))      flag = MOVE_DOUBLE_PAWN_PUSH;
                else if (color == BLACK && (from - to == 16)) flag = MOVE_DOUBLE_PAWN_PUSH;
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, flag};
            }
            moves &= moves - 1;
        }
        int ep_sq = get_ep_square(s);
        if (is_ep_valid(s) && ep_sq >= 0) {
            if (pawn_attacks[color][from] & (1ULL << ep_sq)) *list++ = {(uint8_t)from, (uint8_t)ep_sq, PAWN, MOVE_EN_PASSANT};
        }
        pawns &= pawns - 1;
    }
    return (int)(list - out);
}

int Simulator::generate_pseudo_captures(const GameState& s, int color, Move* out) const {
    Move* list = out;
    uint64_t enemy = (color == WHITE) ? s.black_occ : s.white_occ;
    uint64_t total_occ = s.white_occ | s.black_occ;

    for (int piece = KNIGHT; piece <= KING; ++piece) {
        uint64_t bb = s.pieces[color][piece];
        while (bb) {
            int from = __builtin_ctzll(bb);
            uint64_t attacks = 0ULL;
            switch (piece) {
                case KNIGHT: attacks = knight_attacks[from]; break;
                case BISHOP: attacks = get_bishop_vision(from, total_occ); break;
                case ROOK:   attacks = get_rook_vision(from, total_occ); break;
                case QUEEN:  attacks = get_queen_vision(from, total_occ); break;
                case KING:   attacks = king_attacks[from]; break;
            }
            attacks &= enemy;
            while (attacks) {
                int to = __builtin_ctzll(attacks);
                *list++ = {(uint8_t)from, (uint8_t)to, (uint8_t)piece, MOVE_CAPTURE};
                attacks &= attacks - 1;
            }
            bb &= bb - 1;
        }
    }

    uint64_t pawns = s.pieces[color][PAWN];
    while (pawns) {
        int from = __builtin_ctzll(pawns);
        uint64_t cap_moves = pawn_attacks[color][from] & enemy;
        while (cap_moves) {
            int to = __builtin_ctzll(cap_moves);
            if ((color == WHITE && to >= 56) || (color == BLACK && to <= 7)) {
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_KNIGHT};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_BISHOP};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_ROOK};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_QUEEN};
            } else {
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_CAPTURE};
            }
            cap_moves &= cap_moves - 1;
        }

        int push = (color == WHITE) ? from + 8 : from - 8;
        if (((color == WHITE && from >= 48) || (color == BLACK && from <= 15)) && push >= 0 && push < 64) {
            if (!(total_occ & (1ULL << push))) {
                *list++ = {(uint8_t)from, (uint8_t)push, PAWN, MOVE_PROMOTE_KNIGHT};
                *list++ = {(uint8_t)from, (uint8_t)push, PAWN, MOVE_PROMOTE_BISHOP};
                *list++ = {(uint8_t)from, (uint8_t)push, PAWN, MOVE_PROMOTE_ROOK};
                *list++ = {(uint8_t)from, (uint8_t)push, PAWN, MOVE_PROMOTE_QUEEN};
            }
        }

        int ep_sq = get_ep_square(s);
        if (is_ep_valid(s) && ep_sq >= 0) {
            if (pawn_attacks[color][from] & (1ULL << ep_sq)) {
                *list++ = {(uint8_t)from, (uint8_t)ep_sq, PAWN, MOVE_EN_PASSANT};
            }
        }
        pawns &= pawns - 1;
    }
    return (int)(list - out);
}

int Simulator::generate_moves_for_square(const GameState& s, int color, int from, Move* out) const {
    Move* list = out;
    uint64_t friendly = (color == WHITE) ? s.white_occ : s.black_occ;
    uint64_t enemy    = (color == WHITE) ? s.black_occ : s.white_occ;
    uint64_t total_occ = s.white_occ | s.black_occ;

    int active_piece = -1;
    for (int p = 0; p < 6; ++p) {
        if ((s.pieces[color][p] >> from) & 1ULL) { active_piece = p; break; }
    }
    if (active_piece == -1) return 0;

    if (active_piece == PAWN) {
        uint64_t moves = 0ULL;
        if (color == WHITE) {
            int push = from + 8;
            if (push < 64 && !(total_occ & (1ULL << push))) moves |= (1ULL << push);
            if (((1ULL << from) & RANK_2) && !(total_occ & (1ULL << push)) && !(total_occ & (1ULL << (from + 16)))) moves |= (1ULL << (from + 16));
            moves |= pawn_attacks[WHITE][from] & enemy;
        } else {
            int push = from - 8;
            if (push >= 0 && !(total_occ & (1ULL << push))) moves |= (1ULL << push);
            if (((1ULL << from) & RANK_7) && !(total_occ & (1ULL << push)) && !(total_occ & (1ULL << (from - 16)))) moves |= (1ULL << (from - 16));
            moves |= pawn_attacks[BLACK][from] & enemy;
        }

        while (moves) {
            int to = __builtin_ctzll(moves);
            uint8_t flag = (enemy & (1ULL << to)) ? MOVE_CAPTURE : MOVE_QUIET;
            if ((color == WHITE && to >= 56) || (color == BLACK && to <= 7)) {
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_KNIGHT};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_BISHOP};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_ROOK};
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, MOVE_PROMOTE_QUEEN};
            } else {
                if (color == WHITE && (to - from == 16))      flag = MOVE_DOUBLE_PAWN_PUSH;
                else if (color == BLACK && (from - to == 16)) flag = MOVE_DOUBLE_PAWN_PUSH;
                *list++ = {(uint8_t)from, (uint8_t)to, PAWN, flag};
            }
            moves &= moves - 1;
        }
        int ep_sq = get_ep_square(s);
        if (is_ep_valid(s) && ep_sq >= 0) {
            if (pawn_attacks[color][from] & (1ULL << ep_sq)) *list++ = {(uint8_t)from, (uint8_t)ep_sq, PAWN, MOVE_EN_PASSANT};
        }
        return (int)(list - out);
    }

    uint64_t attacks = 0ULL;
    switch (active_piece) {
        case KNIGHT: attacks = knight_attacks[from]; break;
        case BISHOP: attacks = get_bishop_vision(from, total_occ); break;
        case ROOK:   attacks = get_rook_vision(from, total_occ); break;
        case QUEEN:  attacks = get_queen_vision(from, total_occ); break;
        case KING:
            attacks = king_attacks[from];
            if (color == WHITE && from == 4) {
                uint64_t rights = get_castling_rights(s);
                if ((rights & 1) && !(total_occ & ((1ULL << 5) | (1ULL << 6)))) {
                    *list++ = {4, 6, KING, MOVE_KING_CASTLE};
                }
                if ((rights & 2) && !(total_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)))) {
                    *list++ = {4, 2, KING, MOVE_QUEEN_CASTLE};
                }
            }
            if (color == BLACK && from == 60) {
                uint64_t rights = get_castling_rights(s);
                if ((rights & (1 << 2)) && !(total_occ & ((1ULL << 61) | (1ULL << 62)))) {
                    *list++ = {60, 62, KING, MOVE_KING_CASTLE};
                }
                if ((rights & (1 << 3)) && !(total_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59)))) {
                    *list++ = {60, 58, KING, MOVE_QUEEN_CASTLE};
                }
            }
            break;
    }
    attacks &= ~friendly;
    while (attacks) {
        int to = __builtin_ctzll(attacks);
        uint8_t flag = (enemy & (1ULL << to)) ? MOVE_CAPTURE : MOVE_QUIET;
        *list++ = {(uint8_t)from, (uint8_t)to, (uint8_t)active_piece, flag};
        attacks &= attacks - 1;
    }
    return (int)(list - out);
}

bool Simulator::is_square_attacked(const GameState& s, int sq, int attacker) const {
    if (s.pieces[attacker][PAWN] & pawn_attacks[attacker ^ 1][sq]) return true;
    if (s.pieces[attacker][KNIGHT] & knight_attacks[sq])           return true;
    if (s.pieces[attacker][KING] & king_attacks[sq])               return true;
    uint64_t occ = s.white_occ | s.black_occ;
    if (get_bishop_vision(sq, occ) & (s.pieces[attacker][BISHOP] | s.pieces[attacker][QUEEN])) return true;
    if (get_rook_vision(sq, occ) & (s.pieces[attacker][ROOK] | s.pieces[attacker][QUEEN])) return true;
    return false;
}

bool Simulator::is_in_check(const GameState& s, int color) const {
    uint64_t king = s.pieces[color][KING];
    if (!king) return false;
    return is_square_attacked(s, __builtin_ctzll(king), color ^ 1);
}

bool Simulator::is_king_captured(const GameState& s, int color) const {
    return s.pieces[color][KING] == 0ULL;
}

uint64_t Simulator::get_visibility_mask(const GameState& s, int color) const {
    return (color == WHITE) ? s.white_occ : s.black_occ;
}

uint64_t Simulator::get_attack_coverage(const GameState& s, int attacking_color) const {
    uint64_t attacks = 0ULL;
    uint64_t occ = s.white_occ | s.black_occ;
    uint64_t pawns = s.pieces[attacking_color][PAWN];
    while (pawns) {
        attacks |= pawn_attacks[attacking_color][__builtin_ctzll(pawns)];
        pawns &= pawns - 1;
    }
    uint64_t knights = s.pieces[attacking_color][KNIGHT];
    while (knights) {
        attacks |= knight_attacks[__builtin_ctzll(knights)];
        knights &= knights - 1;
    }
    uint64_t bishops = s.pieces[attacking_color][BISHOP] | s.pieces[attacking_color][QUEEN];
    while (bishops) {
        attacks |= get_bishop_vision(__builtin_ctzll(bishops), occ);
        bishops &= bishops - 1;
    }
    uint64_t rooks = s.pieces[attacking_color][ROOK] | s.pieces[attacking_color][QUEEN];
    while (rooks) {
        attacks |= get_rook_vision(__builtin_ctzll(rooks), occ);
        rooks &= rooks - 1;
    }
    uint64_t king = s.pieces[attacking_color][KING];
    if (king) attacks |= king_attacks[__builtin_ctzll(king)];
    return attacks;
}

int Simulator::count_king_escapes(const GameState& s, int king_color) const {
    uint64_t king = s.pieces[king_color][KING];
    if (!king) return 0;
    int k_sq = __builtin_ctzll(king);
    uint64_t my_occ = (king_color == WHITE) ? s.white_occ : s.black_occ;
    uint64_t legal_destinations = king_attacks[k_sq] & ~my_occ;
    uint64_t enemy_coverage = get_attack_coverage(s, king_color ^ 1);
    return __builtin_popcountll(legal_destinations & ~enemy_coverage);
}

void Simulator::register_observation_history(const GameState& s, uint64_t visible_mask, int ply_count) const {
    std::lock_guard<std::mutex> guard(deduction_mutex);
    ObservationEvent ev;
    ev.visible_mask = visible_mask;
    ev.white_occ = s.white_occ & visible_mask;
    ev.black_occ = s.black_occ & visible_mask;
    ev.known_empty = visible_mask & ~(s.white_occ | s.black_occ);
    ev.ply = ply_count;
    ev.observer_color = (s.metadata & 1ULL) ? BLACK : WHITE;
    robust_belief.ledger.push_back(ev);
    while ((int)robust_belief.ledger.size() > config.belief_ledger_limit) robust_belief.ledger.pop_front();
    robust_belief.last_visible[ev.observer_color] = visible_mask;
    robust_belief.last_consistent_ply = ply_count;

    for (int sq = 0; sq < 64; ++sq) {
        if ((visible_mask >> sq) & 1ULL) {
            deductions.last_cleared_ply[sq] = ply_count;
            deductions.persistent_cleared_mask |= (1ULL << sq);

            for (int c = 0; c < 2; ++c) {
                for (int p = 0; p < 6; ++p) {
                    if ((s.pieces[c][p] >> sq) & 1ULL) {
                        int best_idx = 0;
                        int min_dist = 999;
                        int max_instances = (p == PAWN) ? 8 : ((p == QUEEN || p == KING) ? 1 : 2);

                        for (int i = 0; i < max_instances; ++i) {
                            if (deductions.tracked_pieces[c][p][i].is_alive) {
                                int dist = king_dist[deductions.tracked_pieces[c][p][i].last_known_sq][sq];
                                if (dist < min_dist) {
                                    min_dist = dist;
                                    best_idx = i;
                                }
                            }
                        }
                        deductions.tracked_pieces[c][p][best_idx].last_known_sq = sq;
                        deductions.tracked_pieces[c][p][best_idx].last_seen_ply = ply_count;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluation (Tapered PeSTO + Asymmetric Visibility + Configurable Quiescence)
// ---------------------------------------------------------------------------

int Simulator::evaluate_positional(const GameState& s, int color, int ply_count) const {
    int opp = color ^ 1;
    if (s.pieces[opp][KING] == 0ULL) return 100000;
    if (s.pieces[color][KING] == 0ULL) return -100000;

    int score = 0;
    int mg_pst = 0;
    int eg_pst = 0;
    int phase = 0;

    for (int p = 0; p < 6; ++p) {
        uint64_t my_bb = s.pieces[color][p];
        uint64_t opp_bb = s.pieces[opp][p];
        int my_cnt = __builtin_popcountll(my_bb);
        int opp_cnt = __builtin_popcountll(opp_bb);

        if (p < 5) {
            score += (my_cnt - opp_cnt) * config.mat_vals[p];
            phase += (my_cnt + opp_cnt) * PHASE_WEIGHTS[p];
        }

        while (my_bb) {
            int sq = __builtin_ctzll(my_bb);
            int table_sq = (color == WHITE) ? sq : (sq ^ 56);
            mg_pst += PESTO_MG[p][table_sq];
            eg_pst += PESTO_EG[p][table_sq];
            my_bb &= my_bb - 1;
        }
        while (opp_bb) {
            int sq = __builtin_ctzll(opp_bb);
            int table_sq = (opp == WHITE) ? sq : (sq ^ 56);
            mg_pst -= PESTO_MG[p][table_sq];
            eg_pst -= PESTO_EG[p][table_sq];
            opp_bb &= opp_bb - 1;
        }
    }

    int clamped_phase = std::min(24, phase);
    score += (mg_pst * clamped_phase + eg_pst * (24 - clamped_phase)) / 24;

    uint64_t my_attacks = get_attack_coverage(s, color);
    uint64_t opp_attacks = get_attack_coverage(s, opp);
    score += (__builtin_popcountll(my_attacks) - __builtin_popcountll(opp_attacks)) * 12;

    auto evaluate_king_safety = [&](int eval_color) {
        int safety_score = 0;
        int k_sq = __builtin_ctzll(s.pieces[eval_color][KING]);
        int kf = k_sq & 7;
        int actual_kr = k_sq >> 3;
        int norm_kr = (eval_color == WHITE) ? actual_kr : (7 - actual_kr);

        bool in_center = (kf >= 3 && kf <= 4);
        if (norm_kr > 0) in_center = true;

        if (in_center && ply_count > 4) {
            safety_score -= config.center_king_penalty * (norm_kr + 1);
        } else if (norm_kr == 0 && (kf <= 2 || kf >= 6)) {
            safety_score += config.castling_incentive;

            uint64_t file_mask = 0x0101010101010101ULL << kf;
            if (kf > 0) file_mask |= (0x0101010101010101ULL << (kf - 1));
            if (kf < 7) file_mask |= (0x0101010101010101ULL << (kf + 1));

            uint64_t forward_mask = (eval_color == WHITE) ? ~((1ULL << ((actual_kr + 1) * 8)) - 1)
                                                          : ((1ULL << (actual_kr * 8)) - 1);

            int shield_pawns = __builtin_popcountll(s.pieces[eval_color][PAWN] & file_mask & forward_mask);
            if (shield_pawns < 3) {
                safety_score -= config.missing_shield_penalty * (3 - shield_pawns);
            }

            if (__builtin_popcountll((s.pieces[WHITE][PAWN] | s.pieces[BLACK][PAWN]) & (0x0101010101010101ULL << kf)) == 0) {
                safety_score -= config.open_file_king_penalty;
            }
        }

        uint64_t rights = get_castling_rights(s);
        bool can_ks = (eval_color == WHITE) ? (rights & 1) : (rights & 4);
        bool can_qs = (eval_color == WHITE) ? (rights & 2) : (rights & 8);
        if (!can_ks && !can_qs && in_center) {
            safety_score -= (config.castling_incentive / 2);
        }

        return safety_score;
    };

    score += evaluate_king_safety(color);
    score -= evaluate_king_safety(opp);

    uint64_t my_pawns = s.pieces[color][PAWN];
    while (my_pawns) {
        int sq = __builtin_ctzll(my_pawns);
        int r = (color == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
        score += config.pawn_rank_bonus[r];
        my_pawns &= my_pawns - 1;
    }

    uint64_t opp_pawns = s.pieces[opp][PAWN];
    while (opp_pawns) {
        int sq = __builtin_ctzll(opp_pawns);
        int r = (opp == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
        if (r >= 4) {
            score -= config.pawn_rank_bonus[r] * 2;
            if (r == 6) score -= 1500;
        } else {
            score -= (config.pawn_rank_bonus[r] / 2);
        }
        opp_pawns &= opp_pawns - 1;
    }

    return score;
}

int Simulator::evaluate_state(const GameState& s, int color, int ply_count) const {
    return evaluate_state_vis(s, color, ply_count, ~0ULL);
}

int Simulator::evaluate_state_vis(const GameState& s, int color, int ply_count, uint64_t opp_visible_mask) const {
    int score = evaluate_positional(s, color, ply_count);
    if (std::abs(score) >= 100000) return score;

    const int opp = color ^ 1;
    const uint64_t occ      = s.white_occ | s.black_occ;
    const uint64_t my_occ   = (color == WHITE) ? s.white_occ : s.black_occ;
    const uint64_t opp_occ  = (color == WHITE) ? s.black_occ : s.white_occ;
    const uint64_t my_cov   = get_attack_coverage(s, color);
    const uint64_t opp_cov  = get_attack_coverage(s, opp);
    const uint64_t opp_seen = (opp_visible_mask == 0ULL) ? (opp_cov | opp_occ) : opp_visible_mask;

    int term = 0;

    constexpr int heavy_pieces[2] = {ROOK, QUEEN};
    for (int hp : heavy_pieces) {
        uint64_t bb = s.pieces[color][hp];
        while (bb) {
            int sq = __builtin_ctzll(bb);
            uint64_t bit = 1ULL << sq;
            bb &= bb - 1;
            if ((opp_cov & bit) && (opp_seen & bit) && !(my_cov & bit)) {
                term -= config.exposure_penalty * (hp == QUEEN ? 2 : 1);
            }
        }
    }

    auto piece_attacks = [&](int p, int sq) -> uint64_t {
        switch (p) {
            case KNIGHT: return knight_attacks[sq];
            case BISHOP: return get_bishop_vision(sq, occ);
            case ROOK:   return get_rook_vision(sq, occ);
            case QUEEN:  return get_queen_vision(sq, occ);
            default:     return 0ULL;
        }
    };

    const uint64_t undefended_enemy = opp_occ & ~opp_cov;
    for (int p = KNIGHT; p <= QUEEN; ++p) {
        uint64_t bb = s.pieces[color][p];
        while (bb) {
            int from = __builtin_ctzll(bb);
            bb &= bb - 1;
            const uint64_t from_bit = 1ULL << from;
            if ((opp_seen | opp_cov) & from_bit) continue;

            uint64_t targets = piece_attacks(p, from) & undefended_enemy & ~my_occ;
            if (!targets) continue;
            int weight = 2 * __builtin_popcountll(targets & s.pieces[opp][QUEEN])
                       + __builtin_popcountll(targets & s.pieces[opp][ROOK])
                       + __builtin_popcountll(targets & (s.pieces[opp][BISHOP] | s.pieces[opp][KNIGHT]));
            term += weight * config.hidden_attack_bonus;
        }
    }

    return score + term;
}

bool Simulator::move_exposes_heavy(const GameState& after, const Move& m, int color) const {
    if (m.piece != ROOK && m.piece != QUEEN) return false;
    const int opp = color ^ 1;
    return is_square_attacked(after, m.to, opp) && !is_square_attacked(after, m.to, color);
}

int Simulator::quiescence_eval(GameState& s, int root_color, int ply_count, int q_depth, int alpha, int beta) const {
    int side = static_cast<int>(s.metadata & 1ULL);
    int enemy = side ^ 1;
    int max_q = std::max(1, config.quiescence_depth);

    if (is_king_captured(s, enemy)) return 100000 - (max_q - q_depth);
    if (is_king_captured(s, side))  return -100000 + (max_q - q_depth);

    int stand_pat = evaluate_state_vis(s, side, ply_count, 0ULL);
    if (q_depth <= 0) return stand_pat;

    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    if (stand_pat + config.quiescence_delta_margin < alpha) return alpha;

    Move caps[MAX_MOVES];
    int cap_cnt = generate_pseudo_captures(s, side, caps);
    if (cap_cnt == 0) return stand_pat;

    int cap_scores[MAX_MOVES];
    for (int i = 0; i < cap_cnt; ++i) {
        int victim_val = 100;
        for (int p = 0; p < 6; ++p) {
            if ((s.pieces[enemy][p] >> caps[i].to) & 1ULL) {
                victim_val = (p == KING) ? 10000 : config.mat_vals[p];
                break;
            }
        }
        int attacker_val = (caps[i].piece == KING) ? 1000 : config.mat_vals[caps[i].piece];
        cap_scores[i] = victim_val * 10 - attacker_val;
    }

    for (int i = 0; i < cap_cnt; ++i) {
        int best_idx = i;
        for (int j = i + 1; j < cap_cnt; ++j) {
            if (cap_scores[j] > cap_scores[best_idx]) best_idx = j;
        }
        if (best_idx != i) {
            std::swap(caps[i], caps[best_idx]);
            std::swap(cap_scores[i], cap_scores[best_idx]);
        }

        UndoState undo = make_move_in_place(s, caps[i]);
        int score = -quiescence_eval(s, root_color, ply_count + 1, q_depth - 1, -beta, -alpha);
        unmake_move_in_place(s, caps[i], undo);

        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    return alpha;
}

// ---------------------------------------------------------------------------
// Auxiliary Particle Filtering, Multi-Ply Ledger Validation & Belief Diffusion
// ---------------------------------------------------------------------------

size_t Simulator::compute_dynamic_bank_size(const GameState& obs, int observer_color, uint64_t visible_mask) const {
    int enemy_color = observer_color ^ 1;
    int dark_tiles = 64 - __builtin_popcountll(visible_mask);
    int hidden_enemy = 0;
    for (int p = 0; p < 6; ++p) {
        int vis_cnt = __builtin_popcountll(obs.pieces[enemy_color][p] & visible_mask);
        int tracked_alive = 0;
        int max_inst = (p == PAWN) ? 8 : ((p == QUEEN || p == KING) ? 1 : 2);
        for (int i = 0; i < max_inst; ++i) {
            if (deductions.tracked_pieces[enemy_color][p][i].is_alive) tracked_alive++;
        }
        hidden_enemy += std::max(0, std::max(tracked_alive, vis_cnt) - vis_cnt);
    }

    int uncertainty_score = dark_tiles * std::max(1, hidden_enemy);
    if (uncertainty_score >= 300) return static_cast<size_t>(std::max(16, config.sir_bank_max));
    if (uncertainty_score >= 120) return static_cast<size_t>(std::max(16, config.sir_bank_mid));
    return static_cast<size_t>(std::max(16, config.sir_bank_min));
}

bool Simulator::belief_state_valid(const GameState& candidate, int observer_color,
                                   uint64_t visible_mask) const {
    if (observer_color != WHITE && observer_color != BLACK) return false;
    if (candidate.white_occ != 0ULL || candidate.black_occ != 0ULL) {
        uint64_t white = 0ULL, black = 0ULL;
        for (int p = 0; p < 6; ++p) {
            white |= candidate.pieces[WHITE][p];
            black |= candidate.pieces[BLACK][p];
        }
        if ((white & black) != 0ULL) return false;
        if (candidate.white_occ != white || candidate.black_occ != black) return false;
    }

    if (__builtin_popcountll(candidate.pieces[WHITE][KING]) != 1 ||
        __builtin_popcountll(candidate.pieces[BLACK][KING]) != 1) return false;

    if ((candidate.pieces[WHITE][PAWN] | candidate.pieces[BLACK][PAWN]) & (RANK_1 | RANK_8)) return false;

    for (int c = 0; c < 2; ++c) {
        uint64_t seen = 0ULL;
        for (int p = 0; p < 6; ++p) {
            if (seen & candidate.pieces[c][p]) return false;
            seen |= candidate.pieces[c][p];
        }
    }

    int checked = 0;
    for (auto it = robust_belief.ledger.rbegin(); it != robust_belief.ledger.rend() && checked < 6; ++it) {
        if (it->observer_color != observer_color) continue;
        if (checked == 0) {
            uint64_t obs_friendly = (observer_color == WHITE) ? it->white_occ : it->black_occ;
            uint64_t cand_friendly = (observer_color == WHITE) ? candidate.white_occ : candidate.black_occ;
            if (cand_friendly != obs_friendly) return false;
        }
        uint64_t mask = visible_mask & it->visible_mask;
        if (!mask) continue;
        if (checked == 0) {
            if ((candidate.white_occ & mask) != (it->white_occ & mask)) return false;
            if ((candidate.black_occ & mask) != (it->black_occ & mask)) return false;
            if (((candidate.white_occ | candidate.black_occ) & it->known_empty & mask) != 0ULL) return false;
        }
        checked++;
    }
    return true;
}

uint64_t Simulator::retro_deduce_positions(int piece, int color, int from_sq,
                                           int elapsed_plies,
                                           uint64_t impossible_mask,
                                           uint64_t known_occ) const {
    if (piece < PAWN || piece > KING || color < WHITE || color > BLACK ||
        from_sq < 0 || from_sq >= 64 || elapsed_plies < 0) return 0ULL;

    elapsed_plies = std::min(elapsed_plies, 64);
    uint64_t allowed = ~impossible_mask;
    uint64_t result = 0ULL;

    for (int to = 0; to < 64; ++to) {
        if (!(allowed & (1ULL << to))) continue;
        if (is_kinematically_reachable(piece, from_sq, to, elapsed_plies, color, known_occ)) {
            result |= (1ULL << to);
        }
    }
    result &= allowed;
    return result;
}

double Simulator::expected_belief_reduction(const std::vector<GameState>& particles,
                                            int scout_sq, int color,
                                            uint64_t visible_mask) const {
    const size_t cap = static_cast<size_t>(std::max(2, config.scout_sample_cap));
    const size_t eval_n = std::min<size_t>(cap, particles.size());
    if (eval_n <= 1 || scout_sq < 0 || scout_sq >= 64 ||
        color < WHITE || color > BLACK) return 0.0;

    std::unordered_map<uint64_t, int> buckets;
    buckets.reserve(eval_n * 2);

    for (size_t idx = 0; idx < eval_n; ++idx) {
        const GameState& st = particles[idx];
        int piece = -1;
        for (int p = 0; p < 6; ++p) {
            if (st.pieces[color][p] & (1ULL << scout_sq)) { piece = p; break; }
        }
        if (piece < 0) continue;

        uint64_t vision = 1ULL << scout_sq;
        uint64_t occ = st.white_occ | st.black_occ;
        if (piece == BISHOP) vision |= get_bishop_vision(scout_sq, occ);
        else if (piece == ROOK) vision |= get_rook_vision(scout_sq, occ);
        else if (piece == QUEEN) vision |= get_queen_vision(scout_sq, occ);
        else if (piece == KNIGHT) vision |= knight_attacks[scout_sq];
        else if (piece == KING) vision |= king_attacks[scout_sq];
        else vision |= pawn_attacks[color][scout_sq];

        vision &= ~visible_mask;
        uint64_t enemy_occ = 0ULL;
        uint64_t typed = 0ULL;
        int enemy = color ^ 1;
        for (int p = 0; p < 6; ++p) {
            uint64_t bb = st.pieces[enemy][p] & vision;
            enemy_occ |= bb;
            typed ^= (bb * (0x9E3779B97F4A7C15ULL + uint64_t(p) * 0x100000001B3ULL));
        }
        uint64_t signature = typed ^ (enemy_occ * 0xD6E8FEB86659FD93ULL) ^ (vision * 0xA24BAED4963EE407ULL);
        buckets[signature]++;
    }

    if (buckets.empty()) return 0.0;
    const double n = static_cast<double>(eval_n);
    double expected_entropy = 0.0;
    for (const auto& kv : buckets) {
        double p = kv.second / n;
        expected_entropy -= p * std::log(std::max(p, 1e-12));
    }
    const double prior_entropy = std::log(n);
    if (prior_entropy <= 1e-12) return 0.0;
    return std::max(0.0, std::min(1.0, (prior_entropy - expected_entropy) / prior_entropy));
}

double Simulator::outcome_coupled_scout_utility(const std::vector<GameState>& particles,
                                                int scout_sq, int color,
                                                uint64_t visible_mask) const {
    const size_t cap = static_cast<size_t>(std::max(2, config.scout_sample_cap));
    const size_t eval_n = std::min<size_t>(cap, particles.size());
    if (eval_n <= 1 || scout_sq < 0 || scout_sq >= 64 ||
        color < WHITE || color > BLACK) return 0.0;

    int enemy = color ^ 1;
    struct BucketAgg {
        int count = 0;
        double sum_best_capture_val = 0.0;
        double sum_king_threat_val = 0.0;
    };
    std::unordered_map<uint64_t, BucketAgg> buckets;
    buckets.reserve(eval_n);

    uint64_t my_king_bb = particles[0].pieces[color][KING];
    int my_k_sq = my_king_bb ? __builtin_ctzll(my_king_bb) : (color == WHITE ? 4 : 60);

    for (size_t idx = 0; idx < eval_n; ++idx) {
        const GameState& st = particles[idx];
        int piece = -1;
        for (int p = 0; p < 6; ++p) {
            if (st.pieces[color][p] & (1ULL << scout_sq)) { piece = p; break; }
        }
        if (piece < 0) continue;

        uint64_t occ = st.white_occ | st.black_occ;
        uint64_t vision = 1ULL << scout_sq;
        if (piece == BISHOP) vision |= get_bishop_vision(scout_sq, occ);
        else if (piece == ROOK) vision |= get_rook_vision(scout_sq, occ);
        else if (piece == QUEEN) vision |= get_queen_vision(scout_sq, occ);
        else if (piece == KNIGHT) vision |= knight_attacks[scout_sq];
        else if (piece == KING) vision |= king_attacks[scout_sq];
        else vision |= pawn_attacks[color][scout_sq];

        uint64_t newly_seen = vision & ~visible_mask;
        uint64_t typed = 0ULL;
        double best_reveal_val = 0.0;
        double king_danger_val = 0.0;

        for (int p = 0; p < 6; ++p) {
            uint64_t bb = st.pieces[enemy][p] & newly_seen;
            typed ^= (bb * (0x9E3779B97F4A7C15ULL + uint64_t(p) * 0x100000001B3ULL));
            while (bb) {
                int esq = __builtin_ctzll(bb);
                bb &= bb - 1;
                double pval = (p == KING) ? 5000.0 : static_cast<double>(config.mat_vals[p]);
                if (vision & (1ULL << esq)) best_reveal_val = std::max(best_reveal_val, pval);
                if (king_dist[esq][my_k_sq] <= 3) king_danger_val += pval * 0.8;
            }
        }

        uint64_t sig = typed ^ (newly_seen * 0xA24BAED4963EE407ULL);
        auto& b = buckets[sig];
        b.count++;
        b.sum_best_capture_val += best_reveal_val;
        b.sum_king_threat_val += king_danger_val;
    }

    if (buckets.size() <= 1) return 0.0;

    const double n = static_cast<double>(eval_n);
    double global_mean = 0.0;
    for (const auto& kv : buckets) {
        double b_mean = (kv.second.sum_best_capture_val + kv.second.sum_king_threat_val) / kv.second.count;
        global_mean += (kv.second.count / n) * b_mean;
    }

    double divergence = 0.0;
    for (const auto& kv : buckets) {
        double p = kv.second.count / n;
        double b_mean = (kv.second.sum_best_capture_val + kv.second.sum_king_threat_val) / kv.second.count;
        divergence += p * std::abs(b_mean - global_mean);
    }

    return std::min(config.scout_divergence_cap, divergence);
}

double Simulator::score_prior_move(const GameState& s, const Move& m, int mover_color) const {
    constexpr uint64_t CENTER_MASK = (1ULL << 27) | (1ULL << 28) | (1ULL << 35) | (1ULL << 36);
    constexpr uint64_t EXT_CENTER_MASK = 0x00003C3C3C3C0000ULL;
    const uint64_t home_rank = (mover_color == WHITE) ? RANK_1 : RANK_8;
    const uint64_t ideal_knight_mask = (mover_color == WHITE)
        ? ((1ULL << 18) | (1ULL << 21) | (1ULL << 27) | (1ULL << 28) | (1ULL << 26) | (1ULL << 29))
        : ((1ULL << 42) | (1ULL << 45) | (1ULL << 35) | (1ULL << 36) | (1ULL << 34) | (1ULL << 37));
    const uint64_t secondary_knight_mask = (mover_color == WHITE)
        ? ((1ULL << 17) | (1ULL << 19) | (1ULL << 20) | (1ULL << 22) | (1ULL << 34) | (1ULL << 37))
        : ((1ULL << 26) | (1ULL << 29) | (1ULL << 41) | (1ULL << 43) | (1ULL << 44) | (1ULL << 46));
    const uint64_t rim_files = 0x8181818181818181ULL;

    double w = 1.0;
    uint64_t to_bit = 1ULL << m.to;
    uint64_t from_bit = 1ULL << m.from;

    if (m.flag == MOVE_CAPTURE || m.flag == MOVE_EN_PASSANT) w += 3.0;
    if (m.flag == MOVE_KING_CASTLE || m.flag == MOVE_QUEEN_CASTLE) w += 4.5;

    if (m.piece == KNIGHT) {
        if (from_bit & home_rank) w += 2.2;
        if (to_bit & ideal_knight_mask) w += 2.6;
        else if (to_bit & secondary_knight_mask) w += 1.8;
        if (to_bit & rim_files) w *= 0.65;
        if (to_bit & home_rank) w *= 0.45;
    } else if (m.piece == BISHOP) {
        if (from_bit & home_rank) w += 2.0;
        if (to_bit & EXT_CENTER_MASK) w += 1.8;
    } else if (m.piece == PAWN) {
        if (to_bit & CENTER_MASK) w += 2.2;
        else if (to_bit & EXT_CENTER_MASK) w += 1.4;
    } else if (m.piece == KING && m.flag != MOVE_KING_CASTLE && m.flag != MOVE_QUEEN_CASTLE) {
        w *= 0.35;
    }

    if (to_bit & CENTER_MASK) w += 1.2;
    return std::max(0.15, w);
}

std::vector<GameState> Simulator::sample_direct_unlocked(
    const GameState& obs, int observer_color, uint64_t visible_mask,
    int target_samples, int ply_count, uint64_t seed
) const {
    std::vector<GameState> samples;
    samples.reserve(target_samples);

    int enemy_color = observer_color ^ 1;
    uint64_t known_enemy_visible = 0ULL;
    for (int p = 0; p < 6; ++p) known_enemy_visible |= (obs.pieces[enemy_color][p] & visible_mask);

    uint64_t observer_perceived_occ = obs.pieces[observer_color][PAWN] | obs.pieces[observer_color][KNIGHT] |
                                      obs.pieces[observer_color][BISHOP] | obs.pieces[observer_color][ROOK] |
                                      obs.pieces[observer_color][QUEEN]  | obs.pieces[observer_color][KING] |
                                      known_enemy_visible;

    uint64_t true_negative_space = visible_mask & ~observer_perceived_occ;

    static const int T0_PIECES[2][6][8] = {
        {{8, 9, 10, 11, 12, 13, 14, 15},
        {1, 6, -1, -1, -1, -1, -1, -1},
        {2, 5, -1, -1, -1, -1, -1, -1},
        {0, 7, -1, -1, -1, -1, -1, -1},
        {3, -1, -1, -1, -1, -1, -1, -1},
        {4, -1, -1, -1, -1, -1, -1, -1}},

        {{48, 49, 50, 51, 52, 53, 54, 55},
        {57, 62, -1, -1, -1, -1, -1, -1},
        {58, 61, -1, -1, -1, -1, -1, -1},
        {56, 63, -1, -1, -1, -1, -1, -1},
        {59, -1, -1, -1, -1, -1, -1, -1},
        {60, -1, -1, -1, -1, -1, -1, -1}}
    };
    static const int PIECE_MAX[6] = {8, 2, 2, 2, 1, 1};

    const int total_enemy_moves = (enemy_color == WHITE) ? ((ply_count + 1) / 2) : (ply_count / 2);
    std::mt19937 rng(seed ^ (0x517CC1B727220A95ULL + obs.metadata * 6364136223846793005ULL + (uint64_t)ply_count * 2654435761ULL));

    const uint64_t immutable_friendly_occ = obs.pieces[observer_color][PAWN] | obs.pieces[observer_color][KNIGHT] |
                                            obs.pieces[observer_color][BISHOP] | obs.pieces[observer_color][ROOK] |
                                            obs.pieces[observer_color][QUEEN]  | obs.pieces[observer_color][KING];

    int alive_counts[6];
    for (int p = 0; p < 6; ++p) {
        int tracked_alive = 0;
        for (int inst = 0; inst < PIECE_MAX[p]; ++inst) {
            if (deductions.tracked_pieces[enemy_color][p][inst].is_alive) tracked_alive++;
        }
        int visible_cnt = __builtin_popcountll(obs.pieces[enemy_color][p] & visible_mask);
        alive_counts[p] = std::min(PIECE_MAX[p], std::max(tracked_alive, visible_cnt));
    }

    std::unordered_set<uint64_t> seen_hashes;
    seen_hashes.reserve(target_samples * 2);

    int attempts = 0;
    int duplicate_hits = 0;
    const int max_attempts = std::max(256, target_samples * config.belief_max_attempt_factor);
    const int max_duplicate_tolerance = std::max(64, target_samples * 4);

    while ((int)samples.size() < target_samples && attempts < max_attempts && duplicate_hits < max_duplicate_tolerance) {
        attempts++;
        GameState det{};
        det.metadata = obs.metadata;
        for (int p = 0; p < 6; ++p) det.pieces[observer_color][p] = obs.pieces[observer_color][p];

        for (int p = 0; p < 6; ++p) {
            int placed = 0;
            for (int inst = 0; inst < PIECE_MAX[p] && placed < alive_counts[p]; ++inst) {
                det.pieces[enemy_color][p] |= (1ULL << T0_PIECES[enemy_color][p][inst]);
                placed++;
            }
        }

        if (ply_count >= config.castle_sample_min_ply && !(obs.pieces[enemy_color][KING] & visible_mask)) {
            int roll = attempts % 10;
            int k_home = (enemy_color == WHITE) ? 4 : 60;
            if (roll < 5) {
                int k_dst = (enemy_color == WHITE) ? 6 : 62;
                int r_src = (enemy_color == WHITE) ? 7 : 63;
                int r_dst = (enemy_color == WHITE) ? 5 : 61;
                if (!((visible_mask | immutable_friendly_occ) & ((1ULL << k_dst) | (1ULL << r_dst))) &&
                    ((det.pieces[enemy_color][ROOK] >> r_src) & 1ULL)) {
                    det.pieces[enemy_color][KING] = (1ULL << k_dst);
                    det.pieces[enemy_color][ROOK] &= ~(1ULL << r_src);
                    det.pieces[enemy_color][ROOK] |= (1ULL << r_dst);
                }
            } else if (roll < 7) {
                int k_dst = (enemy_color == WHITE) ? 2 : 58;
                int r_src = (enemy_color == WHITE) ? 0 : 56;
                int r_dst = (enemy_color == WHITE) ? 3 : 59;
                if (!((visible_mask | immutable_friendly_occ) & ((1ULL << k_dst) | (1ULL << r_dst))) &&
                    ((det.pieces[enemy_color][ROOK] >> r_src) & 1ULL)) {
                    det.pieces[enemy_color][KING] = (1ULL << k_dst);
                    det.pieces[enemy_color][ROOK] &= ~(1ULL << r_src);
                    det.pieces[enemy_color][ROOK] |= (1ULL << r_dst);
                }
            } else if (ply_count >= (config.castle_sample_min_ply + 8)) {
                uint64_t k_adj = king_attacks[k_home] & ~(visible_mask | immutable_friendly_occ);
                if (k_adj) {
                    int adj_sqs[8];
                    int ac = 0;
                    while (k_adj) { adj_sqs[ac++] = __builtin_ctzll(k_adj); k_adj &= k_adj - 1; }
                    det.pieces[enemy_color][KING] = (1ULL << adj_sqs[attempts % ac]);
                }
            }
        }

        squash_occupancy(det);

        int remaining_budget = total_enemy_moves;
        bool valid_sample = true;

        for (int p = 0; p < 6 && valid_sample; ++p) {
            uint64_t seen = obs.pieces[enemy_color][p] & visible_mask;
            while (seen && valid_sample) {
                int seen_sq = __builtin_ctzll(seen);
                int best_inst = -1, min_cost = 999999;
                uint64_t cand_bb = det.pieces[enemy_color][p];
                while (cand_bb) {
                    int home = __builtin_ctzll(cand_bb);
                    cand_bb &= cand_bb - 1;
                    if (!is_kinematically_reachable(p, home, seen_sq, total_enemy_moves, enemy_color, (det.white_occ | det.black_occ))) continue;

                    int cost = (p == PAWN) ? (std::abs((seen_sq & 7) - (home & 7)) * 10000 + std::abs((seen_sq >> 3) - (home >> 3))) : king_dist[home][seen_sq];
                    if (cost < min_cost) { min_cost = cost; best_inst = home; }
                }

                if (best_inst != -1) {
                    det.pieces[enemy_color][p] &= ~(1ULL << best_inst);
                    det.pieces[enemy_color][p] |= (1ULL << seen_sq);
                    if (best_inst != seen_sq) remaining_budget = std::max(0, remaining_budget - 1);
                    squash_occupancy(det);
                } else {
                    valid_sample = false;
                }
                seen &= seen - 1;
            }
        }
        if (!valid_sample) continue;

        struct DisplacedPiece { int p; int home_sq; };
        DisplacedPiece must_move[32];
        int must_move_count = 0;
        for (int p = 0; p < 6; ++p) {
            uint64_t bb = det.pieces[enemy_color][p] & true_negative_space;
            while (bb) {
                int sq = __builtin_ctzll(bb);
                bb &= bb - 1;
                must_move[must_move_count++] = {p, sq};
            }
        }

        if (must_move_count > 1) {
            std::shuffle(must_move, must_move + must_move_count, rng);
        }

        for (int i = 0; i < must_move_count && valid_sample; ++i) {
            int p = must_move[i].p;
            int from_sq = must_move[i].home_sq;
            det.pieces[enemy_color][p] &= ~(1ULL << from_sq);
            squash_occupancy(det);

            uint64_t domain = retro_deduce_positions(
                p, enemy_color, from_sq, std::max(1, total_enemy_moves),
                true_negative_space | immutable_friendly_occ | (det.white_occ | det.black_occ),
                observer_perceived_occ
            );
            if (p == PAWN) domain &= ~(RANK_1 | RANK_8);
            if (!domain) { valid_sample = false; break; }

            int candidate_sqs[64];
            double sq_weights[64];
            int c_cnt = 0;
            double total_sq_w = 0.0;
            while (domain) {
                int dsq = __builtin_ctzll(domain);
                if (p != KING || !is_square_attacked(det, dsq, observer_color)) {
                    Move pseudo_m{(uint8_t)from_sq, (uint8_t)dsq, (uint8_t)p, MOVE_QUIET};
                    double sw = score_prior_move(det, pseudo_m, enemy_color);
                    candidate_sqs[c_cnt] = dsq;
                    sq_weights[c_cnt] = sw;
                    total_sq_w += sw;
                    c_cnt++;
                }
                domain &= domain - 1;
            }
            if (c_cnt == 0) { valid_sample = false; break; }

            std::uniform_real_distribution<double> c_dist(0.0, total_sq_w);
            double r_sq = c_dist(rng);
            int chosen_sq = candidate_sqs[c_cnt - 1];
            for (int idx_c = 0; idx_c < c_cnt; ++idx_c) {
                r_sq -= sq_weights[idx_c];
                if (r_sq <= 0.0) { chosen_sq = candidate_sqs[idx_c]; break; }
            }
            det.pieces[enemy_color][p] |= (1ULL << chosen_sq);
            remaining_budget = std::max(0, remaining_budget - 1);
            squash_occupancy(det);
        }

        if (!valid_sample) continue;

        int ply_div = std::max(1, config.diffusion_ply_divisor);
        int target_walk = std::min(remaining_budget, config.diffusion_base_steps + (ply_count / ply_div) + (attempts % 3));
        for (int step = 0; step < target_walk; ++step) {
            Move moves[MAX_MOVES];
            int m_count = generate_pseudo_moves(det, enemy_color, moves);
            if (m_count == 0) break;

            Move valid_fog_moves[MAX_MOVES];
            double move_weights[MAX_MOVES];
            int vfm_count = 0;
            double total_weight = 0.0;

            for (int i = 0; i < m_count; ++i) {
                const auto& cand = moves[i];
                if (known_enemy_visible & (1ULL << cand.from)) continue;
                if (visible_mask & (1ULL << cand.to)) continue;
                if (cand.piece == KING && is_square_attacked(det, cand.to, observer_color)) continue;

                double w = score_prior_move(det, cand, enemy_color);
                if (cand.piece == KNIGHT) w *= config.diffusion_knight_mult;
                else if (cand.piece == PAWN) w *= config.diffusion_pawn_mult;
                valid_fog_moves[vfm_count] = cand;
                move_weights[vfm_count] = w;
                total_weight += w;
                vfm_count++;
            }

            if (vfm_count == 0 || total_weight <= 0.0) break;
            std::uniform_real_distribution<double> f_dist(0.0, total_weight);
            double r_pick = f_dist(rng);
            int chosen_idx = vfm_count - 1;
            for (int i = 0; i < vfm_count; ++i) {
                r_pick -= move_weights[i];
                if (r_pick <= 0.0) { chosen_idx = i; break; }
            }
            Move executed = valid_fog_moves[chosen_idx];

            det.pieces[enemy_color][executed.piece] &= ~(1ULL << executed.from);
            int placed_piece = executed.piece;
            if (executed.flag >= MOVE_PROMOTE_KNIGHT && executed.flag <= MOVE_PROMOTE_QUEEN) {
                placed_piece = QUEEN;
            }
            det.pieces[enemy_color][placed_piece] |= (1ULL << executed.to);
            squash_occupancy(det);
        }

        if (valid_sample && __builtin_popcountll(det.pieces[enemy_color][KING]) == 1 && !is_in_check(det, enemy_color)) {
            det.hash = compute_hash(det);
            if (belief_state_valid(det, observer_color, visible_mask)) {
                if (seen_hashes.insert(det.hash).second) {
                    samples.push_back(det);
                    duplicate_hits = 0;
                } else {
                    duplicate_hits++;
                }
            }
        }
    }

    if (samples.empty()) {
        GameState fallback = obs;
        uint64_t free_tiles = ~(fallback.white_occ | fallback.black_occ) & ~visible_mask;

        for (int p = 0; p < 6; ++p) {
            int visible_cnt = __builtin_popcountll(obs.pieces[enemy_color][p] & visible_mask);
            int to_place = std::max(0, alive_counts[p] - visible_cnt);
            for (int inst = 0; inst < PIECE_MAX[p] && to_place > 0; ++inst) {
                int home = T0_PIECES[enemy_color][p][inst];
                if ((((fallback.white_occ | fallback.black_occ) | visible_mask) >> home) & 1ULL) {
                    if (free_tiles) {
                        int fsq = __builtin_ctzll(free_tiles);
                        fallback.pieces[enemy_color][p] |= (1ULL << fsq);
                        free_tiles &= free_tiles - 1;
                        to_place--;
                    }
                } else {
                    fallback.pieces[enemy_color][p] |= (1ULL << home);
                    free_tiles &= ~(1ULL << home);
                    to_place--;
                }
                squash_occupancy(fallback);
            }
        }
        fallback.hash = compute_hash(fallback);
        samples.push_back(fallback);
    }
    return samples;
}

void Simulator::roughen_particle_unlocked(
    GameState& pt, int observer_color, int enemy_color,
    uint64_t visible_mask, uint64_t known_empty, std::mt19937& rng
) const {
    Move moves[MAX_MOVES];
    int m_cnt = generate_pseudo_moves(pt, enemy_color, moves);
    Move fog_moves[MAX_MOVES];
    int fc = 0;

    for (int i = 0; i < m_cnt; ++i) {
        const Move& m = moves[i];
        if (visible_mask & (1ULL << m.from)) continue;
        if (visible_mask & (1ULL << m.to)) continue;
        if (known_empty & (1ULL << m.to)) continue;
        if (m.flag >= MOVE_PROMOTE_KNIGHT) continue;
        if (m.piece == PAWN) continue;
        if (m.piece == KING && is_square_attacked(pt, m.to, observer_color)) continue;
        fog_moves[fc++] = m;
    }

    if (fc > 0) {
        std::uniform_int_distribution<int> d(0, fc - 1);
        Move chosen = fog_moves[d(rng)];
        GameState backup = pt;
        pt.metadata = (pt.metadata & ~1ULL) | static_cast<uint64_t>(enemy_color);
        apply_move(pt, chosen);
        pt.metadata = backup.metadata;
        squash_occupancy(pt);
        pt.hash = compute_hash(pt);
        if (is_in_check(pt, enemy_color) || !belief_state_valid(pt, observer_color, visible_mask)) {
            pt = backup;
        }
    }
}

void Simulator::propagate_sir_filter_locked(
    const GameState& obs, int observer_color, uint64_t visible_mask, int ply_count, uint64_t seed, bool force_resample
) const {
    const int enemy_color = observer_color ^ 1;
    std::mt19937 rng(seed ^ (0x9E3779B97F4A7C15ULL + (uint64_t)ply_count * 1315423911ULL));
    const size_t target_bank_size = compute_dynamic_bank_size(obs, observer_color, visible_mask);

    if (!sir_filter.initialized[observer_color] || sir_filter.particles[observer_color].empty() || ply_count < sir_filter.last_ply[observer_color]) {
        auto init_bank = sample_direct_unlocked(obs, observer_color, visible_mask, static_cast<int>(target_bank_size), ply_count, seed);
        sir_filter.particles[observer_color] = std::move(init_bank);
        sir_filter.weights[observer_color].assign(sir_filter.particles[observer_color].size(), 1.0 / std::max<size_t>(1, sir_filter.particles[observer_color].size()));
        sir_filter.initialized[observer_color] = true;
        sir_filter.last_ply[observer_color] = ply_count;
        return;
    }

    auto& bank = sir_filter.particles[observer_color];
    auto& weights = sir_filter.weights[observer_color];
    const int prev_ply = sir_filter.last_ply[observer_color];
    const bool opponent_moved = (ply_count > prev_ply);

    static const int PIECE_MAX[6] = {8, 2, 2, 2, 1, 1};
    int expected_alive[6];
    for (int p = 0; p < 6; ++p) {
        int alive = 0;
        for (int inst = 0; inst < PIECE_MAX[p]; ++inst) {
            if (deductions.tracked_pieces[enemy_color][p][inst].is_alive) alive++;
        }
        int vis_cnt = __builtin_popcountll(obs.pieces[enemy_color][p] & visible_mask);
        expected_alive[p] = std::min(PIECE_MAX[p], std::max(alive, vis_cnt));
    }

    uint64_t known_empty = visible_mask & ~(obs.white_occ | obs.black_occ);

    // Step 1: Auxiliary Particle Filter (APF) Pre-Selection
    if (opponent_moved && bank.size() > 16) {
        std::vector<double> apf_weights(bank.size(), 0.0);
        double apf_sum = 0.0;

        for (size_t i = 0; i < bank.size(); ++i) {
            const GameState& pt = bank[i];
            int mismatch_count = 0;
            bool king_reachable = true;

            for (int p = 0; p < 6; ++p) {
                uint64_t vis_obs_p = obs.pieces[enemy_color][p] & visible_mask;
                uint64_t vis_pt_p  = pt.pieces[enemy_color][p] & visible_mask;
                uint64_t newly_appeared = vis_obs_p & ~vis_pt_p;
                mismatch_count += __builtin_popcountll(newly_appeared);

                if (p == KING && vis_obs_p && !(pt.pieces[enemy_color][KING] & vis_obs_p)) {
                    int obs_k = __builtin_ctzll(vis_obs_p);
                    int pt_k  = pt.pieces[enemy_color][KING] ? __builtin_ctzll(pt.pieces[enemy_color][KING]) : obs_k;
                    if (king_dist[pt_k][obs_k] > 2) king_reachable = false;
                }
            }

            if (!king_reachable) {
                apf_weights[i] = 0.0;
            } else {
                double stage1 = weights[i] * std::pow(config.apf_mismatch_decay, mismatch_count);
                apf_weights[i] = std::max(1e-7, stage1);
            }
            apf_sum += apf_weights[i];
        }

        if (apf_sum > 1e-12) {
            for (double& w : apf_weights) w /= apf_sum;

            size_t aux_N = target_bank_size;
            std::vector<GameState> aux_bank;
            aux_bank.reserve(aux_N);
            std::uniform_real_distribution<double> u_dist(0.0, 1.0 / static_cast<double>(aux_N));
            double u0 = u_dist(rng);
            double cdf = apf_weights[0];
            size_t j = 0;

            for (size_t m = 0; m < aux_N; ++m) {
                double target = u0 + static_cast<double>(m) / static_cast<double>(aux_N);
                while (target > cdf && j + 1 < bank.size()) {
                    j++;
                    cdf += apf_weights[j];
                }
                aux_bank.push_back(bank[j]);
            }
            bank = std::move(aux_bank);
            weights.assign(aux_N, 1.0 / static_cast<double>(aux_N));
        }
    }

    // Step 2: Transition Propagation & Second-Stage Likelihood Weighting
    double weight_sum = 0.0;
    for (size_t i = 0; i < bank.size(); ++i) {
        GameState& pt = bank[i];

        for (int p = 0; p < 6; ++p) {
            pt.pieces[observer_color][p] = obs.pieces[observer_color][p];
            pt.pieces[enemy_color][p] &= ~obs.pieces[observer_color][p];
        }
        pt.metadata = obs.metadata;
        squash_occupancy(pt);

        if (opponent_moved) {
            Move moves[MAX_MOVES];
            int m_cnt = generate_pseudo_moves(pt, enemy_color, moves);
            Move legal_obs_moves[MAX_MOVES];
            double m_weights[MAX_MOVES];
            int valid_cnt = 0;
            double total_mw = 0.0;

            for (int m = 0; m < m_cnt; ++m) {
                const Move& cand = moves[m];
                if (known_empty & (1ULL << cand.to)) continue;
                if (visible_mask & (1ULL << cand.to)) {
                    int placed = (cand.flag >= MOVE_PROMOTE_KNIGHT) ? QUEEN : cand.piece;
                    if (!((obs.pieces[enemy_color][placed] >> cand.to) & 1ULL)) continue;
                }
                if ((visible_mask & (1ULL << cand.from)) && (obs.pieces[enemy_color][cand.piece] & (1ULL << cand.from))) {
                    continue;
                }
                if (cand.piece == KING && is_square_attacked(pt, cand.to, observer_color)) continue;

                double pw = score_prior_move(pt, cand, enemy_color);
                if ((visible_mask & (1ULL << cand.to)) && (obs.pieces[enemy_color][cand.piece] & (1ULL << cand.to))) {
                    pw *= config.obs_match_boost;
                }
                legal_obs_moves[valid_cnt] = cand;
                m_weights[valid_cnt] = pw;
                total_mw += pw;
                valid_cnt++;
            }

            if (valid_cnt > 0 && total_mw > 0.0) {
                std::uniform_real_distribution<double> u_dist(0.0, total_mw);
                double pick = u_dist(rng);
                int chosen = valid_cnt - 1;
                for (int k = 0; k < valid_cnt; ++k) {
                    pick -= m_weights[k];
                    if (pick <= 0.0) { chosen = k; break; }
                }
                pt.metadata = (pt.metadata & ~1ULL) | static_cast<uint64_t>(enemy_color);
                apply_move(pt, legal_obs_moves[chosen]);
                pt.metadata = obs.metadata;
                squash_occupancy(pt);
            }
        }

        bool consistent = true;
        for (int p = 0; p < 6; ++p) {
            if ((pt.pieces[enemy_color][p] & visible_mask) != (obs.pieces[enemy_color][p] & visible_mask)) {
                consistent = false;
                break;
            }
            if (__builtin_popcountll(pt.pieces[enemy_color][p]) != expected_alive[p]) {
                consistent = false;
                break;
            }
        }
        if (consistent && ((pt.white_occ | pt.black_occ) & known_empty) != 0ULL) consistent = false;
        if (consistent && is_in_check(pt, enemy_color)) consistent = false;

        if (!consistent) {
            weights[i] = 0.0;
        } else {
            pt.hash = compute_hash(pt);
            if (!belief_state_valid(pt, observer_color, visible_mask)) {
                weights[i] = 0.0;
            } else {
                double likelihood = 1.0;
                uint64_t high_val = obs.pieces[observer_color][QUEEN] | obs.pieces[observer_color][ROOK];
                while (high_val) {
                    int hsq = __builtin_ctzll(high_val);
                    if (is_square_attacked(pt, hsq, enemy_color) && !is_square_attacked(pt, hsq, observer_color)) {
                        likelihood *= config.belief_high_value_likelihood;
                    }
                    high_val &= high_val - 1;
                }
                weights[i] = std::max(1e-6, weights[i] * likelihood);
            }
        }
        weight_sum += weights[i];
    }

    if (weight_sum <= 1e-12) {
        auto fresh = sample_direct_unlocked(obs, observer_color, visible_mask, static_cast<int>(target_bank_size), ply_count, seed);
        bank = std::move(fresh);
        weights.assign(bank.size(), 1.0 / std::max<size_t>(1, bank.size()));
        sir_filter.last_ply[observer_color] = ply_count;
        return;
    }

    double sum_sq = 0.0;
    for (double& w : weights) {
        w /= weight_sum;
        sum_sq += w * w;
    }

    const double n_eff = 1.0 / std::max(1e-12, sum_sq);
    const size_t N = bank.size();

    // Step 3: Systematic Resampling + Post-Resampling Roughening & Fast Rejuvenation
    if (force_resample || n_eff < config.sir_resample_threshold * static_cast<double>(N)) {
        std::vector<GameState> resampled;
        resampled.reserve(N);
        std::unordered_set<uint64_t> unique_hashes;
        unique_hashes.reserve(N);

        std::uniform_real_distribution<double> step_dist(0.0, 1.0 / static_cast<double>(N));
        double u0 = step_dist(rng);
        double cdf = weights[0];
        size_t j = 0;

        for (size_t m = 0; m < N; ++m) {
            double target = u0 + static_cast<double>(m) / static_cast<double>(N);
            while (target > cdf && j + 1 < N) {
                j++;
                cdf += weights[j];
            }
            GameState pt = bank[j];
            if (!unique_hashes.insert(pt.hash).second) {
                roughen_particle_unlocked(pt, observer_color, enemy_color, visible_mask, known_empty, rng);
                unique_hashes.insert(pt.hash);
            }
            resampled.push_back(pt);
        }

        size_t div = std::max<size_t>(2, static_cast<size_t>(config.sir_rejuv_divisor));
        size_t rejuv_count = std::max<size_t>(4, N / div);
        auto rejuv = sample_direct_unlocked(obs, observer_color, visible_mask, static_cast<int>(rejuv_count), ply_count, seed ^ 0xABCDEFULL);
        for (size_t r = 0; r < rejuv.size() && r < resampled.size(); ++r) {
            resampled[resampled.size() - 1 - r] = rejuv[r];
        }

        bank = std::move(resampled);
        weights.assign(N, 1.0 / static_cast<double>(N));
    }

    sir_filter.last_ply[observer_color] = ply_count;
}

std::vector<GameState> Simulator::sample_determinizations_impl(
    const GameState& s, int observer_color, uint64_t visible_mask, int num_samples, int ply_count, uint64_t seed, bool force_refresh
) const {
    GameState obs = make_observation_state(s, observer_color, visible_mask);
    std::lock_guard<std::mutex> guard(deduction_mutex);

    const int target_samples = (num_samples > 0) ? num_samples : config.belief_max_samples;
    propagate_sir_filter_locked(obs, observer_color, visible_mask, ply_count, seed, force_refresh);

    const auto& bank = sir_filter.particles[observer_color];
    const auto& weights = sir_filter.weights[observer_color];

    std::vector<GameState> out;
    out.reserve(target_samples);

    if (bank.empty()) {
        return sample_direct_unlocked(obs, observer_color, visible_mask, target_samples, ply_count, seed);
    }

    std::mt19937 rng(seed ^ 0x3C6EF372FE94F82AULL);
    std::uniform_real_distribution<double> u_dist(0.0, 1.0 / std::max(1, target_samples));
    double u0 = u_dist(rng);
    double cdf = weights[0];
    size_t j = 0;

    for (int k = 0; k < target_samples; ++k) {
        double target = u0 + static_cast<double>(k) / static_cast<double>(target_samples);
        while (target > cdf && j + 1 < bank.size()) {
            j++;
            cdf += weights[j];
        }
        out.push_back(bank[j]);
    }
    return out;
}

std::vector<GameState> Simulator::sample_determinizations(
    const GameState& s, int observer_color, uint64_t visible_mask, int num_samples, int ply_count, uint64_t seed
) const {
    return sample_determinizations_impl(s, observer_color, visible_mask, num_samples, ply_count, seed, false);
}

std::array<double, 64> Simulator::compute_belief_heatmap(const std::vector<GameState>& particles, int opp_color) const {
    std::array<double, 64> heat_prob{};
    const size_t cap = static_cast<size_t>(std::max(2, config.scout_sample_cap));
    const size_t eval_n = std::min<size_t>(cap, particles.size());
    if (eval_n == 0) return heat_prob;

    const double heat_n = static_cast<double>(eval_n);
    for (size_t idx = 0; idx < eval_n; ++idx) {
        const auto& b = particles[idx];
        uint64_t occ = b.white_occ | b.black_occ;
        for (int p = PAWN; p <= KING; ++p) {
            uint64_t bb = b.pieces[opp_color][p];
            while (bb) {
                int fsq = __builtin_ctzll(bb);
                bb &= bb - 1;
                uint64_t att = (p == PAWN) ? pawn_attacks[opp_color][fsq] :
                               (p == KNIGHT) ? knight_attacks[fsq] :
                               (p == BISHOP) ? get_bishop_vision(fsq, occ) :
                               (p == ROOK) ? get_rook_vision(fsq, occ) :
                               (p == QUEEN) ? get_queen_vision(fsq, occ) : king_attacks[fsq];
                while (att) {
                    int tsq = __builtin_ctzll(att);
                    att &= att - 1;
                    heat_prob[tsq] += 1.0;
                }
            }
        }
    }
    for (int sq = 0; sq < 64; ++sq) {
        heat_prob[sq] = std::min(1.0, heat_prob[sq] / heat_n);
    }
    return heat_prob;
}

// ---------------------------------------------------------------------------
// Outcome-Coupled Active Scouting
// ---------------------------------------------------------------------------

int Simulator::select_ai_scout(const GameState& s, int color, uint64_t visible_mask,
                               const std::vector<int>& scouted_origins,
                               const std::vector<int>& legal_scout_sqs,
                               int ply_count) const {
    GameState obs = make_observation_state(s, color, visible_mask);
    if (legal_scout_sqs.empty()) return -1;
    if (legal_scout_sqs.size() == 1) return legal_scout_sqs[0];

    int opp = color ^ 1;
    int my_k_sq = obs.pieces[color][KING] ? __builtin_ctzll(obs.pieces[color][KING]) : (color == WHITE ? 4 : 60);
    uint64_t friendly_occ = (color == WHITE) ? obs.white_occ : obs.black_occ;
    uint64_t known_enemy_occ = (obs.white_occ | obs.black_occ) & visible_mask & ~friendly_occ;
    uint64_t assumed_occ = friendly_occ | known_enemy_occ;

    uint64_t king_shield_perimeter = king_attacks[my_k_sq] | knight_attacks[my_k_sq];
    uint64_t unobserved_perimeter = king_shield_perimeter & ~visible_mask;
    uint64_t enemy_half = (color == WHITE) ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;

    uint64_t suspected_attackers = deductions.candidate_attacker_origins[opp] | deductions.recent_capture_squares[opp];
    uint64_t infiltrating_threats = deductions.infiltrating_piece_mask[opp];
    uint64_t enemy_recent_caps = deductions.recent_capture_squares[opp];

    const bool mid_turn = !scouted_origins.empty();
    const int scout_sample_cap = std::min<int>(std::max(2, config.scout_sample_cap), config.belief_max_samples);
    auto scout_particles = sample_determinizations_impl(obs, color, visible_mask, scout_sample_cap, ply_count, 0x9E3779B97F4A7C15ULL, mid_turn);
    auto risk_heatmap = compute_belief_heatmap(scout_particles, opp);

    std::vector<double> voi_scores;
    voi_scores.reserve(legal_scout_sqs.size());

    Move test_m[MAX_MOVES];

    for (int sq : legal_scout_sqs) {
        int p_type = -1;
        for (int p = 0; p < 6; ++p) {
            if ((obs.pieces[color][p] >> sq) & 1ULL) { p_type = p; break; }
        }

        uint64_t vision = 0ULL;
        uint64_t attacks = 0ULL;

        if (p_type == BISHOP) { vision = attacks = get_bishop_vision(sq, assumed_occ); }
        else if (p_type == ROOK) { vision = attacks = get_rook_vision(sq, assumed_occ); }
        else if (p_type == QUEEN) { vision = attacks = get_queen_vision(sq, assumed_occ); }
        else if (p_type == KNIGHT) { vision = attacks = knight_attacks[sq]; }
        else if (p_type == KING) { vision = attacks = king_attacks[sq]; }
        else if (p_type == PAWN) {
            int push = (color == WHITE) ? sq + 8 : sq - 8;
            if (push >= 0 && push < 64) vision |= (1ULL << push);
            attacks = pawn_attacks[color][sq];
            vision |= attacks;
        }

        double voi = 0.0;

        int times_scouted = 0;
        for (int past_sq : scouted_origins) {
            if (past_sq == sq) times_scouted++;
        }
        if (times_scouted > 0) {
            voi -= 1000.0 * times_scouted;
        }

        int m_cnt = generate_moves_for_square(obs, color, sq, test_m);
        voi += m_cnt * config.scout_mobility_weight;

        uint64_t newly_illuminated = vision & ~visible_mask;
        voi += __builtin_popcountll(newly_illuminated) * config.voi_new_tile;
        voi += expected_belief_reduction(scout_particles, sq, color, visible_mask) * config.scout_entropy_weight;
        voi += outcome_coupled_scout_utility(scout_particles, sq, color, visible_mask);

        uint64_t ray_scan = newly_illuminated;
        double heatmap_bonus = 0.0;
        while (ray_scan) {
            int rsq = __builtin_ctzll(ray_scan);
            ray_scan &= ray_scan - 1;
            if (risk_heatmap[rsq] >= config.belief_heatmap_risk_floor) {
                heatmap_bonus += risk_heatmap[rsq] * (config.belief_heatmap_weight * config.scout_heatmap_scale);
            }
        }
        voi += heatmap_bonus;

        if (attacks & enemy_recent_caps) {
            voi += config.voi_capture_origin_inspection * 3.0;
        }
        if (newly_illuminated & suspected_attackers) {
            voi += __builtin_popcountll(newly_illuminated & suspected_attackers) * config.voi_capture_origin_inspection;
        }

        if (newly_illuminated == 0ULL && !(attacks & suspected_attackers)) {
            if (p_type == PAWN) voi -= 2500.0;
            else if (m_cnt <= 2) voi -= 1500.0;
            if (p_type == KNIGHT || p_type == BISHOP) voi -= 500.0;
        }

        if (newly_illuminated & infiltrating_threats) {
            voi += __builtin_popcountll(newly_illuminated & infiltrating_threats) * config.voi_advanced_target_inspection;
        }

        if (newly_illuminated & unobserved_perimeter) {
            voi += __builtin_popcountll(newly_illuminated & unobserved_perimeter) * config.voi_king_perimeter;
        }

        uint64_t king_corridors = get_queen_vision(my_k_sq, assumed_occ);
        if (vision & king_corridors) {
            voi += config.voi_king_defense + (config.voi_king_ray * config.scout_king_ray_scale);
        }

        if (vision & enemy_half) {
            voi += __builtin_popcountll(vision & enemy_half) * config.voi_enemy_half;
        }

        voi_scores.push_back(voi);
    }

    double max_v = -1e9;
    for (double v : voi_scores) if (v > max_v) max_v = v;

    std::vector<double> exp_weights;
    double sum_exp = 0.0;
    const double temp = std::max(1.0, config.scout_temperature);
    for (double v : voi_scores) {
        double e = std::exp((v - max_v) / temp);
        exp_weights.push_back(e);
        sum_exp += e;
    }

    std::mt19937 scout_rng(obs.hash ^ (uint64_t)ply_count);
    std::uniform_real_distribution<double> dist(0.0, sum_exp);
    double pick = dist(scout_rng);

    for (size_t i = 0; i < legal_scout_sqs.size(); ++i) {
        pick -= exp_weights[i];
        if (pick <= 0.0) return legal_scout_sqs[i];
    }
    return legal_scout_sqs[0];
}

// ---------------------------------------------------------------------------
// Game-Theoretic Search (ISMCTS + O(1) GRAVE + UCB1-Tuned + Root DCFR)
// ---------------------------------------------------------------------------

DecisionDiagnostics Simulator::analyze_ai_move(const GameState& s, int color, uint64_t visible_mask,
                                               const std::vector<Move>& legal_moves,
                                               int depth, int num_samples,
                                               int ply_count, uint64_t seed) const {
    GameState obs = make_observation_state(s, color, visible_mask);
    DecisionDiagnostics diag;
    diag.candidate_attacker_origins[0] = deductions.candidate_attacker_origins[0];
    diag.candidate_attacker_origins[1] = deductions.candidate_attacker_origins[1];
    diag.recent_capture_squares[0] = deductions.recent_capture_squares[0];
    diag.recent_capture_squares[1] = deductions.recent_capture_squares[1];
    diag.infiltrating_piece_mask[0] = deductions.infiltrating_piece_mask[0];
    diag.infiltrating_piece_mask[1] = deductions.infiltrating_piece_mask[1];

    if (legal_moves.empty()) {
        diag.selected_move = {0, 0, 0, 0};
        return diag;
    }

    int opp = color ^ 1;
    for (const auto& m : legal_moves) {
        uint64_t known_enemy_kings = obs.pieces[opp][KING] & visible_mask;
        if ((known_enemy_kings >> m.to) & 1ULL) {
            diag.selected_move = m;
            return diag;
        }
    }

    const int target_samples = (num_samples > 0) ? num_samples : config.belief_max_samples;
    const int max_search_depth = (depth > 0) ? depth : config.bsmcme_rollout_depth;

    diag.belief_samples = sample_determinizations(obs, color, visible_mask, target_samples, ply_count, seed);

    uint64_t unobserved_threats = 0ULL;
    uint64_t unobserved = ~visible_mask;
    uint64_t observer_occ = obs.pieces[color][PAWN] | obs.pieces[color][KNIGHT] | obs.pieces[color][BISHOP] |
                            obs.pieces[color][ROOK] | obs.pieces[color][QUEEN]  | obs.pieces[color][KING];

    for (int sq = 0; sq < 64; ++sq) {
        if ((unobserved >> sq) & 1ULL) {
            unobserved_threats |= knight_attacks[sq] | get_bishop_vision(sq, observer_occ) |
                                       get_rook_vision(sq, observer_occ) | king_attacks[sq];
        }
    }
    diag.unobserved_attack_mask = unobserved_threats;
    diag.aggregated_risk_heatmap = compute_belief_heatmap(diag.belief_samples, opp);

    std::fill(history_score.begin(), history_score.end(), 0.0);
    std::fill(history_visits.begin(), history_visits.end(), 0);
    std::fill(node_avail.begin(), node_avail.begin() + (arena_head > 0 ? arena_head : MAX_BSMCME_NODES), 0);

    arena_head = 0;
    int root_idx = allocate_node();
    bsmcme_arena[root_idx].player_just_moved = opp;

    std::vector<int> root_children;
    root_children.reserve(legal_moves.size());
    int prev_child = -1;
    for (const auto& m : legal_moves) {
        int c_idx = allocate_node();
        if (c_idx < 0) break;
        bsmcme_arena[c_idx].move = m;
        bsmcme_arena[c_idx].player_just_moved = color;
        bsmcme_arena[c_idx].parent = root_idx;
        bsmcme_arena[c_idx].lands_defended = is_square_attacked(obs, m.to, color);

        if (prev_child == -1) bsmcme_arena[root_idx].first_child = c_idx;
        else bsmcme_arena[prev_child].next_sibling = c_idx;
        prev_child = c_idx;
        root_children.push_back(c_idx);
    }

    const size_t num_root_actions = root_children.size();
    std::vector<double> dcfr_regret(num_root_actions, 0.0);
    std::vector<double> dcfr_strategy_sum(num_root_actions, 0.0);
    std::vector<double> dcfr_sigma(num_root_actions, 1.0 / std::max<size_t>(1, num_root_actions));
    std::vector<double> prev_action_vals(num_root_actions, 0.0);

    // O(1) stamp buffers for GRAVE sibling AMAF updates
    std::vector<int> stamp_color(4096, -1);
    std::vector<int> stamp_opp(4096, -1);

    std::mt19937 sim_rng(seed ^ (uint64_t)ply_count);
    const int iterations = config.bsmcme_max_iterations;
    const uint32_t grave_ref_threshold = static_cast<uint32_t>(std::max(1, config.grave_ref_threshold));
    const double rave_k = std::max(1.0, config.rave_equiv_k);
    const double tanh_scale = std::max(1.0, config.eval_tanh_scale);

    for (int iter = 0; iter < iterations; ++iter) {
        const GameState& world_sample = diag.belief_samples[iter % diag.belief_samples.size()];
        GameState sim_state = world_sample;

        std::vector<int> moves_color;
        std::vector<int> moves_opp;
        std::vector<int> visited_tree_nodes;
        int current_tree_depth = 0;

        double r_sum = 0.0;
        for (size_t a = 0; a < num_root_actions; ++a) {
            double pred_r = std::max(0.0, dcfr_regret[a] + config.dcfr_optimism * prev_action_vals[a]);
            dcfr_sigma[a] = pred_r;
            r_sum += pred_r;
        }
        if (r_sum > 1e-12) {
            for (size_t a = 0; a < num_root_actions; ++a) {
                dcfr_sigma[a] /= r_sum;
            }
        } else {
            double uni = 1.0 / std::max<size_t>(1, num_root_actions);
            std::fill(dcfr_sigma.begin(), dcfr_sigma.end(), uni);
        }

        double t_val = static_cast<double>(iter + 1);
        double strat_weight = std::pow(t_val / (t_val + 1.0), config.dcfr_gamma);
        for (size_t a = 0; a < num_root_actions; ++a) {
            dcfr_strategy_sum[a] = dcfr_strategy_sum[a] * strat_weight + dcfr_sigma[a];
        }

        size_t chosen_root_a = 0;
        if (iter < static_cast<int>(num_root_actions)) {
            chosen_root_a = static_cast<size_t>(iter);
        } else {
            std::uniform_real_distribution<double> s_dist(0.0, 1.0);
            double r_pick = s_dist(sim_rng);
            double acc = 0.0;
            chosen_root_a = num_root_actions - 1;
            for (size_t a = 0; a < num_root_actions; ++a) {
                acc += dcfr_sigma[a];
                if (r_pick <= acc) { chosen_root_a = a; break; }
            }
        }

        int curr_node = root_children[chosen_root_a];
        node_avail[curr_node]++;
        visited_tree_nodes.push_back(curr_node);
        {
            int h_idx = bsmcme_arena[curr_node].move.from * 64 + bsmcme_arena[curr_node].move.to;
            moves_color.push_back(h_idx);
            attempt_move(sim_state, bsmcme_arena[curr_node].move);
            current_tree_depth = 1;
        }

        while (!is_king_captured(sim_state, color) && !is_king_captured(sim_state, opp) &&
               bsmcme_arena[curr_node].first_child != -1 && current_tree_depth < max_search_depth) {
            int best_child = -1;
            double best_score = -1e18;

            int child = bsmcme_arena[curr_node].first_child;
            std::vector<int> legal_children;

            while (child != -1) {
                int m_color = bsmcme_arena[child].player_just_moved;
                const Move& cand_m = bsmcme_arena[child].move;
                bool is_legal = false;

                if ((sim_state.pieces[m_color][cand_m.piece] >> cand_m.from) & 1ULL) {
                    uint64_t friendly = (m_color == WHITE) ? sim_state.white_occ : sim_state.black_occ;
                    if (!((friendly >> cand_m.to) & 1ULL)) is_legal = true;
                }

                if (is_legal) {
                    node_avail[child]++;
                    legal_children.push_back(child);
                }
                child = bsmcme_arena[child].next_sibling;
            }

            if (legal_children.empty()) break;

            int grave_ref_node = curr_node;
            while (grave_ref_node != -1 && bsmcme_arena[grave_ref_node].visits < grave_ref_threshold) {
                grave_ref_node = bsmcme_arena[grave_ref_node].parent;
            }

            for (int lc : legal_children) {
                int h_idx = bsmcme_arena[lc].move.from * 64 + bsmcme_arena[lc].move.to;

                double rave_mean = 0.0;
                bool has_rave = false;
                if (bsmcme_arena[lc].amaf_visits > 0) {
                    rave_mean = bsmcme_arena[lc].amaf_reward / bsmcme_arena[lc].amaf_visits;
                    has_rave = true;
                } else if (grave_ref_node != -1) {
                    int sib = bsmcme_arena[grave_ref_node].first_child;
                    while (sib != -1) {
                        if (bsmcme_arena[sib].move.from == bsmcme_arena[lc].move.from &&
                            bsmcme_arena[sib].move.to == bsmcme_arena[lc].move.to &&
                            bsmcme_arena[sib].amaf_visits > 0) {
                            rave_mean = bsmcme_arena[sib].amaf_reward / bsmcme_arena[sib].amaf_visits;
                            has_rave = true;
                            break;
                        }
                        sib = bsmcme_arena[sib].next_sibling;
                    }
                }
                if (!has_rave && history_visits[h_idx] > 0) {
                    rave_mean = history_score[h_idx] / history_visits[h_idx];
                    has_rave = true;
                }

                if (bsmcme_arena[lc].visits == 0) {
                    double h_score = (sim_rng() % 10000) / 100000.0;
                    if (has_rave) h_score += rave_mean;

                    double score = 1e9 + h_score;
                    if (score > best_score) {
                        best_score = score;
                        best_child = lc;
                    }
                } else {
                    double mean = bsmcme_arena[lc].total_reward / bsmcme_arena[lc].visits;
                    double var = bsmcme_arena[lc].variance();

                    double log_avail = std::log(std::max<uint32_t>(1, node_avail[lc]));
                    double n_ratio = log_avail / bsmcme_arena[lc].visits;

                    double v_bound = var + std::sqrt(2.0 * n_ratio);
                    double tuned_factor = std::min(0.25, v_bound);
                    double exploration_term = config.bsmcme_c * std::sqrt(n_ratio * tuned_factor);

                    if (!has_rave) rave_mean = mean;

                    double beta = std::sqrt(rave_k / (3.0 * bsmcme_arena[lc].visits + rave_k));
                    double combined_mean = (1.0 - beta) * mean + beta * rave_mean;

                    double ucb = combined_mean + exploration_term;
                    ucb -= config.bsmcme_variance_pen * std::sqrt(var);

                    if (ucb > best_score) {
                        best_score = ucb;
                        best_child = lc;
                    }
                }
            }

            if (best_child == -1) break;
            curr_node = best_child;
            visited_tree_nodes.push_back(curr_node);

            int m_color = bsmcme_arena[curr_node].player_just_moved;
            int h_idx = bsmcme_arena[curr_node].move.from * 64 + bsmcme_arena[curr_node].move.to;
            if (m_color == color) moves_color.push_back(h_idx);
            else moves_opp.push_back(h_idx);

            attempt_move(sim_state, bsmcme_arena[curr_node].move);
            current_tree_depth++;
            if (is_king_captured(sim_state, color) || is_king_captured(sim_state, opp)) break;
        }

        if (bsmcme_arena[curr_node].visits > 0 && bsmcme_arena[curr_node].first_child == -1 &&
            current_tree_depth < max_search_depth &&
            !is_king_captured(sim_state, color) && !is_king_captured(sim_state, opp)) {

            int turn_color = static_cast<int>(sim_state.metadata & 1ULL);
            Move exp_moves[MAX_MOVES];
            int exp_cnt = generate_pseudo_moves(sim_state, turn_color, exp_moves);

            if (exp_cnt > 0 && (arena_head + exp_cnt) <= MAX_BSMCME_NODES) {
                int prev_c = -1;
                for (int i = 0; i < exp_cnt; ++i) {
                    int c_idx = allocate_node();
                    bsmcme_arena[c_idx].move = exp_moves[i];
                    bsmcme_arena[c_idx].player_just_moved = turn_color;
                    bsmcme_arena[c_idx].parent = curr_node;
                    bsmcme_arena[c_idx].lands_defended = is_square_attacked(sim_state, exp_moves[i].to, turn_color);

                    if (prev_c == -1) bsmcme_arena[curr_node].first_child = c_idx;
                    else bsmcme_arena[prev_c].next_sibling = c_idx;
                    prev_c = c_idx;
                }

                if (bsmcme_arena[curr_node].first_child != -1) {
                    curr_node = bsmcme_arena[curr_node].first_child;
                    visited_tree_nodes.push_back(curr_node);
                    int h_idx = bsmcme_arena[curr_node].move.from * 64 + bsmcme_arena[curr_node].move.to;
                    if (turn_color == color) moves_color.push_back(h_idx);
                    else moves_opp.push_back(h_idx);
                    attempt_move(sim_state, bsmcme_arena[curr_node].move);
                    current_tree_depth++;
                }
            }
        }

        int rollout_moves = current_tree_depth;
        int effective_limit = max_search_depth;
        if (is_in_check(sim_state, color) || is_in_check(sim_state, opp)) {
            effective_limit += std::max(0, config.king_threat_extension);
        }

        Move p_moves[MAX_MOVES];
        int safe_indices[MAX_MOVES];
        int preferred_indices[MAX_MOVES];

        while (rollout_moves < effective_limit && !is_king_captured(sim_state, WHITE) && !is_king_captured(sim_state, BLACK)) {
            int turn_color = static_cast<int>(sim_state.metadata & 1ULL);
            int turn_opp = turn_color ^ 1;

            uint64_t opp_king = sim_state.pieces[turn_opp][KING];
            if (opp_king) {
                int k_sq = __builtin_ctzll(opp_king);
                if (is_square_attacked(sim_state, k_sq, turn_color)) {
                    sim_state.pieces[turn_opp][KING] = 0ULL;
                    break;
                }
            }

            int m_cnt = generate_pseudo_captures(sim_state, turn_color, p_moves);
            if (m_cnt == 0) m_cnt = generate_pseudo_moves(sim_state, turn_color, p_moves);
            if (m_cnt == 0) break;

            int safe_cnt = 0;
            int pref_cnt = 0;

            for (int i = 0; i < m_cnt; ++i) {
                UndoState undo = make_move_in_place(sim_state, p_moves[i]);
                uint64_t friendly_king = sim_state.pieces[turn_color][KING];
                bool king_safe = !friendly_king || !is_square_attacked(sim_state, __builtin_ctzll(friendly_king), turn_opp);
                bool heavy_safe = king_safe && !move_exposes_heavy(sim_state, p_moves[i], turn_color);
                unmake_move_in_place(sim_state, p_moves[i], undo);

                if (king_safe) {
                    safe_indices[safe_cnt++] = i;
                    if (heavy_safe) preferred_indices[pref_cnt++] = i;
                }
            }

            if (safe_cnt == 0) break;
            const int* active_list = (pref_cnt > 0) ? preferred_indices : safe_indices;
            int active_cnt = (pref_cnt > 0) ? pref_cnt : safe_cnt;

            int selected_m_idx = active_list[0];
            if (active_cnt > 1 && static_cast<int>(sim_rng() % 100) < config.rollout_history_prob) {
                double best_h = -1e9;
                for (int idx_i = 0; idx_i < active_cnt; ++idx_i) {
                    int idx = active_list[idx_i];
                    int h_idx = p_moves[idx].from * 64 + p_moves[idx].to;
                    double hs = (history_visits[h_idx] > 0) ? (history_score[h_idx] / history_visits[h_idx]) : 0.0;
                    if (turn_color != color) hs = -hs;
                    if (hs > best_h) {
                        best_h = hs;
                        selected_m_idx = idx;
                    }
                }
            } else {
                std::uniform_int_distribution<int> m_dist(0, active_cnt - 1);
                selected_m_idx = active_list[m_dist(sim_rng)];
            }

            Move rm = p_moves[selected_m_idx];
            int h_idx = rm.from * 64 + rm.to;
            if (turn_color == color) moves_color.push_back(h_idx);
            else moves_opp.push_back(h_idx);

            attempt_move(sim_state, rm);
            rollout_moves++;
        }

        double reward = 0.0;
        if (is_king_captured(sim_state, opp)) reward = 1.0;
        else if (is_king_captured(sim_state, color)) reward = -1.0;
        else {
            int side_at_leaf = static_cast<int>(sim_state.metadata & 1ULL);
            int q_depth = std::max(0, config.quiescence_depth);
            int q_eval = quiescence_eval(sim_state, color, ply_count + rollout_moves, q_depth, -200000, 200000);
            int root_perspective_eval = (side_at_leaf == color) ? q_eval : -q_eval;
            reward = std::tanh(root_perspective_eval / tanh_scale);
        }

        for (int h_idx : moves_color) {
            history_visits[h_idx]++;
            history_score[h_idx] += reward;
            stamp_color[h_idx] = iter;
        }
        for (int h_idx : moves_opp) {
            history_visits[h_idx]++;
            history_score[h_idx] -= reward;
            stamp_opp[h_idx] = iter;
        }

        // O(1) per-sibling GRAVE local AMAF update
        for (int vnode : visited_tree_nodes) {
            int p_node = bsmcme_arena[vnode].parent;
            if (p_node == -1) continue;
            int sib = bsmcme_arena[p_node].first_child;
            while (sib != -1) {
                int sh_idx = bsmcme_arena[sib].move.from * 64 + bsmcme_arena[sib].move.to;
                if (bsmcme_arena[sib].player_just_moved == color) {
                    if (stamp_color[sh_idx] == iter) {
                        bsmcme_arena[sib].amaf_visits++;
                        bsmcme_arena[sib].amaf_reward += static_cast<float>(reward);
                    }
                } else {
                    if (stamp_opp[sh_idx] == iter) {
                        bsmcme_arena[sib].amaf_visits++;
                        bsmcme_arena[sib].amaf_reward -= static_cast<float>(reward);
                    }
                }
                sib = bsmcme_arena[sib].next_sibling;
            }
        }

        int back_idx = curr_node;
        while (back_idx != -1) {
            bsmcme_arena[back_idx].visits++;
            if (bsmcme_arena[back_idx].player_just_moved == color) {
                bsmcme_arena[back_idx].total_reward += reward;
                bsmcme_arena[back_idx].sum_squared_reward += (reward * reward);
                if (reward < bsmcme_arena[back_idx].min_reward) bsmcme_arena[back_idx].min_reward = reward;
                if (reward > bsmcme_arena[back_idx].max_reward) bsmcme_arena[back_idx].max_reward = reward;
                if (reward >= 0.95) bsmcme_arena[back_idx].decisive_wins++;
            } else {
                bsmcme_arena[back_idx].total_reward -= reward;
                bsmcme_arena[back_idx].sum_squared_reward += (reward * reward);
            }
            back_idx = bsmcme_arena[back_idx].parent;
        }

        double baseline_val = 0.0;
        std::vector<double> action_vals(num_root_actions, 0.0);
        for (size_t a = 0; a < num_root_actions; ++a) {
            int r_node = root_children[a];
            if (a == chosen_root_a) {
                action_vals[a] = reward;
            } else if (bsmcme_arena[r_node].visits > 0) {
                action_vals[a] = bsmcme_arena[r_node].total_reward / bsmcme_arena[r_node].visits;
            } else {
                action_vals[a] = 0.0;
            }
            baseline_val += dcfr_sigma[a] * action_vals[a];
        }

        double t_alpha = std::pow(t_val, config.dcfr_alpha);
        double pos_discount = t_alpha / (t_alpha + 1.0);
        for (size_t a = 0; a < num_root_actions; ++a) {
            double inst_regret = action_vals[a] - baseline_val;
            prev_action_vals[a] = inst_regret;
            double updated = dcfr_regret[a] + inst_regret;
            dcfr_regret[a] = (updated > 0.0) ? (updated * pos_discount) : 0.0;
        }
    }

    double total_strat = 0.0;
    double max_strat = 0.0;
    for (size_t a = 0; a < num_root_actions; ++a) {
        total_strat += dcfr_strategy_sum[a];
        if (dcfr_strategy_sum[a] > max_strat) max_strat = dcfr_strategy_sum[a];
    }

    std::vector<double> purified_probs(num_root_actions, 0.0);
    double purified_sum = 0.0;
    double best_q = -1e9;
    diag.selected_move = legal_moves[0];

    for (size_t a = 0; a < num_root_actions; ++a) {
        int c_idx = root_children[a];
        const auto& node = bsmcme_arena[c_idx];
        MoveAnalysis ma;
        ma.move = node.move;
        ma.mean_score = (node.visits > 0) ? (node.total_reward / node.visits) : 0.0;
        ma.min_score = (node.visits > 0) ? static_cast<int>(node.min_reward * 1000) : 0;
        ma.max_score = (node.visits > 0) ? static_cast<int>(node.max_reward * 1000) : 0;
        ma.decisive_wins = node.decisive_wins;
        ma.utility = (total_strat > 0.0) ? (dcfr_strategy_sum[a] / total_strat) : static_cast<double>(node.visits);
        ma.lands_defended = node.lands_defended;
        ma.captures_active_attacker = (deductions.recent_capture_squares[opp] >> node.move.to) & 1ULL;
        ma.blocks_advanced_piece = (deductions.infiltrating_piece_mask[opp] >> node.move.to) & 1ULL;

        bool steps_into_attack = false;
        if (node.move.piece == KING && (unobserved_threats & (1ULL << node.move.to))) steps_into_attack = true;
        if (node.min_reward <= -0.99 && node.max_reward <= -0.90) steps_into_attack = true;

        ma.rejected_king_danger = steps_into_attack;
        ma.rejected_hanging_major = false;
        diag.candidates.push_back(ma);

        if (!steps_into_attack && dcfr_strategy_sum[a] >= config.purification_threshold * max_strat) {
            purified_probs[a] = dcfr_strategy_sum[a];
            purified_sum += purified_probs[a];
        }
        if (ma.mean_score > best_q) {
            best_q = ma.mean_score;
            diag.selected_move = node.move;
        }
    }

    if (purified_sum > 0.0) {
        std::uniform_real_distribution<double> nash_dist(0.0, purified_sum);
        double pick = nash_dist(sim_rng);
        for (size_t a = 0; a < num_root_actions; ++a) {
            if (purified_probs[a] <= 0.0) continue;
            pick -= purified_probs[a];
            if (pick <= 0.0) {
                diag.selected_move = bsmcme_arena[root_children[a]].move;
                break;
            }
        }
    }

    return diag;
}

Move Simulator::select_ai_move(const GameState& s, int color, uint64_t visible_mask,
                               const std::vector<Move>& legal_moves,
                               int depth, int num_samples,
                               int ply_count, uint64_t seed) const {
    DecisionDiagnostics diag = analyze_ai_move(s, color, visible_mask, legal_moves, depth, num_samples, ply_count, seed);
    return diag.selected_move;
}

std::vector<ScoutAnalysis> Simulator::analyze_scouts(const GameState& s, int color, uint64_t visible_mask,
                                          const std::vector<int>& legal_scout_sqs,
                                          int ply_count) const {
    GameState obs = make_observation_state(s, color, visible_mask);
    std::vector<ScoutAnalysis> analysis;
    if (legal_scout_sqs.empty()) return analysis;

    int opp = color ^ 1;
    int my_k_sq = obs.pieces[color][KING] ? __builtin_ctzll(obs.pieces[color][KING]) : (color == WHITE ? 4 : 60);
    uint64_t friendly_occ = (color == WHITE) ? obs.white_occ : obs.black_occ;
    uint64_t known_enemy_occ = (obs.white_occ | obs.black_occ) & visible_mask & ~friendly_occ;
    uint64_t assumed_occ = friendly_occ | known_enemy_occ;

    uint64_t king_shield_perimeter = king_attacks[my_k_sq] | knight_attacks[my_k_sq];
    uint64_t unobserved_perimeter = king_shield_perimeter & ~visible_mask;
    uint64_t enemy_half = (color == WHITE) ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;

    uint64_t suspected_attackers = deductions.candidate_attacker_origins[opp] | deductions.recent_capture_squares[opp];
    uint64_t infiltrating_threats = deductions.infiltrating_piece_mask[opp];
    uint64_t enemy_recent_caps = deductions.recent_capture_squares[opp];

    const int scout_sample_cap = std::min<int>(std::max(2, config.scout_sample_cap), config.belief_max_samples);
    auto scout_particles = sample_determinizations(obs, color, visible_mask, scout_sample_cap, ply_count, 0x9E3779B97F4A7C15ULL);
    auto risk_heatmap = compute_belief_heatmap(scout_particles, opp);
    Move test_m[MAX_MOVES];

    for (int sq : legal_scout_sqs) {
        ScoutAnalysis sa;
        sa.square = sq;
        sa.total_voi = 0;
        sa.new_tiles = 0;
        sa.scouts_king_perimeter = false;
        sa.under_threat = false;
        sa.targets_recent_capture_zone = false;

        int p_type = -1;
        for (int p = 0; p < 6; ++p) {
            if ((obs.pieces[color][p] >> sq) & 1ULL) { p_type = p; break; }
        }

        uint64_t vision = 0ULL;
        uint64_t attacks = 0ULL;

        if (p_type == BISHOP) { vision = attacks = get_bishop_vision(sq, assumed_occ); }
        else if (p_type == ROOK) { vision = attacks = get_rook_vision(sq, assumed_occ); }
        else if (p_type == QUEEN) { vision = attacks = get_queen_vision(sq, assumed_occ); }
        else if (p_type == KNIGHT) { vision = attacks = knight_attacks[sq]; }
        else if (p_type == KING) { vision = attacks = king_attacks[sq]; }
        else if (p_type == PAWN) {
            int push = (color == WHITE) ? sq + 8 : sq - 8;
            if (push >= 0 && push < 64) vision |= (1ULL << push);
            attacks = pawn_attacks[color][sq];
            vision |= attacks;
        }

        int m_cnt = generate_moves_for_square(obs, color, sq, test_m);
        uint64_t newly_illuminated = vision & ~visible_mask;
        sa.new_tiles = __builtin_popcountll(newly_illuminated);

        double voi = m_cnt * config.scout_mobility_weight;
        voi += sa.new_tiles * config.voi_new_tile;
        voi += expected_belief_reduction(scout_particles, sq, color, visible_mask) * config.scout_entropy_weight;
        voi += outcome_coupled_scout_utility(scout_particles, sq, color, visible_mask);

        uint64_t ray_scan = newly_illuminated;
        while (ray_scan) {
            int rsq = __builtin_ctzll(ray_scan);
            ray_scan &= ray_scan - 1;
            if (risk_heatmap[rsq] >= config.belief_heatmap_risk_floor) {
                voi += risk_heatmap[rsq] * (config.belief_heatmap_weight * config.scout_heatmap_scale);
            }
        }

        if (attacks & enemy_recent_caps) {
            voi += config.voi_capture_origin_inspection * 3.0;
            sa.targets_recent_capture_zone = true;
        }

        if (newly_illuminated & suspected_attackers) {
            voi += __builtin_popcountll(newly_illuminated & suspected_attackers) * config.voi_capture_origin_inspection;
            sa.targets_recent_capture_zone = true;
        }

        if (newly_illuminated == 0ULL && !(attacks & suspected_attackers)) {
            if (p_type == PAWN) voi -= 2500.0;
            else if (m_cnt <= 2) voi -= 1500.0;
            if (p_type == KNIGHT || p_type == BISHOP) voi -= 500.0;
        }

        if (newly_illuminated & infiltrating_threats) {
            voi += __builtin_popcountll(newly_illuminated & infiltrating_threats) * config.voi_advanced_target_inspection;
        }

        if (newly_illuminated & unobserved_perimeter) {
            voi += __builtin_popcountll(newly_illuminated & unobserved_perimeter) * config.voi_king_perimeter;
            sa.scouts_king_perimeter = true;
        }

        uint64_t king_corridors = get_queen_vision(my_k_sq, assumed_occ);
        if (vision & king_corridors) {
            voi += config.voi_king_defense + (config.voi_king_ray * config.scout_king_ray_scale);
        }

        if (vision & enemy_half) {
            voi += __builtin_popcountll(vision & enemy_half) * config.voi_enemy_half;
        }

        sa.total_voi = static_cast<int>(std::round(voi));
        analysis.push_back(sa);
    }
    return analysis;
}

void Simulator::record_piece_captured(int victim_sq, int victim_type, int victim_color) const {
    if (victim_type < 0 || victim_type > 5) return;
    int max_instances = (victim_type == PAWN) ? 8 : ((victim_type == QUEEN || victim_type == KING) ? 1 : 2);

    bool found_exact = false;
    for (int i = 0; i < max_instances; ++i) {
        if (deductions.tracked_pieces[victim_color][victim_type][i].is_alive &&
            deductions.tracked_pieces[victim_color][victim_type][i].last_known_sq == victim_sq) {
            deductions.tracked_pieces[victim_color][victim_type][i].is_alive = false;
            found_exact = true;
            break;
        }
    }
    if (!found_exact) {
        for (int i = 0; i < max_instances; ++i) {
            if (deductions.tracked_pieces[victim_color][victim_type][i].is_alive) {
                deductions.tracked_pieces[victim_color][victim_type][i].is_alive = false;
                break;
            }
        }
    }
}

} // namespace pomdp64