/**
 * @file engine/src/bindings.cpp
 * @brief Pybind11 bindings exposing core threat diagnostics, full EngineConfig hyperparameters,
 *        and authoritative execution.
 */
#include <pybind11/pybind11.h> 
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "pomdp64.hpp"

namespace py = pybind11;
using namespace pomdp64;

py::array_t<int8_t> generate_observation_tensor(const GameState& state, uint64_t visible_mask) {
    std::vector<ssize_t> shape = {8, 8};
    auto result = py::array_t<int8_t>(shape);
    int8_t* ptr = static_cast<int8_t*>(result.request().ptr);
    std::fill(ptr, ptr + 64, -128);
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;  
        if ((visible_mask >> sq) & 1ULL) {
            int8_t token = 0; 
            for (int p = 0; p < 6; ++p) {
                if ((state.pieces[WHITE][p] >> sq) & 1ULL) { token = static_cast<int8_t>(p + 1); break; }
                if ((state.pieces[BLACK][p] >> sq) & 1ULL) { token = static_cast<int8_t>(-(p + 1)); break; }
            }
            ptr[(7 - r) * 8 + f] = token;
        }
    }
    return result;
}

PYBIND11_MODULE(pomdp64_engine, m) {
    py::class_<EngineConfig>(m, "EngineConfig")
        .def(py::init<>())
        .def_property("mat_vals",
            [](const EngineConfig& c) {
                return std::vector<int>(c.mat_vals, c.mat_vals + 5);
            },
            [](EngineConfig& c, const std::vector<int>& vals) {
                for (size_t i = 0; i < std::min<size_t>(5, vals.size()); ++i) c.mat_vals[i] = vals[i];
            })
        .def_property("pawn_rank_bonus",
            [](const EngineConfig& c) {
                return std::vector<int>(c.pawn_rank_bonus, c.pawn_rank_bonus + 8);
            },
            [](EngineConfig& c, const std::vector<int>& vals) {
                for (size_t i = 0; i < std::min<size_t>(8, vals.size()); ++i) c.pawn_rank_bonus[i] = vals[i];
            })
        // King Safety
        .def_readwrite("castling_incentive",             &EngineConfig::castling_incentive)
        .def_readwrite("center_king_penalty",            &EngineConfig::center_king_penalty)
        .def_readwrite("missing_shield_penalty",         &EngineConfig::missing_shield_penalty)
        .def_readwrite("open_file_king_penalty",         &EngineConfig::open_file_king_penalty)

        // VOI & Active Sensing
        .def_readwrite("voi_new_tile",                   &EngineConfig::voi_new_tile)
        .def_readwrite("voi_enemy_half",                 &EngineConfig::voi_enemy_half)
        .def_readwrite("voi_king_ray",                   &EngineConfig::voi_king_ray)
        .def_readwrite("voi_king_defense",               &EngineConfig::voi_king_defense)
        .def_readwrite("voi_king_perimeter",             &EngineConfig::voi_king_perimeter)
        .def_readwrite("scout_entropy_weight",           &EngineConfig::scout_entropy_weight)
        .def_readwrite("voi_capture_origin_inspection",  &EngineConfig::voi_capture_origin_inspection)
        .def_readwrite("voi_advanced_target_inspection", &EngineConfig::voi_advanced_target_inspection)
        .def_readwrite("scout_sample_cap",               &EngineConfig::scout_sample_cap)
        .def_readwrite("scout_divergence_cap",           &EngineConfig::scout_divergence_cap)
        .def_readwrite("scout_temperature",              &EngineConfig::scout_temperature)
        .def_readwrite("scout_mobility_weight",          &EngineConfig::scout_mobility_weight)
        .def_readwrite("scout_king_ray_scale",           &EngineConfig::scout_king_ray_scale)
        .def_readwrite("scout_heatmap_scale",            &EngineConfig::scout_heatmap_scale)

        // BSMCME / GRAVE / DCFR Search
        .def_readwrite("bsmcme_c",                       &EngineConfig::bsmcme_c)
        .def_readwrite("bsmcme_max_iterations",          &EngineConfig::bsmcme_max_iterations)
        .def_readwrite("bsmcme_rollout_depth",           &EngineConfig::bsmcme_rollout_depth)
        .def_readwrite("bsmcme_variance_pen",            &EngineConfig::bsmcme_variance_pen)
        .def_readwrite("dcfr_alpha",                     &EngineConfig::dcfr_alpha)
        .def_readwrite("dcfr_gamma",                     &EngineConfig::dcfr_gamma)
        .def_readwrite("dcfr_optimism",                  &EngineConfig::dcfr_optimism)
        .def_readwrite("purification_threshold",         &EngineConfig::purification_threshold)
        .def_readwrite("grave_ref_threshold",            &EngineConfig::grave_ref_threshold)
        .def_readwrite("rave_equiv_k",                   &EngineConfig::rave_equiv_k)

        // Tactical Horizon & Rollouts
        .def_readwrite("quiescence_depth",               &EngineConfig::quiescence_depth)
        .def_readwrite("quiescence_delta_margin",        &EngineConfig::quiescence_delta_margin)
        .def_readwrite("eval_tanh_scale",                &EngineConfig::eval_tanh_scale)
        .def_readwrite("rollout_history_prob",           &EngineConfig::rollout_history_prob)
        .def_readwrite("king_threat_extension",          &EngineConfig::king_threat_extension)

        // Auxiliary SIR Filter & Belief Diffusion
        .def_readwrite("belief_max_samples",             &EngineConfig::belief_max_samples)
        .def_readwrite("belief_max_attempt_factor",      &EngineConfig::belief_max_attempt_factor)
        .def_readwrite("belief_ledger_limit",            &EngineConfig::belief_ledger_limit)
        .def_readwrite("sir_bank_min",                   &EngineConfig::sir_bank_min)
        .def_readwrite("sir_bank_mid",                   &EngineConfig::sir_bank_mid)
        .def_readwrite("sir_bank_max",                   &EngineConfig::sir_bank_max)
        .def_readwrite("sir_resample_threshold",         &EngineConfig::sir_resample_threshold)
        .def_readwrite("sir_rejuv_divisor",              &EngineConfig::sir_rejuv_divisor)
        .def_readwrite("apf_mismatch_decay",             &EngineConfig::apf_mismatch_decay)
        .def_readwrite("obs_match_boost",                &EngineConfig::obs_match_boost)
        .def_readwrite("diffusion_base_steps",           &EngineConfig::diffusion_base_steps)
        .def_readwrite("diffusion_ply_divisor",          &EngineConfig::diffusion_ply_divisor)
        .def_readwrite("diffusion_knight_mult",          &EngineConfig::diffusion_knight_mult)
        .def_readwrite("diffusion_pawn_mult",            &EngineConfig::diffusion_pawn_mult)
        .def_readwrite("castle_sample_min_ply",          &EngineConfig::castle_sample_min_ply)

        // Heatmap & Visibility Asymmetry
        .def_readwrite("belief_heatmap_weight",          &EngineConfig::belief_heatmap_weight)
        .def_readwrite("belief_heatmap_major_multiplier",&EngineConfig::belief_heatmap_major_multiplier)
        .def_readwrite("belief_heatmap_king_multiplier", &EngineConfig::belief_heatmap_king_multiplier)
        .def_readwrite("belief_heatmap_risk_floor",      &EngineConfig::belief_heatmap_risk_floor)
        .def_readwrite("belief_high_value_likelihood",   &EngineConfig::belief_high_value_likelihood)
        .def_readwrite("exposure_penalty",               &EngineConfig::exposure_penalty)
        .def_readwrite("hidden_attack_bonus",            &EngineConfig::hidden_attack_bonus)
        .def("to_dict", [](const EngineConfig& c) {
            py::dict d;
            d["mat_vals"] = std::vector<int>(c.mat_vals, c.mat_vals + 5);
            d["pawn_rank_bonus"] = std::vector<int>(c.pawn_rank_bonus, c.pawn_rank_bonus + 8);
            d["castling_incentive"] = c.castling_incentive;
            d["center_king_penalty"] = c.center_king_penalty;
            d["missing_shield_penalty"] = c.missing_shield_penalty;
            d["open_file_king_penalty"] = c.open_file_king_penalty;
            d["voi_new_tile"] = c.voi_new_tile;
            d["voi_enemy_half"] = c.voi_enemy_half;
            d["voi_king_ray"] = c.voi_king_ray;
            d["voi_king_defense"] = c.voi_king_defense;
            d["voi_king_perimeter"] = c.voi_king_perimeter;
            d["scout_entropy_weight"] = c.scout_entropy_weight;
            d["voi_capture_origin_inspection"] = c.voi_capture_origin_inspection;
            d["voi_advanced_target_inspection"] = c.voi_advanced_target_inspection;
            d["scout_sample_cap"] = c.scout_sample_cap;
            d["scout_divergence_cap"] = c.scout_divergence_cap;
            d["scout_temperature"] = c.scout_temperature;
            d["scout_mobility_weight"] = c.scout_mobility_weight;
            d["scout_king_ray_scale"] = c.scout_king_ray_scale;
            d["scout_heatmap_scale"] = c.scout_heatmap_scale;
            d["bsmcme_c"] = c.bsmcme_c;
            d["bsmcme_max_iterations"] = c.bsmcme_max_iterations;
            d["bsmcme_rollout_depth"] = c.bsmcme_rollout_depth;
            d["bsmcme_variance_pen"] = c.bsmcme_variance_pen;
            d["dcfr_alpha"] = c.dcfr_alpha;
            d["dcfr_gamma"] = c.dcfr_gamma;
            d["dcfr_optimism"] = c.dcfr_optimism;
            d["purification_threshold"] = c.purification_threshold;
            d["grave_ref_threshold"] = c.grave_ref_threshold;
            d["rave_equiv_k"] = c.rave_equiv_k;
            d["quiescence_depth"] = c.quiescence_depth;
            d["quiescence_delta_margin"] = c.quiescence_delta_margin;
            d["eval_tanh_scale"] = c.eval_tanh_scale;
            d["rollout_history_prob"] = c.rollout_history_prob;
            d["king_threat_extension"] = c.king_threat_extension;
            d["belief_max_samples"] = c.belief_max_samples;
            d["belief_max_attempt_factor"] = c.belief_max_attempt_factor;
            d["belief_ledger_limit"] = c.belief_ledger_limit;
            d["sir_bank_min"] = c.sir_bank_min;
            d["sir_bank_mid"] = c.sir_bank_mid;
            d["sir_bank_max"] = c.sir_bank_max;
            d["sir_resample_threshold"] = c.sir_resample_threshold;
            d["sir_rejuv_divisor"] = c.sir_rejuv_divisor;
            d["apf_mismatch_decay"] = c.apf_mismatch_decay;
            d["obs_match_boost"] = c.obs_match_boost;
            d["diffusion_base_steps"] = c.diffusion_base_steps;
            d["diffusion_ply_divisor"] = c.diffusion_ply_divisor;
            d["diffusion_knight_mult"] = c.diffusion_knight_mult;
            d["diffusion_pawn_mult"] = c.diffusion_pawn_mult;
            d["castle_sample_min_ply"] = c.castle_sample_min_ply;
            d["belief_heatmap_weight"] = c.belief_heatmap_weight;
            d["belief_heatmap_major_multiplier"] = c.belief_heatmap_major_multiplier;
            d["belief_heatmap_king_multiplier"] = c.belief_heatmap_king_multiplier;
            d["belief_heatmap_risk_floor"] = c.belief_heatmap_risk_floor;
            d["belief_high_value_likelihood"] = c.belief_high_value_likelihood;
            d["exposure_penalty"] = c.exposure_penalty;
            d["hidden_attack_bonus"] = c.hidden_attack_bonus;
            return d;
        });

    py::class_<GameState>(m, "GameState")
        .def(py::init<>())
        .def(py::init<const GameState&>())
        .def_readwrite("metadata", &GameState::metadata)
        .def_readwrite("white_occ", &GameState::white_occ)
        .def_readwrite("black_occ", &GameState::black_occ)
        .def_property_readonly("total_occ", [](const GameState& s) { return s.white_occ | s.black_occ; })
        .def_property_readonly("turn", [](const GameState& s) { return static_cast<int>(s.metadata & 1ULL); })
        .def("get_raw_bits", [](const GameState& s) {
            std::vector<uint64_t> raw(13);
            int idx = 0;
            for (int c = 0; c < 2; ++c) {
                for (int p = 0; p < 6; ++p) {
                    raw[idx++] = s.pieces[c][p];
                }
            }
            raw[12] = s.metadata;
            return raw;
        });

    py::class_<Move>(m, "Move")
        .def(py::init<>())
        .def_readwrite("from_sq", &Move::from)
        .def_readwrite("to_sq", &Move::to)
        .def_readwrite("piece", &Move::piece)
        .def_readwrite("flag", &Move::flag);

    py::class_<MoveAnalysis>(m, "MoveAnalysis")
        .def_property_readonly("from_sq", [](const MoveAnalysis& a) { return a.move.from; })
        .def_property_readonly("to_sq",   [](const MoveAnalysis& a) { return a.move.to; })
        .def_property_readonly("piece",   [](const MoveAnalysis& a) { return a.move.piece; })
        .def_readonly("mean_score",               &MoveAnalysis::mean_score)
        .def_readonly("min_score",                &MoveAnalysis::min_score)
        .def_readonly("max_score",                &MoveAnalysis::max_score)
        .def_readonly("utility",                  &MoveAnalysis::utility)
        .def_readonly("rejected_king_danger",     &MoveAnalysis::rejected_king_danger)
        .def_readonly("rejected_hanging_major",   &MoveAnalysis::rejected_hanging_major)
        .def_readonly("lands_defended",           &MoveAnalysis::lands_defended)
        .def_readonly("captures_active_attacker", &MoveAnalysis::captures_active_attacker)
        .def_readonly("blocks_advanced_piece",    &MoveAnalysis::blocks_advanced_piece);

    py::class_<ScoutAnalysis>(m, "ScoutAnalysis")
        .def_readonly("square", &ScoutAnalysis::square)
        .def_readonly("total_voi", &ScoutAnalysis::total_voi)
        .def_readonly("new_tiles", &ScoutAnalysis::new_tiles)
        .def_readonly("scouts_king_perimeter", &ScoutAnalysis::scouts_king_perimeter)
        .def_readonly("under_threat", &ScoutAnalysis::under_threat)
        .def_readonly("targets_recent_capture_zone", &ScoutAnalysis::targets_recent_capture_zone);

    py::class_<DecisionDiagnostics>(m, "DecisionDiagnostics")
        .def_property_readonly("selected_action", [](const DecisionDiagnostics& d) {
            return d.selected_move.from * 64 + d.selected_move.to;
        })
        .def_readonly("candidates", &DecisionDiagnostics::candidates)
        .def_readonly("unobserved_attack_mask", &DecisionDiagnostics::unobserved_attack_mask)
        .def_property_readonly("candidate_attacker_origins_white", [](const DecisionDiagnostics& d){ return d.candidate_attacker_origins[WHITE]; })
        .def_property_readonly("candidate_attacker_origins_black", [](const DecisionDiagnostics& d){ return d.candidate_attacker_origins[BLACK]; })
        .def_property_readonly("recent_capture_squares_white",     [](const DecisionDiagnostics& d){ return d.recent_capture_squares[WHITE]; })
        .def_property_readonly("recent_capture_squares_black",     [](const DecisionDiagnostics& d){ return d.recent_capture_squares[BLACK]; })
        .def_property_readonly("infiltrating_piece_mask_white",    [](const DecisionDiagnostics& d){ return d.infiltrating_piece_mask[WHITE]; })
        .def_property_readonly("infiltrating_piece_mask_black",    [](const DecisionDiagnostics& d){ return d.infiltrating_piece_mask[BLACK]; })
        .def("get_belief_matrices", [](const DecisionDiagnostics& d) {
            std::vector<py::array_t<int8_t>> mats;
            for (const auto& state : d.belief_samples) {
                mats.push_back(generate_observation_tensor(state, ~0ULL));
            }
            return mats;
        });

    m.def("get_aggregated_risk_heatmap", [](const DecisionDiagnostics& d) {
        return std::vector<double>(d.aggregated_risk_heatmap.begin(), d.aggregated_risk_heatmap.end());
    });

    py::class_<Simulator>(m, "Simulator")
        .def(py::init<>())
        .def_readwrite("config", &Simulator::config)
        .def("reset_board", &Simulator::reset_board, py::call_guard<py::gil_scoped_release>())
        .def("reset_deduction", [](Simulator& self){ self.reset_deductions(); })
        .def("reset_deductions", [](Simulator& self){ self.reset_deductions(); })
        .def("attempt_move", &Simulator::attempt_move, py::call_guard<py::gil_scoped_release>())
        .def("execute_authoritative_move", &Simulator::execute_authoritative_move,
             py::arg("s"), py::arg("move"), py::arg("ply_count"),
             py::call_guard<py::gil_scoped_release>())
        .def("get_visibility_mask", &Simulator::get_visibility_mask, py::call_guard<py::gil_scoped_release>())
        .def("is_king_captured", &Simulator::is_king_captured, py::call_guard<py::gil_scoped_release>())
        .def("is_threefold_repetition", &Simulator::is_threefold_repetition, py::call_guard<py::gil_scoped_release>())
        .def("pass_turn", &Simulator::pass_turn, py::call_guard<py::gil_scoped_release>())
        .def("get_piece_counts", [](Simulator& self, const GameState& state, int color) {
            std::vector<int> counts(5);
            counts[0] = __builtin_popcountll(state.pieces[color][PAWN]);
            counts[1] = __builtin_popcountll(state.pieces[color][KNIGHT]);
            counts[2] = __builtin_popcountll(state.pieces[color][BISHOP]);
            counts[3] = __builtin_popcountll(state.pieces[color][ROOK]);
            counts[4] = __builtin_popcountll(state.pieces[color][QUEEN]);
            return counts;
        }, py::call_guard<py::gil_scoped_release>())
        .def("get_piece_type_at", [](Simulator& self, const GameState& state, int sq) {
            for (int p = 0; p < 6; ++p) {
                if ((state.pieces[WHITE][p] >> sq) & 1ULL) return p;
                if ((state.pieces[BLACK][p] >> sq) & 1ULL) return p;
            }
            return -1; 
        }, py::call_guard<py::gil_scoped_release>())
        .def("get_scouted_moves", [](Simulator& self, const GameState& state, int from_sq) {
            std::vector<Move> valid_moves;
            Move moves[MAX_MOVES];
            int color = static_cast<int>(state.metadata & 1ULL);
            int count = self.generate_moves_for_square(state, color, from_sq, moves);
            if (count == 0) return valid_moves;

            int active_piece_type = moves[0].piece;
            uint64_t sliding_vision_mask = ~0ULL;
            uint64_t current_occ = state.white_occ | state.black_occ;
            
            if (active_piece_type == BISHOP) sliding_vision_mask = self.get_bishop_vision(from_sq, current_occ);
            else if (active_piece_type == ROOK) sliding_vision_mask = self.get_rook_vision(from_sq, current_occ);
            else if (active_piece_type == QUEEN) sliding_vision_mask = self.get_queen_vision(from_sq, current_occ);

            for (int i = 0; i < count; ++i) {
                if (((sliding_vision_mask >> moves[i].to) & 1ULL) == 0) continue;
                GameState temp_state = state;
                if (self.attempt_move(temp_state, moves[i])) valid_moves.push_back(moves[i]);
            }
            std::sort(valid_moves.begin(), valid_moves.end(), [](const Move& a, const Move& b) { return a.to < b.to; });
            return valid_moves;
        }, py::call_guard<py::gil_scoped_release>())
        .def("select_ai_scout", &Simulator::select_ai_scout, 
             py::arg("s"), py::arg("color"), py::arg("visible_mask"), 
             py::arg("scouted_origins"), py::arg("legal_scout_sqs"), py::arg("ply_count") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("select_ai_move", &Simulator::select_ai_move, 
             py::arg("s"), py::arg("color"), py::arg("visible_mask"), 
             py::arg("legal_moves"), py::arg("depth"), py::arg("num_samples"), 
             py::arg("ply_count") = 0, py::arg("seed") = 0ULL,
             py::call_guard<py::gil_scoped_release>())
        .def("make_observation_state", &Simulator::make_observation_state,
             py::arg("true_state"), py::arg("observer_color"), py::arg("visible_mask"))
        .def("validate_observation_state", &Simulator::validate_observation_state,
             py::arg("observation_state"), py::arg("observer_color"), py::arg("visible_mask"))
        .def("analyze_ai_move", &Simulator::analyze_ai_move,
             py::arg("s"), py::arg("color"), py::arg("visible_mask"), 
             py::arg("legal_moves"), py::arg("depth"), py::arg("num_samples"), 
             py::arg("ply_count") = 0, py::arg("seed") = 0ULL,
             py::call_guard<py::gil_scoped_release>())
        .def("analyze_scouts", &Simulator::analyze_scouts,
             py::arg("s"), py::arg("color"), py::arg("visible_mask"),
             py::arg("legal_scout_sqs"), py::arg("ply_count") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("evaluate_state", &Simulator::evaluate_state, 
             py::arg("s"), py::arg("color"), py::arg("ply_count") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("register_observation_history", &Simulator::register_observation_history,
             py::arg("s"), py::arg("visible_mask"), py::arg("ply_count"),
             py::call_guard<py::gil_scoped_release>())
        .def("record_piece_captured", &Simulator::record_piece_captured,
             py::arg("victim_sq"), py::arg("victim_type"), py::arg("victim_color"),
             py::call_guard<py::gil_scoped_release>())
        .def("belief_state_valid", &Simulator::belief_state_valid,
             py::arg("candidate"), py::arg("observer_color"), py::arg("visible_mask"),
             py::call_guard<py::gil_scoped_release>())
        .def("retro_deduce_positions", &Simulator::retro_deduce_positions,
             py::arg("piece"), py::arg("color"), py::arg("from_sq"), py::arg("elapsed_plies"),
             py::arg("impossible_mask"), py::arg("known_occ"),
             py::call_guard<py::gil_scoped_release>());

    m.def("generate_observation_tensor", &generate_observation_tensor);
}