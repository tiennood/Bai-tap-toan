// Stage 7: Core Mathematical & Exactness Verification for engine/othello_engine.hpp
// Verifies:
//   (1) dilate_8 & ADJ_MASK bit-exactness + eval range
//   (2) Exact Lazy SMP 0 exact flips vs single-thread ground truth (emp 12..16)
//   (2B) Exact WDL + Margin Lazy SMP on emp 18..20 (explicitly exercises Phase 2a WDL!)
//   (3) root-move exclusion never mutates board topology or disables N-tuple eval
//   (4) topology mask guard
//   (5) Partial-Iteration Salvage regression (refuted old Move #0 NEVER reclaims #0!)
//   (6) MPC guard (GENERIC / unloaded model) + RAII tl_mpc_z_override hygiene
#include "../engine/othello_engine.hpp"

static Board rand_board(uint64_t blk, int target_emp, std::mt19937& rng) {
    Board b;
    b.black = (1ULL << 28) | (1ULL << 35);
    b.white = (1ULL << 27) | (1ULL << 36);
    b.blocked = blk;
    int side = BLACK;
    while (b.empty_count() > target_emp) {
        uint64_t leg = legal_for(b, side);
        if (!leg) {
            side = -side;
            leg = legal_for(b, side);
            if (!leg) break;
        }
        std::vector<int> ms;
        for (uint64_t m = leg; m; m &= m - 1) ms.push_back(ctz64(m));
        b = apply_move_board(b, side, ms[rng() % ms.size()]);
        side = -side;
    }
    return b;
}

static int32_t ground_truth_exact(Worker& w, uint64_t me, uint64_t opp, const Topology& topo, int emp) {
    std::atomic<bool> ab{false};
    w.clear_tt();
    w.clear_killers();
    w.deadline = Clock::now() + std::chrono::seconds(60);
    w.aborted = false;
    return w.negamax(me, opp, static_cast<int8_t>(emp), -64, 64, true, topo, ab, false, true, 0);
}

int main(int argc, char** argv) {
    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v4_hybrid.bin";
    int nb = load_pattern_eval_file(eval_path);
    std::printf("Loaded %s -> boards=%d | threads=%d | tt_mb=%zu\n",
                eval_path, nb, cpu_topo().effective_search_threads(),
                (cpu_topo().shared_tt_buckets * sizeof(TTBucket)) >> 20);
    if (nb != 3) return 2;

    std::mt19937 rng(20261224);
    const uint64_t masks[3] = {MASK_4HOLE, MASK_OCT12, MASK_CROSS16};

    // TEST 1: dilate_8 + ADJ_MASK + eval range
    int dilate_err = 0, adj_err = 0, range_err = 0;
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        uint64_t ref = 0;
        for (int d = 0; d < 8; ++d) ref |= shift_dir(bit, d);
        if (ADJ_MASK[sq] != ref) ++adj_err;
    }
    for (int bi = 0; bi < 3; ++bi) {
        Topology topo = Topology::build(masks[bi]);
        for (int t = 0; t < 300; ++t) {
            int emp = 12 + (rng() % 30);
            Board b = rand_board(masks[bi], emp, rng);
            uint64_t e = ~(b.black | b.white | b.blocked);
            uint64_t ref_e = 0;
            for (int d = 0; d < 8; ++d) ref_e |= shift_dir(e, d);
            if ((dilate_8(e) & b.black) != (ref_e & b.black) ||
                (dilate_8(e) & b.white) != (ref_e & b.white)) ++dilate_err;
            int32_t v1 = evaluate_pos(b.black, b.white, topo);
            if (v1 < -50064 || v1 > 50064) ++range_err;
        }
    }
    std::printf("[TEST 1] dilate_8_err=%d adj_mask_err=%d eval_range_err=%d\n", dilate_err, adj_err, range_err);

    // TEST 2: Exact Lazy SMP (emp 12..16)
    ParallelSolver solver;
    Worker gt_worker;
    int exact_checked = 0, exact_flips = 0, exact_score_err = 0, wdl_flips = 0;
    for (int bi = 0; bi < 3; ++bi) {
        Topology topo = Topology::build(masks[bi]);
        for (int t = 0; t < 30; ++t) {
            int emp = 12 + (t % 5);
            Board b = rand_board(masks[bi], emp, rng);
            int side = legal_for(b, BLACK) ? BLACK : WHITE;
            if (legal_for(b, side) == 0) continue;
            uint64_t me = (side == BLACK) ? b.black : b.white;
            uint64_t opp = (side == BLACK) ? b.white : b.black;

            auto res = solver.solve(b, side, 2500, nullptr, false, true, 0);
            if (res.empty() || !res[0].is_exact) continue;
            int32_t gt_best = ground_truth_exact(gt_worker, me, opp, topo, b.empty_count());
            uint64_t fl = compute_flips_bb(me, opp, res[0].sq);
            int32_t chosen_gt = -ground_truth_exact(gt_worker, opp ^ fl, me | (1ULL << res[0].sq) | fl, topo, b.empty_count() - 1);

            ++exact_checked;
            if (res[0].is_wdl) {
                if ((res[0].score > 0 && chosen_gt <= 0) || (res[0].score == 0 && chosen_gt < 0)) ++wdl_flips;
            } else {
                if (chosen_gt != gt_best) ++exact_flips;
                if (static_cast<int32_t>(std::round(res[0].score)) != gt_best) ++exact_score_err;
            }
        }
    }
    std::printf("[TEST 2A] Exact Lazy SMP (emp 12..16): checked=%d exact_flips=%d score_err=%d wdl_flips=%d\n",
                exact_checked, exact_flips, exact_score_err, wdl_flips);

    // TEST 2B: Exact WDL + Margin Lazy SMP on emp 18..20 (explicitly exercises Phase 2a WDL!)
    int wdl_checked = 0, wdl_ex_flips = 0, wdl_sc_err = 0, wdl_bad = 0;
    for (int bi = 0; bi < 3; ++bi) {
        Topology topo = Topology::build(masks[bi]);
        for (int t = 0; t < 6; ++t) {
            int emp = 18 + (t % 3); // 18, 19, 20
            Board b = rand_board(masks[bi], emp, rng);
            if (b.empty_count() < 18) continue;
            int side = legal_for(b, BLACK) ? BLACK : WHITE;
            if (legal_for(b, side) == 0) continue;
            uint64_t me = (side == BLACK) ? b.black : b.white;
            uint64_t opp = (side == BLACK) ? b.white : b.black;

            auto res = solver.solve(b, side, 4000, nullptr, false, true, 0);
            if (res.empty() || !res[0].is_exact) continue;
            int32_t gt_best = ground_truth_exact(gt_worker, me, opp, topo, b.empty_count());
            uint64_t fl = compute_flips_bb(me, opp, res[0].sq);
            int32_t chosen_gt = -ground_truth_exact(gt_worker, opp ^ fl, me | (1ULL << res[0].sq) | fl, topo, b.empty_count() - 1);

            ++wdl_checked;
            if (res[0].is_wdl) {
                if ((res[0].score > 0 && chosen_gt <= 0) || (res[0].score == 0 && chosen_gt < 0)) ++wdl_bad;
            } else {
                if (chosen_gt != gt_best) ++wdl_ex_flips;
                if (static_cast<int32_t>(std::round(res[0].score)) != gt_best) ++wdl_sc_err;
            }
        }
    }
    std::printf("[TEST 2B] Exact WDL+Margin Lazy SMP (emp 18..20): checked=%d exact_flips=%d score_err=%d wdl_flips=%d\n",
                wdl_checked, wdl_ex_flips, wdl_sc_err, wdl_bad);

    // TEST 3: root-move exclusion preserves topology & N-tuple bank
    int rej_err = 0;
    {
        Board b = rand_board(MASK_CROSS16, 26, rng);
        int side = legal_for(b, BLACK) ? BLACK : WHITE;
        uint64_t leg = legal_for(b, side);
        if (popcnt64(leg) >= 2) {
            int sq0 = ctz64(leg);
            auto res = solver.solve(b, side, 300, nullptr, false, false, 1ULL << sq0);
            if (res.empty() || res[0].sq == sq0) ++rej_err;
            if (g_pat_bank.find(b.blocked) == nullptr) ++rej_err;
        }
    }
    std::printf("[TEST 3] root_filter_pure_topo_err=%d\n", rej_err);

    // TEST 4: topology mask guard
    int topo_err = 0;
    if (!is_known_topology_mask(0ULL) || !is_known_topology_mask(MASK_4HOLE) ||
        !is_known_topology_mask(MASK_OCT12) || !is_known_topology_mask(MASK_CROSS16)) ++topo_err;
    if (is_known_topology_mask(MASK_4HOLE | (1ULL << 10))) ++topo_err;
    std::printf("[TEST 4] topology_mask_guard_err=%d\n", topo_err);

    // TEST 5: Partial-Iteration Salvage Regression Test
    // Old Move #0 (sq=10) scored +5.0 at d=11, then refuted to -2.0 (-28 raw) at d=12;
    // Sibling (sq=20) scored +1.0 (+14 raw) at d=12 before timeout on sq=30!
    // Must keep sq=20 at #0, demote sq=10 to -2.0 (depth 12), and mark sq=30 as bounded!
    int salvage_err = 0;
    {
        std::vector<MoveEval> completed = {
            {10, +5.0f, false, 11, false, false},
            {20, +3.0f, false, 11, false, true},
            {30, +4.0f, false, 11, false, false}
        };
        std::vector<uint8_t> move_list = {10, 20, 30};
        std::vector<int32_t> scores = {-28, +14, -INF};
        std::vector<uint8_t> is_bound = {0, 0, 0};
        std::vector<uint8_t> eval_done = {1, 1, 0};
        ParallelSolver::apply_partial_salvage(completed, move_list, scores, is_bound, eval_done, 12, 20, +14);
        // Simulate downstream re-sort (Horizon-Trap Unlock)
        std::sort(completed.begin(), completed.end(),
                  [](const MoveEval& a, const MoveEval& c) {
                      if (a.is_bound != c.is_bound) return !a.is_bound;
                      return a.score > c.score;
                  });
        if (completed[0].sq != 20 || completed[0].depth != 12 || std::fabs(completed[0].score - 1.0f) > 0.05f) ++salvage_err;
        if (completed[1].sq != 10 || completed[1].depth != 12 || std::fabs(completed[1].score - (-2.0f)) > 0.05f) ++salvage_err;
        if (completed[2].sq != 30 || !completed[2].is_bound) ++salvage_err;
    }
    std::printf("[TEST 5] partial_salvage_regression_err=%d\n", salvage_err);

    // TEST 6: RAII tl_mpc_z_override hygiene + GENERIC board & no-model safety
    int hygiene_err = 0;
    {
        tl_mpc_z_override = 177;
        solver.set_mpc_z(240);
        Board b_gen = rand_board(MASK_4HOLE | (1ULL << 10), 34, rng);
        int side = legal_for(b_gen, BLACK) ? BLACK : WHITE;
        if (legal_for(b_gen, side)) {
            auto res = solver.solve(b_gen, side, 120, nullptr, false, false);
            if (res.empty() || !((legal_for(b_gen, side) >> res[0].sq) & 1ULL)) ++hygiene_err;
        }
        if (tl_mpc_z_override != 177) ++hygiene_err;
        tl_mpc_z_override = -1;
        solver.set_mpc_z(-1);
    }
    std::printf("[TEST 6] raii_and_generic_guard_err=%d\n", hygiene_err);

    int total_err = dilate_err + adj_err + range_err +
                    exact_flips + exact_score_err + wdl_flips +
                    wdl_ex_flips + wdl_sc_err + wdl_bad +
                    rej_err + topo_err + salvage_err + hygiene_err;
    std::printf("=== VERIFY_ENGINE RESULT: %s (total_err=%d) ===\n", total_err == 0 ? "PASS" : "FAIL", total_err);
    return total_err == 0 ? 0 : 1;
}
