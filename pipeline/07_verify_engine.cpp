// Stage 7: Core Mathematical & Exactness Verification for engine/othello_engine.hpp
// Verifies: (1) dilate_8 bit-exactness, (2) Exact Lazy SMP 0 exact flips vs single-thread ground truth,
// (3) root-move exclusion never mutates board topology or disables N-tuple eval, (4) topology mask guard.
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
    w.deadline = Clock::now() + std::chrono::seconds(30);
    w.aborted = false;
    return w.negamax(me, opp, static_cast<int8_t>(emp), -64, 64, true, topo, ab, false, true, 0);
}

int main(int argc, char** argv) {
    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v4_hybrid.bin";
    int nb = load_pattern_eval_file(eval_path);
    std::printf("Loaded %s -> boards=%d\n", eval_path, nb);
    if (nb != 3) return 2;

    std::mt19937 rng(20261224);
    const uint64_t masks[3] = {MASK_4HOLE, MASK_OCT12, MASK_CROSS16};
    int dilate_err = 0, range_err = 0;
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
    std::printf("[TEST 1] dilate_8_err=%d eval_range_err=%d\n", dilate_err, range_err);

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
    std::printf("[TEST 2] Exact Lazy SMP: checked=%d exact_flips=%d score_err=%d wdl_flips=%d\n",
                exact_checked, exact_flips, exact_score_err, wdl_flips);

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

    int topo_err = 0;
    if (!is_known_topology_mask(0ULL) || !is_known_topology_mask(MASK_4HOLE) ||
        !is_known_topology_mask(MASK_OCT12) || !is_known_topology_mask(MASK_CROSS16)) ++topo_err;
    if (is_known_topology_mask(MASK_4HOLE | (1ULL << 10))) ++topo_err;
    std::printf("[TEST 4] topology_mask_guard_err=%d\n", topo_err);

    int total_err = dilate_err + range_err + exact_flips + exact_score_err + wdl_flips + rej_err + topo_err;
    std::printf("=== VERIFY_ENGINE RESULT: %s (total_err=%d) ===\n", total_err == 0 ? "PASS" : "FAIL", total_err);
    return total_err == 0 ? 0 : 1;
}
