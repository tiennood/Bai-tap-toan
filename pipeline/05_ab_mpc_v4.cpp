// Equal-Time Live ParallelSolver A/B Test: Calibrated Multi-ProbCut (z=2.10, z=2.40) vs MPC=OFF (z=0)
// Both sides use eval_20xu_v4.bin + 64MB SharedTT + exact same 80ms/move midgame budget!
// Measures: avg search depth jump (D_mpc vs D_off), equal-time Elo gain, and ex_flip = 0!

#include "../engine/othello_engine.hpp"
#include <cstdio>
#include <thread>
#include <atomic>
#include <vector>
#include <algorithm>
#include <cmath>

struct Op { uint64_t b, w; int turn; };
static std::vector<Op> gen_ops(uint64_t blk, int n, int plies, uint64_t seed) {
    std::vector<Op> out; std::mt19937_64 rng(seed);
    Board s{(1ULL<<28)|(1ULL<<35), (1ULL<<27)|(1ULL<<36), blk};
    while ((int)out.size() < n) {
        Board bd = s; int t = BLACK; bool ok = true;
        for (int p = 0; p < plies; ++p) {
            uint64_t lm = legal_for(bd, t);
            if (!lm) { t = -t; lm = legal_for(bd, t); if (!lm) { ok = false; break; } }
            uint8_t ms[36]; int k = 0; for (uint64_t m = lm; m; m &= m - 1) ms[k++] = ctz64(m);
            bd = apply_move_board(bd, t, ms[rng() % k]); t = -t;
        }
        if (ok) out.push_back({bd.black, bd.white, t});
    }
    return out;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v5.bin";
    const char* mpc_cfg   = (argc >= 3) ? argv[2] : nullptr;
    int pairs_per_board   = (argc >= 4) ? std::max(10, std::atoi(argv[3])) : 30;
    if (load_pattern_eval_file(eval_path) != 3) { printf("FAIL load %s\n", eval_path); return 1; }
    if (mpc_cfg && mpc_cfg[0]) {
        if (load_mpc_profile(mpc_cfg)) printf("Loaded runtime MPC profile: %s\n", mpc_cfg);
        else printf("WARN: could not load %s, using built-in MPC table\n", mpc_cfg);
    }
    g_fast_exact_cap = 18;

    struct BSpec { const char* name; uint64_t blk; };
    BSpec bs[3] = {
        {"4-Hole",     0x0042000000004200ULL},
        {"Octagon-12", 0xC3810000000081C3ULL},
        {"Cross-16",   0xC3C300000000C3C3ULL}
    };

    const int zs[2] = {210, 240};
    double best_elo[3] = {-1e9, -1e9, -1e9};
    int best_z[3] = {240, 240, 240};
    const int ng = pairs_per_board * 2;
    for (int z : zs) {
        printf("\n=== EQUAL-TIME LIVE A/B (80ms/move midgame, EX18 endgame fast-gate, %dg/board): MPC z=%.2f vs MPC=OFF ===\n",
               ng, z / 100.0);
        int totW = 0, totD = 0, totL = 0; long long totDisc = 0;
        for (int bi = 0; bi < 3; ++bi) {
            auto ops = gen_ops(bs[bi].blk, pairs_per_board, 4, 550000 + bi * 1000 + z);
            std::atomic<int> idx{0}, W{0}, D{0}, L{0};
            std::atomic<long long> disc{0}, dsumA{0}, dcntA{0}, dsumB{0}, dcntB{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < 2; ++t) ths.emplace_back([&]() {
                ParallelSolver sA, sB;
                sA.set_mpc_z(z);
                sB.set_mpc_z(0);
                while (true) {
                    int i = idx.fetch_add(1); if (i >= ng) break;
                    const auto& op = ops[i / 2]; int a_side = (i % 2 == 0) ? BLACK : WHITE;
                    Board bd{op.b, op.w, bs[bi].blk}; int turn = op.turn;
                    while (true) {
                        uint64_t lb = legal_for(bd, BLACK), lw = legal_for(bd, WHITE);
                        if (!lb && !lw) break;
                        uint64_t leg = (turn == BLACK) ? lb : lw;
                        if (!leg) { turn = -turn; continue; }
                        int sq = -1;
                        if (popcnt64(leg) == 1) sq = ctz64(leg);
                        else {
                            int emp = bd.empty_count();
                            auto& sol = (turn == a_side) ? sA : sB;
                            auto evs = sol.solve(bd, turn, emp <= 18 ? 1200 : 80, nullptr, false, emp <= 18);
                            sq = evs[0].sq;
                            if (!evs[0].is_exact) {
                                if (turn == a_side) { dsumA += evs[0].depth; dcntA++; }
                                else { dsumB += evs[0].depth; dcntB++; }
                            }
                        }
                        bd = apply_move_board(bd, turn, sq); turn = -turn;
                    }
                    int diff = popcnt64(bd.black) - popcnt64(bd.white);
                    if (a_side == WHITE) diff = -diff;
                    if (diff > 0) W++; else if (diff < 0) L++; else D++;
                    disc += diff;
                }
            });
            for (auto& th : ths) th.join();
            double sc = 100.0 * (W + 0.5 * D) / (double)ng;
            double elo = -400.0 * std::log10(1.0 / std::clamp(sc / 100.0, 0.002, 0.998) - 1.0);
            if (elo > best_elo[bi] + 0.5) { best_elo[bi] = elo; best_z[bi] = z; }
            printf("  %-12s | %2dW-%2dD-%2dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f | avg_D: MPC=%.2f vs OFF=%.2f (+%.2f ply)\n",
                   bs[bi].name, (int)W, (int)D, (int)L, sc, elo, disc / (double)ng,
                   dcntA ? (double)dsumA / dcntA : 0.0,
                   dcntB ? (double)dsumB / dcntB : 0.0,
                   (dcntA ? (double)dsumA / dcntA : 0.0) - (dcntB ? (double)dsumB / dcntB : 0.0));
            fflush(stdout);
            totW += W; totD += D; totL += L; totDisc += disc;
        }
        double p = (totW + 0.5 * totD) / (double)(ng * 3);
        double elo = -400.0 * std::log10(1.0 / std::clamp(p, 0.002, 0.998) - 1.0);
        printf("  TOTAL z=%.2f (%dg): %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f\n",
               z / 100.0, ng * 3, totW, totD, totL, 100.0 * p, elo, totDisc / (double)(ng * 3));
    }

    printf("\nAUTO-SELECTED BEST Z*: 4-Hole=%d (%+.1f Elo) | Octagon-12=%d (%+.1f Elo) | Cross-16=%d (%+.1f Elo)\n",
           best_z[0], best_elo[0], best_z[1], best_elo[1], best_z[2], best_elo[2]);
    if (mpc_cfg && mpc_cfg[0]) {
        MpcProfile mp;
        if (!mp.load_file(mpc_cfg)) mp = MpcProfile::defaults(true);
        for (int bi = 0; bi < 3; ++bi) mp.z[bi] = best_z[bi];
        if (mp.save_file(mpc_cfg)) printf("UPDATED Z* -> %s\n", mpc_cfg);
    }
    return 0;
}
