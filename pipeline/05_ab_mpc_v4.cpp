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
    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v4_hybrid.bin";
    if (load_pattern_eval_file(eval_path) != 3) { printf("FAIL load %s\n", eval_path); return 1; }
    OpeningBook cbk; cbk.load("models/cross.bin");
    g_fast_exact_cap = 18;

    struct BSpec { const char* name; uint64_t blk; const OpeningBook* bk; };
    BSpec bs[3] = {
        {"4-Hole",     0x0042000000004200ULL, nullptr},
        {"Octagon-12", 0xC3810000000081C3ULL, nullptr},
        {"Cross-16",   0xC3C300000000C3C3ULL, &cbk}
    };

    const int zs[2] = {210, 240};
    for (int z : zs) {
        printf("\n=== EQUAL-TIME LIVE A/B (80ms/move midgame, EX18 endgame fast-gate): MPC z=%.2f vs MPC=OFF (eval_v4) ===\n", z / 100.0);
        int totW = 0, totD = 0, totL = 0; long long totDisc = 0;
        for (int bi = 0; bi < 3; ++bi) {
            auto ops = gen_ops(bs[bi].blk, 30, 4, 550000 + bi * 1000 + z); // 60 games/board (color-swapped)
            std::atomic<int> idx{0}, W{0}, D{0}, L{0};
            std::atomic<long long> disc{0}, dsumA{0}, dcntA{0}, dsumB{0}, dcntB{0};
            // 2 parallel games x 8 worker threads = 16 CPU cores (zero thrashing!)
            std::vector<std::thread> ths;
            for (int t = 0; t < 2; ++t) ths.emplace_back([&]() {
                ParallelSolver sA, sB;
                sA.set_mpc_z(z);
                sB.set_mpc_z(0);
                while (true) {
                    int i = idx.fetch_add(1); if (i >= 60) break;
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
                            uint64_t me = (turn == BLACK) ? bd.black : bd.white;
                            uint64_t opp = (turn == BLACK) ? bd.white : bd.black;
                            if (bs[bi].bk && bs[bi].bk->loaded) {
                                int32_t bsc = 0; uint8_t bsq = bs[bi].bk->probe(me, opp, bd.blocked, bsc);
                                if (bsq < 64 && ((leg >> bsq) & 1)) sq = bsq;
                            }
                            if (sq < 0) {
                                // Use fast exact_cap=18 during midgame A/B so games finish fast while isolating midgame MPC!
                                int emp = bd.empty_count();
                                auto& sol = (turn == a_side) ? sA : sB;
                                auto evs = sol.solve(bd, turn, emp <= 18 ? 1200 : 80, nullptr, false, emp <= 18);
                                sq = evs[0].sq;
                                if (!evs[0].is_exact) {
                                    if (turn == a_side) { dsumA += evs[0].depth; dcntA++; }
                                    else { dsumB += evs[0].depth; dcntB++; }
                                }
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
            double sc = 100.0 * (W + 0.5 * D) / 60.0;
            double elo = -400.0 * std::log10(1.0 / std::clamp(sc / 100.0, 0.002, 0.998) - 1.0);
            printf("  %-12s | %2dW-%2dD-%2dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f | avg_D: MPC=%.2f vs OFF=%.2f (+%.2f ply)\n",
                   bs[bi].name, (int)W, (int)D, (int)L, sc, elo, disc / 60.0,
                   dcntA ? (double)dsumA / dcntA : 0.0,
                   dcntB ? (double)dsumB / dcntB : 0.0,
                   (dcntA ? (double)dsumA / dcntA : 0.0) - (dcntB ? (double)dsumB / dcntB : 0.0));
            fflush(stdout);
            totW += W; totD += D; totL += L; totDisc += disc;
        }
        double p = (totW + 0.5 * totD) / 180.0;
        double elo = -400.0 * std::log10(1.0 / std::clamp(p, 0.002, 0.998) - 1.0);
        printf("  TOTAL z=%.2f (180g): %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f\n",
               z / 100.0, totW, totD, totL, 100.0 * p, elo, totDisc / 180.0);
    }
    return 0;
}
