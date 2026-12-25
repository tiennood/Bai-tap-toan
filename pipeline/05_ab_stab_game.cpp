#include <cstdio>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>
#include <random>
#include <algorithm>
#define main othello_core_unused_main
#include "../engine/othello_engine.hpp"
#undef main

struct Op { uint64_t b, w; int side; };

static std::vector<Op> gen_openings(uint64_t blk, int n_pairs, uint64_t seed) {
    std::vector<Op> ops;
    std::mt19937_64 rng(seed);
    while ((int)ops.size() < n_pairs) {
        uint64_t b = (1ULL<<28)|(1ULL<<35), w = (1ULL<<27)|(1ULL<<36);
        int side = BLACK; bool ok = true;
        for (int p = 0; p < 4; ++p) {
            uint64_t me = side == BLACK ? b : w, op = side == BLACK ? w : b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm];
            uint64_t fl = compute_flips_bb(me, op, sq);
            if (side == BLACK) { b |= (1ULL<<sq)|fl; w ^= fl; } else { w |= (1ULL<<sq)|fl; b ^= fl; }
            side = -side;
        }
        if (ok) ops.push_back({b, w, side});
    }
    return ops;
}

static int pick_move_ab(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                        const PatternEvalBank* ev, const OpeningBook* bk, int depth, int ex_at, int stab_w) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) return ctz64(lm);
    if (bk) {
        int32_t bsc = 0;
        uint8_t bsq = bk->probe(me, opp, topo.blocked, bsc);
        if (bsq < 64 && (lm & (1ULL << bsq))) return bsq;
    }
    tl_pat_bank = ev;
    tl_stab_w = stab_w;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= ex_at);
    int d = exact ? emp : std::min(depth, emp - 1);
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    int ms[36], nm = 0;
    for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    int best_sq = ms[0], best_sc = -INF - 1;
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -beta, -alpha, exact, topo, ab, false, true);
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > alpha) alpha = sc;
    }
    return best_sq;
}

struct Res { int W, D, L; double avg; };
static Res run_match(uint64_t blk, const std::vector<Op>& ops,
                     const PatternEvalBank* eA, const OpeningBook* bkA, int dA, int exA, int swA,
                     const PatternEvalBank* eB, const OpeningBook* bkB, int dB, int exB, int swB) {
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0};
    std::atomic<long long> sum_diff{0};
    int total = (int)ops.size() * 2;
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) {
        ths.emplace_back([&]() {
            Worker wA, wB;
            while (true) {
                int idx = next++;
                if (idx >= total) break;
                const Op& op = ops[idx / 2];
                int a_color = (idx & 1) ? WHITE : BLACK;
                uint64_t b = op.b, wh = op.w;
                int side = op.side;
                for (int ply = 0; ply < 70; ++ply) {
                    uint64_t me = side == BLACK ? b : wh;
                    uint64_t o  = side == BLACK ? wh : b;
                    uint64_t lm = legal_moves_bb(me, o, blk);
                    if (!lm) { if (!legal_moves_bb(o, me, blk)) break; side = -side; continue; }
                    int sq = (side == a_color)
                        ? pick_move_ab(wA, me, o, topo, eA, bkA, dA, exA, swA)
                        : pick_move_ab(wB, me, o, topo, eB, bkB, dB, exB, swB);
                    uint64_t fl = compute_flips_bb(me, o, sq);
                    if (side == BLACK) { b |= (1ULL<<sq)|fl; wh ^= fl; }
                    else { wh |= (1ULL<<sq)|fl; b ^= fl; }
                    side = -side;
                }
                int diff = (a_color == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
                if (diff > 0) W++; else if (diff < 0) L++; else D++;
                sum_diff += diff;
            }
        });
    }
    for (auto& th : ths) th.join();
    return {W.load(), D.load(), L.load(), (double)sum_diff.load() / total};
}

int main() {
    PatternEvalBank v2, heur;
    v2.load("models/eval_20xu_v2.bin");
    OpeningBook cbk; cbk.load("models/cross.bin");
    uint64_t blks[3] = {0x0042000000004200ULL, 0xC3810000000081C3ULL, 0xC3C300000000C3C3ULL};
    const char* names[3] = {"4-Hole", "Octagon-12", "Cross-16"};
    const int sws[4] = {0, 6, 12, 22};

    for (int bi = 0; bi < 3; ++bi) {
        auto ops_d6 = gen_openings(blks[bi], 80, 314159 + bi * 1000);
        auto ops_h2 = gen_openings(blks[bi], 60, 271828 + bi * 1000);
        const OpeningBook* bk = (bi == 2) ? &cbk : nullptr;
        printf("=== %s ===\n", names[bi]);
        for (int sw : sws) {
            auto r1 = run_match(blks[bi], ops_d6, &v2, bk, 8, 16, sw, &heur, nullptr, 6, 12, 22);
            double sc1 = 100.0 * (r1.W + 0.5 * r1.D) / 160.0;
            if (sw == 22) {
                printf("  stab_w=%2d | vsD6(160g): %3dW-%2dD-%2dL (%5.1f%% avg=%+6.2f) | H2H vs w=22: baseline\n",
                       sw, r1.W, r1.D, r1.L, sc1, r1.avg);
            } else {
                auto r2 = run_match(blks[bi], ops_h2, &v2, bk, 8, 16, sw, &v2, bk, 8, 16, 22);
                double sc2 = 100.0 * (r2.W + 0.5 * r2.D) / 120.0;
                printf("  stab_w=%2d | vsD6(160g): %3dW-%2dD-%2dL (%5.1f%% avg=%+6.2f) | H2H vs w=22(120g): %3dW-%2dD-%2dL (%5.1f%% avg=%+5.2f)\n",
                       sw, r1.W, r1.D, r1.L, sc1, r1.avg, r2.W, r2.D, r2.L, sc2, r2.avg);
            }
            fflush(stdout);
        }
    }
    return 0;
}
