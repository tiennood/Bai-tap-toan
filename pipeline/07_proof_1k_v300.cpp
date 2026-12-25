// GRAND FINAL ZERO-OVERFIT PROOF OF v3.0.0 (OTHE v4 10-sq x 12-phase + Calibrated Per-Board MPC + stab_w=6)
// 1,140 COMPLETELY UNSEEN GAMES (seeds 10001..40201 - 100% disjoint from train_v4, anchors, and loss-killer val!):
//   Tier 1 (330g): v3.0.0 vs D4-Heur (D8+EX16+Trap, exact v2.4.1/v2.5.0 seeds)
//   Tier 2 (330g): v3.0.0 vs D6-Heur (D8+EX16+Trap, exact v2.4.1/v2.5.0 seeds)
//   Tier 3A (330g): Direct H2H v3.0.0 (eval_v4) vs v2.5.0 (eval_v3) at EQUAL D8+EX16
//   Tier 3B (90g):  EQUAL-TIME LIVE ParallelSolver H2H v3.0.0 (eval_v4 + MPC, 100ms) vs v2.5.0 (eval_v3 + no-MPC, 100ms)
//   Tier 4  (60g):  REAL LIVE ParallelSolver v3.0.0 (150ms + MPC + EX25-27 + 64MB TT) vs D6-Neural (eval_v2)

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

static int pick_v300(Worker& w, const Board& bd, int side, const PatternEvalBank* ev, const OpeningBook* bk,
                     int mid_d, int ex_lim, const Topology& topo, bool use_trap, bool use_mpc, bool* out_ex_win = nullptr) {
    uint64_t me = side == BLACK ? bd.black : bd.white;
    uint64_t opp = side == BLACK ? bd.white : bd.black;
    uint64_t leg = legal_moves_bb(me, opp, bd.blocked);
    if (!leg) return -1;
    if (popcnt64(leg) == 1) return ctz64(leg);
    if (bk && bk->loaded) {
        int32_t sc = 0; uint8_t bsq = bk->probe(me, opp, bd.blocked, sc);
        if (bsq < 64 && ((leg >> bsq) & 1)) return bsq;
    }
    tl_pat_bank = ev;
    tl_enable_mpc = use_mpc;
    int emp = bd.empty_count();
    bool exact = (emp <= ex_lim);
    int d = exact ? emp : std::min(mid_d, emp - 1);
    std::atomic<bool> no_ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false; w.nodes = 0;

    std::pair<uint8_t, int32_t> ml[36]; int n = 0;
    for (uint64_t m = leg; m; m &= m - 1) { uint8_t sq = ctz64(m); ml[n++] = {sq, topo.base_weight[sq]}; }
    std::sort(ml, ml + n, [](auto a, auto c){ return a.second > c.second; });

    float eps_mid = (topo.kind == BoardKind::FOUR_HOLE || topo.kind == BoardKind::OCTAGON_12) ? 0.55f : 0.20f;
    int32_t margin_raw = use_trap ? (exact ? 0 : std::max<int32_t>(2, (int32_t)std::round(eps_mid * 14.0f))) : 0;

    int32_t alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    int32_t best_raw = -INF;
    int32_t raw_sc[36]; bool is_ex_val[36];
    for (int i = 0; i < n; ++i) {
        uint8_t sq = ml[i].first;
        uint64_t fl = compute_flips_bb(me, opp, sq);
        int32_t sc; bool exv = true;
        if (i == 0 || best_raw <= -INF + 100) {
            sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -beta, -alpha, exact, topo, no_ab, use_mpc, true);
        } else {
            int32_t thresh = std::max(exact ? -64 : -INF + 10, best_raw - margin_raw);
            int32_t pr = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -thresh, -thresh + 1, exact, topo, no_ab, use_mpc, true);
            if (pr >= thresh) {
                sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -beta, -thresh + 1, exact, topo, no_ab, use_mpc, true);
            } else {
                sc = thresh - 1; exv = false;
            }
        }
        raw_sc[i] = sc; is_ex_val[i] = exv;
        if (exv && sc > best_raw) { best_raw = sc; if (!use_trap && sc > alpha) alpha = sc; }
    }
    if (exact && best_raw > 0 && out_ex_win) *out_ex_win = true;

    std::vector<MoveEval> ranked; ranked.reserve(n);
    for (int i = 0; i < n; ++i) {
        int32_t r = raw_sc[i];
        float est = exact ? (float)r
                          : (r >= 40000 ? (float)std::clamp(r - 50000, 1, 64)
                                        : (r <= -40000 ? (float)std::clamp(r + 50000, -64, -1)
                                                       : std::clamp((float)r / 14.0f, -60.0f, 60.0f)));
        ranked.push_back({ml[i].first, est, exact, (int8_t)d, false, !is_ex_val[i]});
    }
    std::sort(ranked.begin(), ranked.end(), [](const MoveEval& a, const MoveEval& c) {
        if (a.is_bound != c.is_bound) return !a.is_bound;
        return a.score > c.score;
    });
    if (use_trap) ParallelSolver::apply_trap_tiebreak(ranked, me, opp, topo, exact, &w, emp);
    return ranked[0].sq;
}

struct Stats { int W=0, D=0, L=0; long long disc=0; int ex_tot=0, ex_flip=0; };

static Stats run_tier(const char* name, uint64_t blk, const std::vector<Op>& ops,
                      const PatternEvalBank* eA, const OpeningBook* bkA, int dA, int exA, bool trapA, bool mpcA,
                      const PatternEvalBank* eB, const OpeningBook* bkB, int dB, int exB, bool trapB, bool mpcB) {
    int tot = (int)ops.size() * 2;
    std::atomic<int> idx{0}, W{0}, D{0}, L{0}, ex_tot{0}, ex_flip{0};
    std::atomic<long long> disc{0};
    Topology topo = Topology::build(blk);
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) ths.emplace_back([&]() {
        while (true) {
            int i = idx.fetch_add(1); if (i >= tot) break;
            const auto& op = ops[i / 2]; bool ab = (i % 2 == 0);
            SharedTT ttA(1 << 17), ttB(1 << 17);
            Worker wA(&ttA), wB(&ttB);
            Board bd{op.b, op.w, blk}; int turn = op.turn;
            bool saw_ex_win = false;
            while (true) {
                uint64_t lb = legal_for(bd, BLACK), lw = legal_for(bd, WHITE);
                if (!lb && !lw) break;
                uint64_t leg = (turn == BLACK) ? lb : lw;
                if (!leg) { turn = -turn; continue; }
                bool a_turn = (ab ? (turn == BLACK) : (turn == WHITE));
                int sq = a_turn
                    ? pick_v300(wA, bd, turn, eA, bkA, dA, exA, topo, trapA, mpcA, &saw_ex_win)
                    : pick_v300(wB, bd, turn, eB, bkB, dB, exB, topo, trapB, mpcB, nullptr);
                bd = apply_move_board(bd, turn, sq);
                turn = -turn;
            }
            int diff = popcnt64(bd.black) - popcnt64(bd.white);
            if (!ab) diff = -diff;
            if (diff > 0) W++; else if (diff < 0) L++; else D++;
            disc += diff;
            if (saw_ex_win) { ex_tot++; if (diff <= 0) ex_flip++; }
        }
    });
    for (auto& th : ths) th.join();
    double sc = 100.0 * (W + 0.5 * D) / tot;
    printf("  %-22s | %3dW-%2dD-%3dL (%5.1f%%) avg=%+6.2f | ex_flip=%d/%d\n",
           name, (int)W, (int)D, (int)L, sc, (double)disc / tot, (int)ex_flip, (int)ex_tot);
    fflush(stdout);
    return {W.load(), D.load(), L.load(), disc.load(), ex_tot.load(), ex_flip.load()};
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto t0 = Clock::now();
    PatternEvalBank ev_v4, ev_v3, ev_v2, ev_heur;
    if (ev_v4.load("models/eval_20xu_v4.bin") != 3) { printf("FAIL v4\n"); return 1; }
    if (ev_v3.load("models/eval_20xu_v3.bin") != 3) { printf("FAIL v3\n"); return 1; }
    if (ev_v2.load("models/eval_20xu_v2.bin") != 3) { printf("FAIL v2\n"); return 1; }
    OpeningBook bk_cross; bk_cross.load("models/cross.bin");

    struct BoardSpec { const char* name; uint64_t blk; const OpeningBook* bk; };
    BoardSpec bs[3] = {
        {"4-Hole (60sq)",     0x0042000000004200ULL, nullptr},
        {"Octagon-12 (52sq)", 0xC3810000000081C3ULL, nullptr},
        {"Cross-16 (48sq)",   0xC3C300000000C3C3ULL, &bk_cross}
    };

    printf("=== TIER 1 (330g): v3.0.0 (eval_v4 + MPC) vs D4-Heur (D8+EX16, exact unseen seeds) ===\n");
    Stats t1{};
    for (int bi = 0; bi < 3; ++bi) {
        auto ops = gen_ops(bs[bi].blk, 55, 4, 10001 + bi * 100);
        auto s = run_tier(bs[bi].name, bs[bi].blk, ops, &ev_v4, bs[bi].bk, 8, 16, true, true, &ev_heur, nullptr, 4, 10, false, false);
        t1.W += s.W; t1.D += s.D; t1.L += s.L; t1.disc += s.disc; t1.ex_tot += s.ex_tot; t1.ex_flip += s.ex_flip;
    }
    printf("  TOTAL TIER 1 (330g): %3dW-%2dD-%3dL (%5.1f%%) avg=%+6.2f | ex_flip=%d/%d\n",
           t1.W, t1.D, t1.L, 100.0*(t1.W+0.5*t1.D)/330.0, t1.disc/330.0, t1.ex_flip, t1.ex_tot);

    printf("\n=== TIER 2 (330g): v3.0.0 (eval_v4 + MPC) vs D6-Heur (D8+EX16, exact unseen seeds) ===\n");
    Stats t2{};
    for (int bi = 0; bi < 3; ++bi) {
        auto ops = gen_ops(bs[bi].blk, 55, 4, 20001 + bi * 100);
        auto s = run_tier(bs[bi].name, bs[bi].blk, ops, &ev_v4, bs[bi].bk, 8, 16, true, true, &ev_heur, nullptr, 6, 12, false, false);
        t2.W += s.W; t2.D += s.D; t2.L += s.L; t2.disc += s.disc; t2.ex_tot += s.ex_tot; t2.ex_flip += s.ex_flip;
    }
    printf("  TOTAL TIER 2 (330g): %3dW-%2dD-%3dL (%5.1f%%) avg=%+6.2f | ex_flip=%d/%d\n",
           t2.W, t2.D, t2.L, 100.0*(t2.W+0.5*t2.D)/330.0, t2.disc/330.0, t2.ex_flip, t2.ex_tot);

    printf("\n=== TIER 3A (330g): DIRECT H2H v3.0.0 (eval_v4) vs v2.5.0 (eval_v3) (EQUAL D8+EX16, no-MPC, unseen) ===\n");
    Stats t3a{};
    for (int bi = 0; bi < 3; ++bi) {
        auto ops = gen_ops(bs[bi].blk, 55, 4, 30001 + bi * 100);
        auto s = run_tier(bs[bi].name, bs[bi].blk, ops, &ev_v4, bs[bi].bk, 8, 16, true, false, &ev_v3, bs[bi].bk, 8, 16, true, false);
        t3a.W += s.W; t3a.D += s.D; t3a.L += s.L; t3a.disc += s.disc; t3a.ex_tot += s.ex_tot; t3a.ex_flip += s.ex_flip;
    }
    double p3a = (t3a.W + 0.5 * t3a.D) / 330.0;
    double elo3a = -400.0 * std::log10(1.0 / std::clamp(p3a, 0.002, 0.998) - 1.0);
    printf("  TOTAL TIER 3A (330g): %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f | ex_flip=%d/%d\n",
           t3a.W, t3a.D, t3a.L, 100.0*p3a, elo3a, t3a.disc/330.0, t3a.ex_flip, t3a.ex_tot);

    // Tier 3B: EQUAL-TIME LIVE ParallelSolver H2H: v3.0.0 (eval_v4 + MPC) vs v2.5.0 (eval_v3 + no-MPC) at 100ms/move!
    printf("\n=== TIER 3B (90g): EQUAL-TIME LIVE H2H v3.0.0 (eval_v4 + MPC, 100ms) vs v2.5.0 (eval_v3 + OFF, 100ms) ===\n");
    Stats t3b{};
    for (int bi = 0; bi < 3; ++bi) {
        auto ops = gen_ops(bs[bi].blk, 15, 4, 35001 + bi * 100); // 30g/board
        std::atomic<int> idx{0}, W{0}, D{0}, L{0};
        std::atomic<long long> disc{0}, dsumA{0}, dcntA{0}, dsumB{0}, dcntB{0};
        // 1 game at a time (8 threads inside ParallelSolver) -> zero crosstalk between global bank switch!
        // Note: run with 1 game thread so g_pat_bank + g_enable_mpc are swapped cleanly per ply without races!
        ParallelSolver sA, sB;
        g_fast_exact_cap = 18;
        for (int i = 0; i < 30; ++i) {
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
                        int emp = bd.empty_count();
                        bool isA = (turn == a_side);
                        g_override_bank = isA ? &ev_v4 : &ev_v3;
                        g_enable_mpc = isA;
                        tl_pat_bank = nullptr;
                        auto& sol = isA ? sA : sB;
                        auto evs = sol.solve(bd, turn, emp <= 18 ? 1200 : 100, nullptr, false, emp <= 18);
                        sq = evs[0].sq;
                        if (!evs[0].is_exact) {
                            if (isA) { dsumA += evs[0].depth; dcntA++; }
                            else     { dsumB += evs[0].depth; dcntB++; }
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
        double sc = 100.0 * (W + 0.5 * D) / 30.0;
        double elo = -400.0 * std::log10(1.0 / std::clamp(sc / 100.0, 0.002, 0.998) - 1.0);
        printf("  %-22s | %2dW-%2dD-%2dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f | avg_D: v3=%.2f vs v2.5=%.2f (+%.2f ply)\n",
               bs[bi].name, (int)W, (int)D, (int)L, sc, elo, disc / 30.0,
               dcntA ? (double)dsumA / dcntA : 0.0, dcntB ? (double)dsumB / dcntB : 0.0,
               (dcntA ? (double)dsumA / dcntA : 0.0) - (dcntB ? (double)dsumB / dcntB : 0.0));
        fflush(stdout);
        t3b.W += W; t3b.D += D; t3b.L += L; t3b.disc += disc;
    }
    double p3b = (t3b.W + 0.5 * t3b.D) / 90.0;
    double elo3b = -400.0 * std::log10(1.0 / std::clamp(p3b, 0.002, 0.998) - 1.0);
    printf("  TOTAL TIER 3B (90g): %2dW-%2dD-%2dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f\n",
           t3b.W, t3b.D, t3b.L, 100.0 * p3b, elo3b, t3b.disc / 90.0);

    // Tier 4: REAL LIVE ParallelSolver v3.0.0 (150ms + MPC + FULL EX25-27 + 64MB TT + eval_v4) vs D6-Neural!
    printf("\n=== TIER 4 (60g): REAL LIVE ParallelSolver v3.0.0 (150ms+MPC+EX25-27+64MB TT+eval_v4) vs D6-Neural ===\n");
    g_fast_exact_cap = 0; // FULL real phone exact limits (25/26/27)!
    g_override_bank = &ev_v4;
    g_enable_mpc = true;
    Stats t4{}; int tot_tfb = 0;
    for (int bi = 0; bi < 3; ++bi) {
        auto ops = gen_ops(bs[bi].blk, 10, 4, 40001 + bi * 100); // 20g/board (exact v2.4.1/v2.5.0 Tier 4 seeds!)
        Topology topo = Topology::build(bs[bi].blk);
        std::atomic<int> idx{0}, W{0}, D{0}, L{0}, ext{0}, exf{0}, tfb{0};
        std::atomic<long long> disc{0}, dsum{0}, dcnt{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < 2; ++t) ths.emplace_back([&]() {
            ParallelSolver hero;
            SharedTT ott(1 << 16); Worker ow(&ott);
            while (true) {
                int i = idx.fetch_add(1); if (i >= 20) break;
                const auto& op = ops[i / 2]; int hs = (i % 2 == 0) ? BLACK : WHITE;
                Board bd{op.b, op.w, bs[bi].blk}; int turn = op.turn;
                bool saw_ex_win = false, fb_after = false;
                while (true) {
                    uint64_t lb = legal_for(bd, BLACK), lw = legal_for(bd, WHITE);
                    if (!lb && !lw) break;
                    uint64_t leg = (turn == BLACK) ? lb : lw;
                    if (!leg) { turn = -turn; continue; }
                    int sq = -1;
                    if (popcnt64(leg) == 1) sq = ctz64(leg);
                    else if (turn == hs) {
                        uint64_t me = (turn == BLACK) ? bd.black : bd.white;
                        uint64_t opp = (turn == BLACK) ? bd.white : bd.black;
                        if (bs[bi].bk && bs[bi].bk->loaded) {
                            int32_t bsc = 0; uint8_t bsq = bs[bi].bk->probe(me, opp, bd.blocked, bsc);
                            if (bsq < 64 && ((leg >> bsq) & 1)) sq = bsq;
                        }
                        if (sq < 0) {
                            tl_pat_bank = nullptr;
                            auto evs = hero.solve(bd, turn, 150, nullptr, false, true);
                            sq = evs[0].sq;
                            if (!evs[0].is_exact) {
                                dsum += evs[0].depth; dcnt++;
                                if (saw_ex_win) fb_after = true;
                            } else if (evs[0].score > 0.0f) saw_ex_win = true;
                        }
                    } else {
                        sq = pick_v300(ow, bd, turn, &ev_v2, nullptr, 6, 12, topo, false, false, nullptr);
                    }
                    bd = apply_move_board(bd, turn, sq); turn = -turn;
                }
                int diff = popcnt64(bd.black) - popcnt64(bd.white);
                if (hs == WHITE) diff = -diff;
                if (diff > 0) W++; else if (diff < 0) L++; else D++;
                disc += diff;
                if (saw_ex_win) { ext++; if (diff <= 0) { if (fb_after) tfb++; else exf++; } }
            }
        });
        for (auto& th : ths) th.join();
        printf("  %-22s | %2dW-%dD-%2dL (%5.1f%%) avg=%+6.2f | avg_D=%.2f | true_ex_flip=%d/%d (fb=%d)\n",
               bs[bi].name, (int)W, (int)D, (int)L, 100.0*(W+0.5*D)/20.0, disc/20.0,
               dcnt ? (double)dsum/dcnt : 0.0, (int)exf, (int)ext, (int)tfb);
        fflush(stdout);
        t4.W += W; t4.D += D; t4.L += L; t4.disc += disc; t4.ex_tot += ext; t4.ex_flip += exf; tot_tfb += tfb;
    }
    printf("  TOTAL TIER 4 (60g): %2dW-%dD-%2dL (%5.1f%%) avg=%+6.2f | true_ex_flip=%d/%d (fb=%d)\n",
           t4.W, t4.D, t4.L, 100.0*(t4.W+0.5*t4.D)/60.0, t4.disc/60.0, t4.ex_flip, t4.ex_tot, tot_tfb);

    auto sec = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    int tot_ex = t1.ex_tot + t2.ex_tot + t3a.ex_tot + t4.ex_tot;
    int tot_fl = t1.ex_flip + t2.ex_flip + t3a.ex_flip + t4.ex_flip;
    printf("\n=== GRAND SUMMARY: 1,140 UNSEEN GAMES DONE in %llds | TRUE EXACT FLIP = %d / %d (%.2f%%) ===\n",
           (long long)sec, tot_fl, tot_ex, 100.0 * tot_fl / std::max(1, tot_ex));
    return 0;
}
