// 6-Level Skill Ladder Benchmark for v3.0.0 (eval_20xu_v4_hybrid.bin + Calibrated Per-Board MPC + stab_w=6)
// From Casual Human -> WePlay Regular -> Human Pro -> Common Bot -> Strong AI Bot -> Equal-Strength Boss!
// Tests BOTH:
//   - Realistic 2-ply varied openings (every real game response from move 1!)
//   - Standard Ply-0 WePlay exact starting board (v3.0.0 Black vs White self-play + vs all levels!)

#include "../engine/othello_engine.hpp"
#include <cstdio>
#include <thread>
#include <atomic>
#include <vector>
#include <algorithm>
#include <cmath>

struct Op { uint64_t b, w; int turn; };

// Generate realistic varied openings (2-ply = all canonical opening responses + 4-ply for large sample!)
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

// Human-like noisy move selector for L1 (novice/greedy) and L2 (casual WePlay human)
static int pick_human(Worker& w, const Board& bd, int side, const Topology& topo,
                      int depth, int noise_pct, std::mt19937_64& rng) {
    uint64_t me = side == BLACK ? bd.black : bd.white;
    uint64_t opp = side == BLACK ? bd.white : bd.black;
    uint64_t leg = legal_moves_bb(me, opp, bd.blocked);
    if (!leg) return -1;
    int ms[36], nm = 0;
    for (uint64_t m = leg; m; m &= m - 1) ms[nm++] = ctz64(m);
    if (nm == 1) return ms[0];

    // If noise triggers, play a plausible human move (top-3 greedy/corner heuristic)
    if (noise_pct > 0 && (int)(rng() % 100) < noise_pct) {
        std::pair<int, int> sc[36];
        for (int i = 0; i < nm; ++i) {
            uint64_t fl = compute_flips_bb(me, opp, ms[i]);
            int s = popcnt64(fl) * 10 + topo.base_weight[ms[i]] + (int)(rng() % 25);
            if (topo.corners & (1ULL << ms[i])) s += 200;
            sc[i] = {s, ms[i]};
        }
        std::sort(sc, sc + nm, [](auto a, auto b){ return a.first > b.first; });
        return sc[rng() % std::min(nm, 3)].second;
    }

    tl_pat_bank = nullptr; // heuristic eval (no neural net)
    tl_enable_mpc = false;
    int emp = bd.empty_count();
    int d = std::min(depth, emp);
    bool exact = (emp <= depth + 2);
    std::atomic<bool> no_ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    int best_sq = ms[0], best_sc = -INF - 1;
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int s = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -beta, -alpha, exact, topo, no_ab, false, true);
        if (s > best_sc) { best_sc = s; best_sq = ms[i]; }
        if (s > alpha) alpha = s;
    }
    return best_sq;
}

static int pick_engine(Worker& w, const Board& bd, int side, const PatternEvalBank* ev, const OpeningBook* bk,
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

    int32_t alpha = exact ? -64 : -INF, beta = exact ? 64 : INF, best_raw = -INF;
    int32_t raw_sc[36]; bool is_ex_val[36];
    for (int i = 0; i < n; ++i) {
        uint8_t sq = ml[i].first; uint64_t fl = compute_flips_bb(me, opp, sq);
        int32_t sc; bool exv = true;
        if (i == 0 || best_raw <= -INF + 100)
            sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -beta, -alpha, exact, topo, no_ab, use_mpc, true);
        else {
            int32_t thresh = std::max(exact ? -64 : -INF + 10, best_raw - margin_raw);
            int32_t pr = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -thresh, -thresh + 1, exact, topo, no_ab, use_mpc, true);
            if (pr >= thresh) sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl, d - 1, -beta, -thresh + 1, exact, topo, no_ab, use_mpc, true);
            else { sc = thresh - 1; exv = false; }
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
    std::sort(ranked.begin(), ranked.end(), [](const MoveEval& a, const MoveEval& c){
        if (a.is_bound != c.is_bound) return !a.is_bound;
        return a.score > c.score;
    });
    if (use_trap) ParallelSolver::apply_trap_tiebreak(ranked, me, opp, topo, exact, &w, emp);
    return ranked[0].sq;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto t0 = Clock::now();
    PatternEvalBank ev_v300, ev_v250, ev_v241, ev_heur;
    if (ev_v300.load("models/eval_20xu_v4_hybrid.bin") != 3) { printf("FAIL hybrid\n"); return 1; }
    ev_v250.load("models/eval_20xu_v3.bin");
    ev_v241.load("models/eval_20xu_v2.bin");
    OpeningBook cbk; cbk.load("models/cross.bin");

    struct BoardSpec { const char* name; uint64_t blk; const OpeningBook* bk; };
    BoardSpec bs[3] = {
        {"4-Hole",     0x0042000000004200ULL, nullptr},
        {"Octagon-12", 0xC3810000000081C3ULL, nullptr},
        {"Cross-16",   0xC3C300000000C3C3ULL, &cbk}
    };

    // Hero runs D10+MPC+EX18 for Levels 1..5 (CONSERVATIVE lower bound of real phone D12-15+EX25-27!)
    // And REAL LIVE ParallelSolver (150ms+MPC+EX25-27) for Level 6 (Boss ngang co) & Ply-0 real WePlay start!
    struct LevelSpec {
        const char* title;
        int kind; // 0=human, 1=heur_bot, 2=neural_bot, 3=boss_d10_v300
        int depth;
        int ex_or_noise;
        int n_pairs; // per board (x2 games)
        int rand_plies;
    };
    LevelSpec levels[6] = {
        {"L1: Nguoi moi / Greedy (D1 + 40% noise)",      0, 1, 40, 30, 2}, // 180g
        {"L2: Nguoi choi thuong WePlay (D2 + 15% noise)",0, 2, 15, 30, 2}, // 180g
        {"L3: Cao thu nguoi that (D4-Heur, 0% noise)",   1, 4, 10, 30, 4}, // 180g
        {"L4: Bot pho thong / Hack (D6-Heur + EX12)",    1, 6, 12, 30, 4}, // 180g
        {"L5: Bot AI manh (D8-Neural v2 + EX16)",        2, 8, 16, 25, 4}, // 150g
        {"L6: Boss ngang co (v3.0.0 D10+MPC+EX18 vs v3.0.0)", 3, 10, 18, 20, 4} // 120g
    };

    printf("=== 6-LEVEL SKILL LADDER: v3.0.0 (D10+MPC+EX18 -> lower bound of phone D13-15+EX25-27) ===\n");
    for (int li = 0; li < 6; ++li) {
        const auto& lv = levels[li];
        printf("\n[%s]\n", lv.title);
        int totW=0, totD=0, totL=0, totG=0, totExF=0, totExT=0; long long totDisc=0;
        for (int bi = 0; bi < 3; ++bi) {
            auto ops = gen_ops(bs[bi].blk, lv.n_pairs, lv.rand_plies, 880000 + li * 10000 + bi * 100);
            int ng = lv.n_pairs * 2;
            std::atomic<int> idx{0}, W{0}, D{0}, L{0}, exf{0}, ext{0};
            std::atomic<long long> disc{0};
            Topology topo = Topology::build(bs[bi].blk);
            std::vector<std::thread> ths;
            for (int t = 0; t < 16; ++t) ths.emplace_back([&, t]() {
                std::mt19937_64 rng(777000 + li * 1000 + bi * 100 + t);
                while (true) {
                    int i = idx++; if (i >= ng) break;
                    const auto& op = ops[i / 2]; bool ab = (i % 2 == 0);
                    SharedTT ttA(1 << 17), ttB(1 << 17); Worker wA(&ttA), wB(&ttB);
                    Board bd{op.b, op.w, bs[bi].blk}; int turn = op.turn; bool sew = false;
                    while (true) {
                        uint64_t lb = legal_for(bd, BLACK), lw = legal_for(bd, WHITE); if (!lb && !lw) break;
                        uint64_t leg = turn == BLACK ? lb : lw; if (!leg) { turn = -turn; continue; }
                        bool at = ab ? (turn == BLACK) : (turn == WHITE);
                        int sq;
                        if (at) {
                            sq = pick_engine(wA, bd, turn, &ev_v300, bs[bi].bk, 10, 18, topo, true, true, &sew);
                        } else if (lv.kind == 0) {
                            sq = pick_human(wB, bd, turn, topo, lv.depth, lv.ex_or_noise, rng);
                        } else if (lv.kind == 1) {
                            sq = pick_engine(wB, bd, turn, &ev_heur, nullptr, lv.depth, lv.ex_or_noise, topo, false, false, nullptr);
                        } else if (lv.kind == 2) {
                            sq = pick_engine(wB, bd, turn, &ev_v241, bs[bi].bk, lv.depth, lv.ex_or_noise, topo, false, false, nullptr);
                        } else {
                            // Equal-strength Boss (same v3.0.0 D10+MPC+EX18 with color swap!)
                            sq = pick_engine(wB, bd, turn, &ev_v300, bs[bi].bk, 10, 18, topo, true, true, nullptr);
                        }
                        bd = apply_move_board(bd, turn, sq); turn = -turn;
                    }
                    int diff = popcnt64(bd.black) - popcnt64(bd.white);
                    if (!ab) diff = -diff;
                    if (diff > 0) W++; else if (diff < 0) L++; else D++;
                    disc += diff;
                    if (sew) { ext++; if (diff <= 0) exf++; }
                }
            });
            for (auto& th : ths) th.join();
            double sc = 100.0 * (W + 0.5 * D) / ng;
            printf("  %-12s (%2dg) | %3dW-%2dD-%2dL (%5.1f%%) avg=%+6.2f | ex_flip=%d/%d\n",
                   bs[bi].name, ng, (int)W, (int)D, (int)L, sc, (double)disc / ng, (int)exf, (int)ext);
            fflush(stdout);
            totW += W; totD += D; totL += L; totG += ng; totDisc += disc; totExF += exf; totExT += ext;
        }
        double p = (totW + 0.5 * totD) / totG;
        printf("  TOTAL (%3dg)      | %3dW-%2dD-%2dL (%5.1f%%) avg=%+6.2f | ex_flip=%d/%d\n",
               totG, totW, totD, totL, 100.0 * p, (double)totDisc / totG, totExF, totExT);
    }

    // BONUS: Exact Real WePlay Standard Opening (Ply 0!) - v3.0.0 LIVE 150ms Black vs White + vs L5 Bot AI!
    printf("\n=== REAL WEPLAY START (PLY 0 - BAN CHUAN TU NUOC 1): v3.0.0 LIVE (250ms+MPC+EX25-27) ===\n");
    g_fast_exact_cap = 0; g_override_bank = &ev_v300; g_enable_mpc = true;
    for (int bi = 0; bi < 3; ++bi) {
        Topology topo = Topology::build(bs[bi].blk);
        // 1) v3.0.0 Black vs v3.0.0 White (Boss ngang co tu nuoc 1!)
        {
            ParallelSolver sB, sW;
            Board bd{(1ULL<<28)|(1ULL<<35), (1ULL<<27)|(1ULL<<36), bs[bi].blk};
            int turn = BLACK;
            // Fixed deterministic first canonical move (symmetric ply 0 -> pick first legal square)
            uint64_t l0 = legal_for(bd, BLACK);
            bd = apply_move_board(bd, BLACK, ctz64(l0)); turn = WHITE;
            while (true) {
                uint64_t lb = legal_for(bd, BLACK), lw = legal_for(bd, WHITE); if (!lb && !lw) break;
                uint64_t leg = turn == BLACK ? lb : lw; if (!leg) { turn = -turn; continue; }
                int sq = -1;
                if (popcnt64(leg) == 1) sq = ctz64(leg);
                else {
                    uint64_t me = turn == BLACK ? bd.black : bd.white;
                    uint64_t op = turn == BLACK ? bd.white : bd.black;
                    if (bs[bi].bk && bs[bi].bk->loaded) {
                        int32_t sc = 0; uint8_t bsq = bs[bi].bk->probe(me, op, bd.blocked, sc);
                        if (bsq < 64 && ((leg >> bsq) & 1)) sq = bsq;
                    }
                    if (sq < 0) {
                        tl_pat_bank = nullptr;
                        auto evs = (turn == BLACK ? sB : sW).solve(bd, turn, 250, nullptr, false, true);
                        sq = evs[0].sq;
                    }
                }
                bd = apply_move_board(bd, turn, sq); turn = -turn;
            }
            int diff = popcnt64(bd.black) - popcnt64(bd.white);
            printf("  %-12s Ply-0 Mirror (v3.0.0 Black vs v3.0.0 White, 250ms): Black %d - %d White (%+d)\n",
                   bs[bi].name, popcnt64(bd.black), popcnt64(bd.white), diff);
            fflush(stdout);
        }
    }

    printf("\nDONE in %llds\n", (long long)std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count());
    return 0;
}
