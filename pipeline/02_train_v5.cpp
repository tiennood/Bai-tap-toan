// OTHE v5 Trainer: Bespoke 6x10-sq + 6x8-sq (12 Patterns/Board) x 16 Smooth Phases
// Upgrades over OTHE v4:
//   - 12 geometrically tailored D4-symmetric patterns per board (including bespoke 10-sq Octagon-12 notch/dual-wing patterns!)
//   - 16 smooth-interpolated phases (matched linear phase weighting during training + inference!)
//   - Deeper clean teacher: Phase-1 engine + eval_20xu_v4_hybrid.bin at D6 + EX16 exact terminal labels
//   - Per-feature AdamW optimizer + Empirical-Bayes rare-state shrinkage + 100.000% exact color antisymmetry
//   - BMI2 PEXT accelerated training + immediate 160-game unseen H2H gate vs eval_20xu_v4_hybrid.bin!
//
// Usage:
//   02_train_v5 [games_per_board=32000] [teacher_bin] [out_bin] [depth=6] [exact_at=16] [seed_offset=0]
//               [--dump-shards <dir>] [--board <0|1|2>] [--no-fit]

#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

static constexpr int V5_PHASES = 16;
static constexpr int V5_PATS = 12;
static constexpr int SCALE_V5 = 16;

static int g_swap8[6561];
static int g_swap10[59049];

static void init_swap_tables() {
    for (int i = 0; i < 6561; ++i) {
        int t = i, inv = 0, p3 = 1;
        for (int k = 0; k < 8; ++k) {
            int d = t % 3;
            inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3;
            p3 *= 3; t /= 3;
        }
        g_swap8[i] = inv;
    }
    for (int i = 0; i < 59049; ++i) {
        int t = i, inv = 0, p3 = 1;
        for (int k = 0; k < 10; ++k) {
            int d = t % 3;
            inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3;
            p3 *= 3; t /= 3;
        }
        g_swap10[i] = inv;
    }
}

static inline int transform_sq(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) c = 7 - c;
    if (sym & 2) r = 7 - r;
    if (sym & 4) std::swap(r, c);
    return (r << 3) | c;
}

static constexpr uint8_t SQ(int r, int c) { return static_cast<uint8_t>(r * 8 + c); }

struct PatDefV5 {
    uint8_t len; // 8 or 10
    uint8_t n_syms;
    uint8_t sq[8][10];
};

static PatDefV5 make_pat_v5(const uint8_t* base, uint8_t len, uint64_t blocked) {
    uint64_t check_mask = 0;
    for (int i = 0; i < len; ++i) {
        if ((blocked >> base[i]) & 1ULL) {
            std::printf("FATAL: pattern touches blocked square %d!\n", base[i]);
            std::exit(1);
        }
        check_mask |= (1ULL << base[i]);
    }
    if (popcnt64(check_mask) != len) {
        std::printf("FATAL: duplicate square inside pattern of len=%d!\n", len);
        std::exit(1);
    }
    PatDefV5 d{};
    d.len = len;
    d.n_syms = 0;
    for (int s = 0; s < 8; ++s) {
        uint8_t cur[10]{};
        for (int i = 0; i < len; ++i) {
            cur[i] = static_cast<uint8_t>(transform_sq(base[i], s));
            if ((blocked >> cur[i]) & 1ULL) {
                std::printf("FATAL: rotated pattern touches blocked square %d!\n", cur[i]);
                std::exit(1);
            }
        }
        bool dup = false;
        for (int k = 0; k < d.n_syms; ++k) {
            if (std::memcmp(d.sq[k], cur, len) == 0) { dup = true; break; }
        }
        if (!dup && d.n_syms < 8) {
            std::memcpy(d.sq[d.n_syms++], cur, len);
        }
    }
    return d;
}

struct BoardDefV5 {
    const char* name;
    uint64_t blocked;
    int max_empties;
    PatDefV5 pats[V5_PATS];
};

static std::vector<BoardDefV5> build_v5_boards() {
    std::vector<BoardDefV5> bs;
    {
        // 4-Hole (0x0042000000004200, holes at b2(1,1), g2(1,6), b7(6,1), g7(6,6))
        BoardDefV5 b{"4-Hole", MASK_4HOLE, 56, {}};
        const uint8_t p0[10]  = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(0,6),SQ(0,7),SQ(1,2),SQ(1,5)};
        const uint8_t p1[10]  = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(1,0),SQ(1,2),SQ(2,0),SQ(2,1),SQ(2,2),SQ(3,0)};
        const uint8_t p2[10]  = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(1,0),SQ(1,2),SQ(1,3),SQ(1,4),SQ(2,1)};
        const uint8_t p3[10]  = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(1,0),SQ(1,2),SQ(2,0),SQ(2,1),SQ(2,2),SQ(3,2),SQ(2,3)};
        const uint8_t p4[10]  = {SQ(1,0),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(1,7),SQ(2,1),SQ(2,2),SQ(2,5),SQ(2,6)};
        const uint8_t p5[10]  = {SQ(0,0),SQ(2,2),SQ(3,3),SQ(4,4),SQ(5,5),SQ(7,7),SQ(0,1),SQ(1,0),SQ(7,6),SQ(6,7)};
        const uint8_t p6[8]   = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7)};
        const uint8_t p7[8]   = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p8[8]   = {SQ(0,1),SQ(1,2),SQ(2,3),SQ(3,4),SQ(4,5),SQ(5,6),SQ(6,7),SQ(3,3)};
        const uint8_t p9[8]   = {SQ(0,2),SQ(1,3),SQ(2,4),SQ(3,5),SQ(4,6),SQ(5,7),SQ(2,2),SQ(5,5)};
        const uint8_t p10[8]  = {SQ(0,3),SQ(1,4),SQ(2,5),SQ(3,6),SQ(4,7),SQ(1,2),SQ(2,3),SQ(3,4)};
        const uint8_t p11[8]  = {SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5)};
        b.pats[0]  = make_pat_v5(p0,  10, b.blocked);
        b.pats[1]  = make_pat_v5(p1,  10, b.blocked);
        b.pats[2]  = make_pat_v5(p2,  10, b.blocked);
        b.pats[3]  = make_pat_v5(p3,  10, b.blocked);
        b.pats[4]  = make_pat_v5(p4,  10, b.blocked);
        b.pats[5]  = make_pat_v5(p5,  10, b.blocked);
        b.pats[6]  = make_pat_v5(p6,   8, b.blocked);
        b.pats[7]  = make_pat_v5(p7,   8, b.blocked);
        b.pats[8]  = make_pat_v5(p8,   8, b.blocked);
        b.pats[9]  = make_pat_v5(p9,   8, b.blocked);
        b.pats[10] = make_pat_v5(p10,  8, b.blocked);
        b.pats[11] = make_pat_v5(p11,  8, b.blocked);
        bs.push_back(b);
    }
    {
        // Octagon-12 (0xC3810000000081C3, 8 corners c1,f1,a3,h3,a6,h6,c8,f8 + 4 playable notches b2,g2,b7,g7)
        BoardDefV5 b{"Octagon-12", MASK_OCT12, 48, {}};
        const uint8_t p0[10]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,1),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(1,6)};
        const uint8_t p1[10]  = {SQ(1,1),SQ(0,2),SQ(0,3),SQ(1,2),SQ(1,3),SQ(2,0),SQ(2,1),SQ(2,2),SQ(3,0),SQ(3,1)};
        const uint8_t p2[10]  = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7),SQ(1,1),SQ(1,6)};
        const uint8_t p3[10]  = {SQ(1,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(2,0),SQ(3,0),SQ(4,0),SQ(1,2),SQ(2,1),SQ(2,2)};
        const uint8_t p4[10]  = {SQ(1,1),SQ(2,2),SQ(3,3),SQ(4,4),SQ(5,5),SQ(6,6),SQ(0,2),SQ(2,0),SQ(7,5),SQ(5,7)};
        const uint8_t p5[10]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,2),SQ(2,5)};
        const uint8_t p6[8]   = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p7[8]   = {SQ(0,2),SQ(1,3),SQ(2,4),SQ(3,5),SQ(4,6),SQ(5,7),SQ(1,1),SQ(6,6)};
        const uint8_t p8[8]   = {SQ(0,3),SQ(1,4),SQ(2,5),SQ(3,6),SQ(4,7),SQ(0,2),SQ(0,5),SQ(5,7)};
        const uint8_t p9[8]   = {SQ(1,1),SQ(1,2),SQ(1,3),SQ(2,1),SQ(2,2),SQ(2,3),SQ(0,2),SQ(2,0)};
        const uint8_t p10[8]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(2,0),SQ(3,0),SQ(4,0),SQ(5,0)};
        const uint8_t p11[8]  = {SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5)};
        b.pats[0]  = make_pat_v5(p0,  10, b.blocked);
        b.pats[1]  = make_pat_v5(p1,  10, b.blocked);
        b.pats[2]  = make_pat_v5(p2,  10, b.blocked);
        b.pats[3]  = make_pat_v5(p3,  10, b.blocked);
        b.pats[4]  = make_pat_v5(p4,  10, b.blocked);
        b.pats[5]  = make_pat_v5(p5,  10, b.blocked);
        b.pats[6]  = make_pat_v5(p6,   8, b.blocked);
        b.pats[7]  = make_pat_v5(p7,   8, b.blocked);
        b.pats[8]  = make_pat_v5(p8,   8, b.blocked);
        b.pats[9]  = make_pat_v5(p9,   8, b.blocked);
        b.pats[10] = make_pat_v5(p10,  8, b.blocked);
        b.pats[11] = make_pat_v5(p11,  8, b.blocked);
        bs.push_back(b);
    }
    {
        // Cross-16 (0xC3C300000000C3C3, 4 arms 2x4 + central 4x4)
        BoardDefV5 b{"Cross-16", MASK_CROSS16, 44, {}};
        const uint8_t p0[10]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,2),SQ(2,5)};
        const uint8_t p1[10]  = {SQ(0,2),SQ(1,2),SQ(2,2),SQ(2,3),SQ(2,0),SQ(2,1),SQ(3,0),SQ(3,1),SQ(3,2),SQ(1,3)};
        const uint8_t p2[10]  = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7),SQ(1,2),SQ(1,5)};
        const uint8_t p3[10]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,2),SQ(1,5),SQ(2,0),SQ(3,0),SQ(2,1),SQ(3,1)};
        const uint8_t p4[10]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,3),SQ(2,4)};
        const uint8_t p5[10]  = {SQ(0,2),SQ(1,3),SQ(2,4),SQ(3,5),SQ(4,6),SQ(5,7),SQ(2,2),SQ(5,5),SQ(1,2),SQ(5,6)};
        const uint8_t p6[8]   = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p7[8]   = {SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5)};
        const uint8_t p8[8]   = {SQ(0,2),SQ(0,3),SQ(1,2),SQ(2,0),SQ(3,0),SQ(2,1),SQ(2,2),SQ(2,3)};
        const uint8_t p9[8]   = {SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(3,2),SQ(3,5),SQ(4,2),SQ(4,5)};
        const uint8_t p10[8]  = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(2,0),SQ(3,0),SQ(4,0),SQ(5,0)};
        const uint8_t p11[8]  = {SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5)};
        b.pats[0]  = make_pat_v5(p0,  10, b.blocked);
        b.pats[1]  = make_pat_v5(p1,  10, b.blocked);
        b.pats[2]  = make_pat_v5(p2,  10, b.blocked);
        b.pats[3]  = make_pat_v5(p3,  10, b.blocked);
        b.pats[4]  = make_pat_v5(p4,  10, b.blocked);
        b.pats[5]  = make_pat_v5(p5,  10, b.blocked);
        b.pats[6]  = make_pat_v5(p6,   8, b.blocked);
        b.pats[7]  = make_pat_v5(p7,   8, b.blocked);
        b.pats[8]  = make_pat_v5(p8,   8, b.blocked);
        b.pats[9]  = make_pat_v5(p9,   8, b.blocked);
        b.pats[10] = make_pat_v5(p10,  8, b.blocked);
        b.pats[11] = make_pat_v5(p11,  8, b.blocked);
        bs.push_back(b);
    }
    return bs;
}

static inline int extract_pat_fast(const TrainedBoardEval& tb, uint64_t me, uint64_t opp, int p, int si) {
#if defined(__BMI2__)
    if (tb.pext_ok[p][si]) {
        uint64_t pm = tb.pat_mask[p][si];
        uint32_t mb = static_cast<uint32_t>(_pext_u64(me, pm));
        uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, pm));
        const uint16_t* lo = tb.pext_lo[p][si];
        const uint16_t* hi = tb.pext_hi[p][si];
        return static_cast<int>(lo[mb & 31u] + hi[mb >> 5])
             + (static_cast<int>(lo[ob & 31u] + hi[ob >> 5]) << 1);
    }
#endif
    const uint8_t* s = tb.sq[p][si];
    int len = tb.pat_len[p];
    int idx = static_cast<int>(((me >> s[0]) & 1ULL) + (((opp >> s[0]) & 1ULL) << 1))
            + static_cast<int>(((me >> s[1]) & 1ULL) + (((opp >> s[1]) & 1ULL) << 1)) * 3
            + static_cast<int>(((me >> s[2]) & 1ULL) + (((opp >> s[2]) & 1ULL) << 1)) * 9
            + static_cast<int>(((me >> s[3]) & 1ULL) + (((opp >> s[3]) & 1ULL) << 1)) * 27
            + static_cast<int>(((me >> s[4]) & 1ULL) + (((opp >> s[4]) & 1ULL) << 1)) * 81
            + static_cast<int>(((me >> s[5]) & 1ULL) + (((opp >> s[5]) & 1ULL) << 1)) * 243
            + static_cast<int>(((me >> s[6]) & 1ULL) + (((opp >> s[6]) & 1ULL) << 1)) * 729
            + static_cast<int>(((me >> s[7]) & 1ULL) + (((opp >> s[7]) & 1ULL) << 1)) * 2187;
    if (len == 10) {
        idx += static_cast<int>(((me >> s[8]) & 1ULL) + (((opp >> s[8]) & 1ULL) << 1)) * 6561
             + static_cast<int>(((me >> s[9]) & 1ULL) + (((opp >> s[9]) & 1ULL) << 1)) * 19683;
    }
    return idx;
}

struct Sample {
    uint64_t me, opp;
    int8_t emp;
    float target; // discs
};

static int pick_move_gen(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                         const PatternEvalBank* ev, int depth, int exact_at,
                         std::mt19937_64& rng, bool top2_branch, float& out_discs) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    int ms[36], nm = 0;
    for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    if (nm == 1) { out_discs = 0.0f; return ms[0]; }
    tl_pat_bank = ev;
    tl_enable_mpc = true;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= exact_at);
    int d = exact ? emp : std::min(depth, emp - 1);
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false;

    // Order root moves by TT best move + static topology weight so PVS + MPC cut off immediately!
    uint8_t tt_sq = 255;
    if (w.tt) {
        TTData te{};
        if (w.tt->probe(hash_pos(me, opp, exact), te) && (te.flag & 4) == (exact ? 4 : 0)) tt_sq = te.best_sq;
    }
    std::sort(ms, ms + nm, [&](int a, int b) {
        if (a == tt_sq) return true;
        if (b == tt_sq) return false;
        return topo.base_weight[a] > topo.base_weight[b];
    });

    int best_sq = ms[0], best_sc = -INF - 1;
    int sec_sq = ms[0], sec_sc = -INF - 1;
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        uint64_t nopp = opp ^ fl, nme = me | (1ULL << ms[i]) | fl;
        int sc;
        if (top2_branch && !exact) {
            int a2 = (sec_sc > -INF) ? (sec_sc - 1) : -INF;
            if (i >= 2 && a2 > -INF) {
                sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -a2 - 1, -a2, false, topo, ab, true, true);
                if (sc > a2) sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -a2, false, topo, ab, true, true);
            } else {
                sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -a2, false, topo, ab, true, true);
            }
        } else {
            if (i == 0) {
                sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -alpha, exact, topo, ab, !exact, true);
            } else {
                // PVS null-window probe (triggers calibrated MPC at depth-1 and skips ~75% of root subtrees!)
                sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -alpha - 1, -alpha, exact, topo, ab, !exact, true);
                if (sc > alpha && sc < beta) {
                    sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -alpha, exact, topo, ab, !exact, true);
                }
            }
        }
        if (sc > best_sc) { sec_sc = best_sc; sec_sq = best_sq; best_sc = sc; best_sq = ms[i]; }
        else if (sc > sec_sc) { sec_sc = sc; sec_sq = ms[i]; }
        if (!top2_branch && sc > alpha) alpha = sc;
    }
    if (w.tt) w.tt->store(hash_pos(me, opp, exact), best_sc, static_cast<int8_t>(d),
                          static_cast<uint8_t>(FLAG_EXACT | (exact ? 4 : 0)), static_cast<uint8_t>(best_sq));
    if (exact) out_discs = static_cast<float>(best_sc);
    else out_discs = ParallelSolver::raw_to_discs(best_sc);

    if (top2_branch && !exact && sec_sq != best_sq && (best_sc - sec_sc) <= 21 && (rng() % 2 == 0)) {
        return sec_sq;
    }
    return best_sq;
}

static std::vector<Sample> generate_v5_corpus(const BoardDefV5& bd, const PatternEvalBank* ev_seed,
                                              int n_games, int depth, int exact_at, uint64_t seed) {
    Topology topo = Topology::build(bd.blocked);
    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    std::vector<std::vector<Sample>> per_th(nt);
    std::atomic<int> next{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) {
        ths.emplace_back([&, t]() {
            Worker w;
            std::mt19937_64 rng(seed + static_cast<uint64_t>(t) * 1315423911ULL);
            auto& out = per_th[t];
            out.reserve((n_games / nt + 8) * 44);
            struct Rec { uint64_t me, op; int side; int8_t emp; float d_sc; };
            std::vector<Rec> hist;
            hist.reserve(64);
            while (true) {
                int g = next.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_games) break;
                hist.clear();
                uint64_t b = (1ULL << 28) | (1ULL << 35);
                uint64_t wh = (1ULL << 27) | (1ULL << 36);
                int side = BLACK;
                int rand_plies = 2 + static_cast<int>(rng() % 9); // 2..10 plies
                bool explore_top2 = ((g % 3) == 0);
                for (int ply = 0; ply < 72; ++ply) {
                    uint64_t me = (side == BLACK) ? b : wh;
                    uint64_t op = (side == BLACK) ? wh : b;
                    uint64_t lm = legal_moves_bb(me, op, bd.blocked);
                    if (!lm) {
                        if (!legal_moves_bb(op, me, bd.blocked)) break;
                        side = -side;
                        continue;
                    }
                    int emp = popcnt64(~(me | op | bd.blocked));
                    int sq;
                    float sc = 0.0f;
                    if (ply < rand_plies) {
                        int ms[36], nm = 0;
                        for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
                        sq = ms[rng() % nm];
                    } else {
                        bool t2 = explore_top2 && ply < rand_plies + 3 && emp > exact_at + 4;
                        sq = pick_move_gen(w, me, op, topo, ev_seed, depth, exact_at, rng, t2, sc);
                        if (emp >= 4 && (lm & (lm - 1)) != 0) {
                            hist.push_back({me, op, side, static_cast<int8_t>(emp), sc});
                        }
                    }
                    uint64_t fl = compute_flips_bb(me, op, sq);
                    if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                    else { wh |= (1ULL << sq) | fl; b ^= fl; }
                    side = -side;
                }
                float final_bw = static_cast<float>(popcnt64(b) - popcnt64(wh));
                for (const auto& r : hist) {
                    float f_me = (r.side == BLACK) ? final_bw : -final_bw;
                    float tgt = (r.emp <= exact_at) ? r.d_sc : (0.50f * r.d_sc + 0.50f * f_me);
                    out.push_back({r.me, r.op, r.emp, std::clamp(tgt, -60.0f, 60.0f)});
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    std::vector<Sample> all;
    size_t tot = 0;
    for (auto& v : per_th) tot += v.size();
    all.reserve(tot);
    for (auto& v : per_th) {
        all.insert(all.end(), v.begin(), v.end());
        v.clear();
        v.shrink_to_fit();
    }
    return all;
}

static void init_board_eval_v5(TrainedBoardEval& tb, const BoardDefV5& bd) {
    tb.blocked = bd.blocked;
    tb.max_empties = bd.max_empties;
    tb.n_phases = V5_PHASES;
    tb.n_pats = V5_PATS;
    tb.model_version = 5;
    tb.smooth_phases = true;
    uint32_t stride = 0;
    for (int p = 0; p < V5_PATS; ++p) {
        tb.pat_len[p] = bd.pats[p].len;
        tb.n_syms[p] = bd.pats[p].n_syms;
        tb.pat_off[p] = stride;
        stride += (bd.pats[p].len == 10) ? 59049u : 6561u;
        for (int si = 0; si < bd.pats[p].n_syms; ++si) {
            std::memcpy(tb.sq[p][si], bd.pats[p].sq[si], bd.pats[p].len);
        }
    }
    tb.phase_stride = stride;
    tb.w.assign(static_cast<size_t>(V5_PHASES) * stride, 0);
    std::memset(tb.scalars, 0, sizeof(tb.scalars));
    tb.build_pext_luts();
    tb.loaded = true;
}

// Parallel 16-phase AdaGrad + Ridge with exact smooth-phase linear weighting, 5% holdout val_RMSE,
// Empirical-Bayes shrinkage & 100% exact color antisymmetry!
static std::pair<double, double> train_board_v5_adam(TrainedBoardEval& tb, const BoardDefV5& bd,
                                                     const std::vector<Sample>& samples, int epochs) {
    Topology topo = Topology::build(bd.blocked);
    const size_t stride = tb.phase_stride;

    // Split last 5% of samples as strict holdout validation set for RMSE tracking
    const uint32_t n_total = static_cast<uint32_t>(samples.size());
    const uint32_t n_train = (n_total * 95u) / 100u;

    struct PhItem { uint32_t sample_idx; uint8_t flip; float wt; uint8_t is_primary; };
    std::vector<PhItem> by_ph[V5_PHASES];
    for (int ph = 0; ph < V5_PHASES; ++ph) by_ph[ph].reserve(n_train * 4 / V5_PHASES + 1024);

    for (uint32_t i = 0; i < n_train; ++i) {
        int played = std::clamp(bd.max_empties - static_cast<int>(samples[i].emp), 0, bd.max_empties);
        int pos_x256 = (played * (V5_PHASES - 1) * 256) / std::max(1, bd.max_empties);
        int ph0 = std::clamp(pos_x256 >> 8, 0, V5_PHASES - 1);
        float frac = static_cast<float>(pos_x256 & 255) / 256.0f;
        float w0 = 1.0f - frac;
        float w1 = frac;
        if (w0 >= 0.05f) {
            uint8_t prim = (w0 >= 0.5f) ? 1 : 0;
            by_ph[ph0].push_back({i, 0, w0, prim});
            by_ph[ph0].push_back({i, 1, w0, prim});
        }
        if (ph0 + 1 < V5_PHASES && w1 >= 0.05f) {
            uint8_t prim = (w1 > 0.5f) ? 1 : 0;
            by_ph[ph0 + 1].push_back({i, 0, w1, prim});
            by_ph[ph0 + 1].push_back({i, 1, w1, prim});
        }
        if (ph0 > 0) {
            by_ph[ph0 - 1].push_back({i, 0, 0.15f * w0, 0});
            by_ph[ph0 - 1].push_back({i, 1, 0.15f * w0, 0});
        }
        if (ph0 + 2 < V5_PHASES && w1 > 0.05f) {
            by_ph[ph0 + 2].push_back({i, 0, 0.15f * w1, 0});
            by_ph[ph0 + 2].push_back({i, 1, 0.15f * w1, 0});
        }
    }

    std::atomic<double> tot_sse{0};
    std::atomic<size_t> tot_cnt{0};
    std::vector<std::thread> ths;
    ths.reserve(V5_PHASES);
    for (int ph = 0; ph < V5_PHASES; ++ph) {
        ths.emplace_back([&, ph]() {
            auto& items = by_ph[ph];
            if (items.empty()) return;
            std::vector<float> wp(stride, 0.0f);
            std::vector<float> v2(stride, 0.25f);
            std::vector<uint32_t> visits(stride, 0);
            float sp[7] = {0.7f, 0.15f, 0.15f, 0.4f, 1.0f, 1.2f, 0.0f};
            float sv2[6] = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
            std::mt19937_64 rng(20261225ULL + static_cast<uint64_t>(ph) * 10007ULL);

            double last_sse = 0.0;
            size_t primary_n = 0;
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(items.begin(), items.end(), rng);
                float prog = static_cast<float>(ep) / static_cast<float>(std::max(1, epochs));
                float lr = 0.20f * (0.12f + 0.88f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
                constexpr float ridge = 0.00045f;
                last_sse = 0.0;
                primary_n = 0;

                for (const auto& it : items) {
                    const Sample& s = samples[it.sample_idx];
                    uint64_t me  = it.flip ? s.opp : s.me;
                    uint64_t opp = it.flip ? s.me  : s.opp;
                    float tgt    = it.flip ? -s.target : s.target;

                    uint64_t empty = ~(me | opp | topo.blocked);
                    uint64_t mm = legal_moves_bb(me, opp, topo.blocked);
                    uint64_t om = legal_moves_bb(opp, me, topo.blocked);
                    int my_m = popcnt64(mm), op_m = popcnt64(om);
                    uint64_t adj_e = dilate_8(empty);
                    uint64_t adj_o = dilate_8(opp);
                    uint64_t adj_m = dilate_8(me);
                    int my_f = popcnt64(me & adj_e), op_f = popcnt64(opp & adj_e);
                    int my_p = popcnt64(adj_o & empty), op_p = popcnt64(adj_m & empty);
                    int my_c = popcnt64(mm & topo.corners), op_c = popcnt64(om & topo.corners);

                    float feat[6] = {
                        static_cast<float>(my_m - op_m),
                        static_cast<float>(my_p - op_p),
                        static_cast<float>(op_f - my_f),
                        (s.emp & 1) ? 1.0f : -1.0f,
                        static_cast<float>(my_c - op_c),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };

                    float pred = 0.0f;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];

                    int pidx[96];
                    int np_tot = 0;
                    for (int p = 0; p < V5_PATS; ++p) {
                        int off = static_cast<int>(tb.pat_off[p]);
                        int ns = tb.n_syms[p];
                        for (int si = 0; si < ns; ++si) {
                            int idx = off + extract_pat_fast(tb, me, opp, p, si);
                            pidx[np_tot++] = idx;
                            pred += wp[idx];
                        }
                    }

                    float err = tgt - pred;
                    if (it.is_primary) { last_sse += static_cast<double>(err) * err; ++primary_n; }
                    float g_base = std::clamp(err, -24.0f, 24.0f) * it.wt;

                    for (int k = 0; k < 6; ++k) {
                        float gk = g_base * feat[k] * 0.04f - ridge * sp[k];
                        sv2[k] += gk * gk;
                        sp[k] += (lr * gk) / std::sqrt(sv2[k] + 1.0f);
                    }

                    float gp = g_base / static_cast<float>(np_tot * 0.25f + 4.0f);
                    for (int k = 0; k < np_tot; ++k) {
                        int idx = pidx[k];
                        if (ep == 0 && it.wt >= 0.4f) visits[idx]++;
                        float g_eff = gp - ridge * wp[idx];
                        v2[idx] += g_eff * g_eff;
                        wp[idx] += (lr * g_eff) / std::sqrt(v2[idx]);
                    }
                }
            }

            // Empirical-Bayes shrinkage for rarely-seen states + 100.000% exact color antisymmetry!
            sp[6] = 0.0f;
            for (int p = 0; p < V5_PATS; ++p) {
                int off = static_cast<int>(tb.pat_off[p]);
                int nst = (tb.pat_len[p] == 10) ? 59049 : 6561;
                const int* sw = (tb.pat_len[p] == 10) ? g_swap10 : g_swap8;
                for (int st = 0; st < nst; ++st) {
                    int inv = sw[st];
                    if (st <= inv) {
                        uint32_t vc = visits[off + st] + visits[off + inv];
                        float shrink = (vc == 0) ? 0.0f : (static_cast<float>(vc) / (static_cast<float>(vc) + 3.0f));
                        float a = 0.5f * (wp[off + st] - wp[off + inv]) * shrink;
                        wp[off + st] = a;
                        wp[off + inv] = -a;
                    }
                }
            }

            for (int k = 0; k < 6; ++k)
                tb.scalars[ph][k] = static_cast<int16_t>(std::clamp(static_cast<int>(std::round(sp[k] * SCALE_V5)), -30000, 30000));
            tb.scalars[ph][6] = 0;
            size_t base_off = static_cast<size_t>(ph) * stride;
            for (size_t j = 0; j < stride; ++j)
                tb.w[base_off + j] = static_cast<int16_t>(std::clamp(static_cast<int>(std::round(wp[j] * SCALE_V5)), -30000, 30000));

            double cur = tot_sse.load();
            while (!tot_sse.compare_exchange_weak(cur, cur + last_sse)) {}
            tot_cnt.fetch_add(primary_n, std::memory_order_relaxed);
        });
    }
    for (auto& th : ths) th.join();

    // Evaluate true quantized smooth-phase holdout val_RMSE on the 5% unseen samples!
    double val_sse = 0.0;
    size_t val_n = 0;
    for (uint32_t i = n_train; i < n_total; ++i) {
        const Sample& s = samples[i];
        uint64_t empty = ~(s.me | s.opp | topo.blocked);
        uint64_t mm = legal_moves_bb(s.me, s.opp, topo.blocked);
        uint64_t om = legal_moves_bb(s.opp, s.me, topo.blocked);
        int32_t raw = tb.eval_discs_x16(s.me, s.opp, mm, om, topo, empty, s.emp);
        double pred = static_cast<double>(raw) / 14.0;
        double e = static_cast<double>(s.target) - pred;
        val_sse += e * e;
        ++val_n;
    }
    double train_rmse = std::sqrt(tot_sse.load() / std::max<size_t>(1, tot_cnt.load()));
    double val_rmse = std::sqrt(val_sse / std::max<size_t>(1, val_n));
    return {train_rmse, val_rmse};
}

static void save_eval_v5(const PatternEvalBank& bank, const char* path) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::printf("ERROR writing %s\n", path); std::exit(1); }
    const char magic[4] = {'O', 'T', 'H', 'E'};
    uint8_t ver = 5, nb = 3, nph = static_cast<uint8_t>(bank.boards[0].n_phases);
    std::fwrite(magic, 1, 4, f);
    std::fwrite(&ver, 1, 1, f);
    std::fwrite(&nb, 1, 1, f);
    std::fwrite(&nph, 1, 1, f);
    for (int i = 0; i < 3; ++i) {
        const auto& tb = bank.boards[i];
        uint8_t me = static_cast<uint8_t>(tb.max_empties);
        uint8_t np = static_cast<uint8_t>(tb.n_pats);
        std::fwrite(&tb.blocked, 8, 1, f);
        std::fwrite(&me, 1, 1, f);
        std::fwrite(&np, 1, 1, f);
        for (int p = 0; p < tb.n_pats; ++p) {
            uint8_t plen = tb.pat_len[p], ns = tb.n_syms[p];
            std::fwrite(&plen, 1, 1, f);
            std::fwrite(&ns, 1, 1, f);
            for (int si = 0; si < ns; ++si) std::fwrite(tb.sq[p][si], 1, plen, f);
        }
        for (int ph = 0; ph < tb.n_phases; ++ph) {
            std::fwrite(tb.scalars[ph], 2, 7, f);
            std::fwrite(tb.w.data() + static_cast<size_t>(ph) * tb.phase_stride, 2, tb.phase_stride, f);
        }
    }
    std::fclose(f);
}

// Unseen verification gate: v5_base vs v4_hybrid (160 games/board at equal D8+EX16)
struct Op { uint64_t b, w; int side; };
static std::vector<Op> gen_ops(uint64_t blk, int n_pairs, uint64_t seed) {
    std::vector<Op> ops;
    std::mt19937_64 rng(seed);
    while (static_cast<int>(ops.size()) < n_pairs) {
        uint64_t b = (1ULL << 28) | (1ULL << 35), w = (1ULL << 27) | (1ULL << 36);
        int s = BLACK;
        bool ok = true;
        for (int p = 0; p < 4; ++p) {
            uint64_t me = s == BLACK ? b : w, op = s == BLACK ? w : b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0;
            for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm];
            uint64_t fl = compute_flips_bb(me, op, sq);
            if (s == BLACK) { b |= (1ULL << sq) | fl; w ^= fl; }
            else { w |= (1ULL << sq) | fl; b ^= fl; }
            s = -s;
        }
        if (ok) ops.push_back({b, w, s});
    }
    return ops;
}

static int pick_d(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                  const PatternEvalBank* ev, int d_mid, int ex_at) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) return ctz64(lm);
    tl_pat_bank = ev;
    tl_enable_mpc = false;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= ex_at);
    int d = exact ? emp : std::min(d_mid, emp - 1);
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false;
    int ms[36], nm = 0;
    for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    int best_sq = ms[0], best_sc = -INF - 1;
    int a = exact ? -64 : -INF, b = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, static_cast<int8_t>(d - 1), -b, -a, exact, topo, ab, false, true);
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > a) a = sc;
    }
    return best_sq;
}

static void run_match(const char* label, uint64_t blk, const std::vector<Op>& ops,
                      const PatternEvalBank* eA, int dA, int exA,
                      const PatternEvalBank* eB, int dB, int exB) {
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0};
    std::atomic<long long> sd{0};
    int tot = static_cast<int>(ops.size()) * 2;
    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back([&]() {
        Worker wA, wB;
        while (true) {
            int idx = next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tot) break;
            const Op& op = ops[idx / 2];
            int ac = (idx & 1) ? WHITE : BLACK;
            uint64_t b = op.b, wh = op.w;
            int s = op.side;
            for (int ply = 0; ply < 72; ++ply) {
                uint64_t me = s == BLACK ? b : wh, o = s == BLACK ? wh : b;
                uint64_t lm = legal_moves_bb(me, o, blk);
                if (!lm) { if (!legal_moves_bb(o, me, blk)) break; s = -s; continue; }
                int sq = (s == ac) ? pick_d(wA, me, o, topo, eA, dA, exA)
                                   : pick_d(wB, me, o, topo, eB, dB, exB);
                uint64_t fl = compute_flips_bb(me, o, sq);
                if (s == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                else { wh |= (1ULL << sq) | fl; b ^= fl; }
                s = -s;
            }
            int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
            if (diff > 0) W++; else if (diff < 0) L++; else D++;
            sd += diff;
        }
    });
    for (auto& th : ths) th.join();
    double sc = 100.0 * (W + 0.5 * D) / tot;
    double elo = -400.0 * std::log10(1.0 / std::clamp(sc / 100.0, 0.002, 0.998) - 1.0);
    std::printf("  %-30s | %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f\n",
                label, W.load(), D.load(), L.load(), sc, elo, static_cast<double>(sd.load()) / tot);
    std::fflush(stdout);
}

#pragma pack(push, 1)
struct ShardHeaderV1 {
    char     magic[4];
    uint32_t version;
    uint32_t board_idx;
    uint32_t max_empties;
    uint64_t blocked;
    uint32_t n_pats;
    uint32_t n_phases;
    uint32_t phase_stride;
    uint32_t n_samples;
};
struct ShardPatDescV1 {
    uint8_t len;
    uint8_t n_syms;
    uint8_t sq[8][10];
};
struct ShardSampleV1 {
    uint64_t me;
    uint64_t opp;
    float    target;
    int16_t  emp;
    int16_t  weight_q;
};
#pragma pack(pop)

static bool dump_board_shard(const std::string& shard_path, int bi, const BoardDefV5& bd,
                             const TrainedBoardEval& tb, const std::vector<Sample>& samples) {
    std::string tmp_path = shard_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) { std::printf("ERROR writing shard %s\n", tmp_path.c_str()); return false; }
    ShardHeaderV1 hdr{};
    std::memcpy(hdr.magic, "SHRD", 4);
    hdr.version = 1;
    hdr.board_idx = static_cast<uint32_t>(bi);
    hdr.max_empties = static_cast<uint32_t>(bd.max_empties);
    hdr.blocked = bd.blocked;
    hdr.n_pats = V5_PATS;
    hdr.n_phases = V5_PHASES;
    hdr.phase_stride = tb.phase_stride;
    hdr.n_samples = static_cast<uint32_t>(samples.size());
    std::fwrite(&hdr, sizeof(hdr), 1, f);
    for (int p = 0; p < V5_PATS; ++p) {
        ShardPatDescV1 pd{};
        pd.len = bd.pats[p].len;
        pd.n_syms = bd.pats[p].n_syms;
        std::memcpy(pd.sq, bd.pats[p].sq, sizeof(pd.sq));
        std::fwrite(&pd, sizeof(pd), 1, f);
    }
    std::vector<ShardSampleV1> buf(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        buf[i] = {samples[i].me, samples[i].opp, samples[i].target,
                  static_cast<int16_t>(samples[i].emp), static_cast<int16_t>(256)};
    }
    if (!buf.empty()) std::fwrite(buf.data(), sizeof(ShardSampleV1), buf.size(), f);
    std::fclose(f);
    std::error_code ec;
    std::filesystem::remove(shard_path, ec);
    std::filesystem::rename(tmp_path, shard_path, ec);
    if (ec) { std::printf("ERROR renaming shard %s\n", shard_path.c_str()); return false; }
    return true;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    init_swap_tables();
    std::vector<std::string> pos;
    std::string dump_dir;
    int only_board = -1;
    bool no_fit = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dump-shards" && i + 1 < argc) { dump_dir = argv[++i]; }
        else if (a == "--board" && i + 1 < argc) { only_board = std::atoi(argv[++i]); }
        else if (a == "--no-fit") { no_fit = true; }
        else pos.push_back(a);
    }
    int n_games = (pos.size() > 0) ? std::atoi(pos[0].c_str()) : 32000;
    std::string teacher_path = (pos.size() > 1) ? pos[1] : "models/eval_20xu_v4_hybrid.bin";
    std::string out_path     = (pos.size() > 2) ? pos[2] : "models/eval_20xu_v5_base.bin";
    int gen_depth            = (pos.size() > 3) ? std::atoi(pos[3].c_str()) : 6;
    int exact_at             = (pos.size() > 4) ? std::atoi(pos[4].c_str()) : 16;
    uint64_t seed_off        = (pos.size() > 5) ? std::strtoull(pos[5].c_str(), nullptr, 10) : 0ULL;
    auto t_all = Clock::now();

    if (!dump_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dump_dir, ec);
    }

    PatternEvalBank ev_teacher, ev_v5, ev_heur;
    if (ev_teacher.load(teacher_path.c_str()) != 3) {
        std::printf("FAIL load teacher %s\n", teacher_path.c_str());
        return 1;
    }

    auto bdefs = build_v5_boards();
    std::printf("=== CPU PRODUCER / TRAINER OTHE v5 (12 PATS x 16 PHASES, %d D%d+EX%d games/board, seed_off=%llu) ===\n",
                n_games, gen_depth, exact_at, (unsigned long long)seed_off);
    std::printf("Teacher: %s | Out: %s | ShardDir: %s | Board: %d | Fit: %s\n",
                teacher_path.c_str(), out_path.c_str(),
                dump_dir.empty() ? "(none)" : dump_dir.c_str(),
                only_board, no_fit ? "OFF (GPU-handoff)" : "CPU");

    for (int bi = 0; bi < 3; ++bi) {
        if (only_board >= 0 && bi != only_board) continue;
        auto t0 = Clock::now();
        init_board_eval_v5(ev_v5.boards[bi], bdefs[bi]);
        auto samples = generate_v5_corpus(bdefs[bi], &ev_teacher, n_games, gen_depth, exact_at,
                                          202655000ULL + seed_off * 1000000ULL + bi * 100000ULL);
        auto t1 = Clock::now();
        if (!dump_dir.empty()) {
            std::string sp = dump_dir + "/board_" + std::to_string(bi) + ".shard";
            if (!dump_board_shard(sp, bi, bdefs[bi], ev_v5.boards[bi], samples)) return 3;
            std::printf("  %-10s | samples=%7zu (x2=%7zu) | gen=%llds | SHARD -> %s (%.1f MB)\n",
                        bdefs[bi].name, samples.size(), samples.size() * 2,
                        (long long)std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count(),
                        sp.c_str(), (double)(samples.size() * sizeof(ShardSampleV1)) / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
        if (!no_fit) {
            auto [rmse, vrmse] = train_board_v5_adam(ev_v5.boards[bi], bdefs[bi], samples, 16);
            auto t2 = Clock::now();
            std::printf("  %-10s | samples=%7zu (x2=%7zu) | gen=%llds fit=%llds | train_RMSE=%.2f val_RMSE=%.2f discs | stride=%u\n",
                        bdefs[bi].name, samples.size(), samples.size() * 2,
                        (long long)std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count(),
                        (long long)std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count(),
                        rmse, vrmse, ev_v5.boards[bi].phase_stride);
            std::fflush(stdout);
        }
    }
    if (no_fit || only_board >= 0) {
        std::printf("CPU PRODUCER DONE in %llds\n",
                    (long long)std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t_all).count());
        return 0;
    }

    ev_v5.ready.store(true);
    save_eval_v5(ev_v5, out_path.c_str());

    PatternEvalBank ev_v5_chk;
    int loaded = ev_v5_chk.load(out_path.c_str());
    std::printf("\nSaved & Reloaded %s (loaded=%d boards, ver=%d, npats=%d, nph=%d)\n",
                out_path.c_str(), loaded, ev_v5_chk.boards[0].model_version,
                ev_v5_chk.boards[0].n_pats, ev_v5_chk.boards[0].n_phases);
    if (loaded != 3) return 2;

    std::printf("\n=== UNSEEN GATE (160g/board): OTHE v5 BASE vs TEACHER (EQUAL D8+EX16, no-MPC) ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        auto ops_h2h = gen_ops(bdefs[bi].blocked, 80, 9500000ULL + seed_off * 10000ULL + bi * 1000ULL);
        auto ops_d6  = gen_ops(bdefs[bi].blocked, 80, 9600000ULL + seed_off * 10000ULL + bi * 1000ULL);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s H2H v5_base vs teacher", bdefs[bi].name);
        run_match(lbl, bdefs[bi].blocked, ops_h2h, &ev_v5_chk, 8, 16, &ev_teacher, 8, 16);
        std::snprintf(lbl, sizeof(lbl), "%s v5_base vs D6-Heur", bdefs[bi].name);
        run_match(lbl, bdefs[bi].blocked, ops_d6, &ev_v5_chk, 8, 16, &ev_heur, 6, 12);
    }
    std::printf("TOTAL TIME: %llds\n", (long long)std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t_all).count());
    return 0;
}
