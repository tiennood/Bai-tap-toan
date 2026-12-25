// OTHE v4 Trainer: Bespoke 3x10-sq + 5x8-sq Patterns x 12 Phases with Adjacent-Phase Smoothing
// Uses v2.5.0 (eval_20xu_v3.bin + stab_w=6) for 24,000 CLEAN zero-noise self-play games/board:
//   - EX15 exact labels for emp <= 15
//   - Low-variance TD+MC blend (0.45*D5_v3 + 0.55*clean_final) for emp > 15
//   - 100.000% exact zero-sum color antisymmetry (8-sq & 10-sq)
//   - Immediate unseen 160g vs D6-Heur + 160g H2H vs eval_20xu_v3.bin verification!

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cassert>
#include <vector>
#include <thread>
#include <atomic>
#include <random>
#include <algorithm>
#include <chrono>

#define main othello_core_unused_main
#include "../engine/othello_engine.hpp"
#undef main

static constexpr int V4_PHASES = 12;
static constexpr int V4_PATS = 8;
static constexpr int SCALE_V4 = 16;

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

struct PatDefV4 {
    uint8_t len;       // 8 or 10
    uint8_t n_syms;
    uint8_t sq[8][10];
};

static PatDefV4 make_pat_v4(const uint8_t* base, uint8_t len, uint64_t blocked) {
    PatDefV4 d{};
    d.len = len;
    d.n_syms = 0;
    for (int s = 0; s < 8; ++s) {
        uint8_t cur[10]{};
        for (int i = 0; i < len; ++i) {
            cur[i] = static_cast<uint8_t>(transform_sq(base[i], s));
            if ((blocked >> cur[i]) & 1ULL) {
                printf("FATAL: pattern touches blocked square %d!\n", cur[i]);
                exit(1);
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

struct BoardDefV4 {
    const char* name;
    uint64_t blocked;
    int max_empties;
    PatDefV4 pats[V4_PATS];
};

static std::vector<BoardDefV4> build_v4_boards() {
    std::vector<BoardDefV4> bs;
    {
        // 4-Hole (0x0042000000004200, holes at b2,g2,b7,g7)
        BoardDefV4 b{"4-Hole", 0x0042000000004200ULL, 56, {}};
        const uint8_t p0[10] = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(0,6),SQ(0,7),SQ(1,2),SQ(1,5)};
        const uint8_t p1[10] = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(1,0),SQ(1,2),SQ(2,0),SQ(2,1),SQ(2,2),SQ(3,0)};
        const uint8_t p2[10] = {SQ(0,0),SQ(0,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(1,0),SQ(1,2),SQ(1,3),SQ(1,4),SQ(2,1)};
        const uint8_t p3[8]  = {SQ(1,0),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(1,7),SQ(2,2),SQ(2,5)};
        const uint8_t p4[8]  = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7)};
        const uint8_t p5[8]  = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p6[8]  = {SQ(0,0),SQ(2,2),SQ(3,3),SQ(4,4),SQ(5,5),SQ(7,7),SQ(0,1),SQ(6,7)};
        const uint8_t p7[8]  = {SQ(0,1),SQ(1,2),SQ(2,3),SQ(3,4),SQ(4,5),SQ(5,6),SQ(6,7),SQ(3,3)};
        b.pats[0] = make_pat_v4(p0, 10, b.blocked);
        b.pats[1] = make_pat_v4(p1, 10, b.blocked);
        b.pats[2] = make_pat_v4(p2, 10, b.blocked);
        b.pats[3] = make_pat_v4(p3,  8, b.blocked);
        b.pats[4] = make_pat_v4(p4,  8, b.blocked);
        b.pats[5] = make_pat_v4(p5,  8, b.blocked);
        b.pats[6] = make_pat_v4(p6,  8, b.blocked);
        b.pats[7] = make_pat_v4(p7,  8, b.blocked);
        bs.push_back(b);
    }
    {
        // Octagon-12 (0xC3810000000081C3, 8 corners c1,f1,a3,h3,a6,h6,c8,f8, X-sq b2,g2,b7,g7 playable!)
        BoardDefV4 b{"Octagon-12", 0xC3810000000081C3ULL, 48, {}};
        const uint8_t p0[10] = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,1),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(1,6)};
        const uint8_t p1[10] = {SQ(0,2),SQ(0,3),SQ(1,1),SQ(1,2),SQ(1,3),SQ(2,0),SQ(2,1),SQ(2,2),SQ(3,0),SQ(3,1)};
        const uint8_t p2[10] = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7),SQ(1,1),SQ(1,6)};
        const uint8_t p3[8]  = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p4[8]  = {SQ(1,1),SQ(2,2),SQ(3,3),SQ(4,4),SQ(5,5),SQ(6,6),SQ(0,2),SQ(2,0)};
        const uint8_t p5[8]  = {SQ(0,2),SQ(1,3),SQ(2,4),SQ(3,5),SQ(4,6),SQ(5,7),SQ(1,1),SQ(6,6)};
        const uint8_t p6[8]  = {SQ(0,2),SQ(0,3),SQ(1,2),SQ(1,3),SQ(1,4),SQ(2,2),SQ(2,3),SQ(2,4)};
        const uint8_t p7[8]  = {SQ(1,1),SQ(0,2),SQ(0,3),SQ(0,4),SQ(2,0),SQ(3,0),SQ(4,0),SQ(2,2)};
        b.pats[0] = make_pat_v4(p0, 10, b.blocked);
        b.pats[1] = make_pat_v4(p1, 10, b.blocked);
        b.pats[2] = make_pat_v4(p2, 10, b.blocked);
        b.pats[3] = make_pat_v4(p3,  8, b.blocked);
        b.pats[4] = make_pat_v4(p4,  8, b.blocked);
        b.pats[5] = make_pat_v4(p5,  8, b.blocked);
        b.pats[6] = make_pat_v4(p6,  8, b.blocked);
        b.pats[7] = make_pat_v4(p7,  8, b.blocked);
        bs.push_back(b);
    }
    {
        // Cross-16 (0xC3C300000000C3C3, 4 arms 2x4 + central 4x4)
        BoardDefV4 b{"Cross-16", 0xC3C300000000C3C3ULL, 44, {}};
        const uint8_t p0[10] = {SQ(0,2),SQ(0,3),SQ(0,4),SQ(0,5),SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,2),SQ(2,5)};
        const uint8_t p1[10] = {SQ(0,2),SQ(1,2),SQ(2,2),SQ(2,3),SQ(2,0),SQ(2,1),SQ(3,0),SQ(3,1),SQ(3,2),SQ(1,3)};
        const uint8_t p2[10] = {SQ(2,0),SQ(2,1),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(2,6),SQ(2,7),SQ(1,2),SQ(1,5)};
        const uint8_t p3[8]  = {SQ(3,0),SQ(3,1),SQ(3,2),SQ(3,3),SQ(3,4),SQ(3,5),SQ(3,6),SQ(3,7)};
        const uint8_t p4[8]  = {SQ(0,2),SQ(1,3),SQ(2,4),SQ(3,5),SQ(4,6),SQ(5,7),SQ(2,2),SQ(5,5)};
        const uint8_t p5[8]  = {SQ(1,2),SQ(1,3),SQ(1,4),SQ(1,5),SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5)};
        const uint8_t p6[8]  = {SQ(0,2),SQ(0,3),SQ(1,2),SQ(2,0),SQ(3,0),SQ(2,1),SQ(2,2),SQ(2,3)};
        const uint8_t p7[8]  = {SQ(2,2),SQ(2,3),SQ(2,4),SQ(2,5),SQ(3,2),SQ(3,5),SQ(4,2),SQ(4,5)};
        b.pats[0] = make_pat_v4(p0, 10, b.blocked);
        b.pats[1] = make_pat_v4(p1, 10, b.blocked);
        b.pats[2] = make_pat_v4(p2, 10, b.blocked);
        b.pats[3] = make_pat_v4(p3,  8, b.blocked);
        b.pats[4] = make_pat_v4(p4,  8, b.blocked);
        b.pats[5] = make_pat_v4(p5,  8, b.blocked);
        b.pats[6] = make_pat_v4(p6,  8, b.blocked);
        b.pats[7] = make_pat_v4(p7,  8, b.blocked);
        bs.push_back(b);
    }
    return bs;
}

static inline int extract_pat_v4(uint64_t me, uint64_t opp, const uint8_t* s, int len) {
    int idx = (((me >> s[0]) & 1) ? 1 : (((opp >> s[0]) & 1) ? 2 : 0))
            + (((me >> s[1]) & 1) ? 3 : (((opp >> s[1]) & 1) ? 6 : 0))
            + (((me >> s[2]) & 1) ? 9 : (((opp >> s[2]) & 1) ? 18 : 0))
            + (((me >> s[3]) & 1) ? 27 : (((opp >> s[3]) & 1) ? 54 : 0))
            + (((me >> s[4]) & 1) ? 81 : (((opp >> s[4]) & 1) ? 162 : 0))
            + (((me >> s[5]) & 1) ? 243 : (((opp >> s[5]) & 1) ? 486 : 0))
            + (((me >> s[6]) & 1) ? 729 : (((opp >> s[6]) & 1) ? 1458 : 0))
            + (((me >> s[7]) & 1) ? 2187 : (((opp >> s[7]) & 1) ? 4374 : 0));
    if (len == 10) {
        idx += (((me >> s[8]) & 1) ? 6561 : (((opp >> s[8]) & 1) ? 13122 : 0))
             + (((me >> s[9]) & 1) ? 19683 : (((opp >> s[9]) & 1) ? 39366 : 0));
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
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= exact_at);
    int d = exact ? emp : std::min(depth, emp - 1);
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false;
    int best_sq = ms[0], best_sc = -INF - 1;
    int sec_sq = ms[0], sec_sc = -INF - 1;
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc;
        if (top2_branch && !exact) {
            // Wider window so 2nd-best move gets a real score
            int a2 = (sec_sc > -INF) ? (sec_sc - 1) : -INF;
            sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -beta, -a2, false, topo, ab, false, true);
        } else {
            sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -beta, -alpha, exact, topo, ab, false, true);
        }
        if (sc > best_sc) { sec_sc = best_sc; sec_sq = best_sq; best_sc = sc; best_sq = ms[i]; }
        else if (sc > sec_sc) { sec_sc = sc; sec_sq = ms[i]; }
        if (!top2_branch && sc > alpha) alpha = sc;
    }
    if (exact) out_discs = (float)best_sc;
    else if (best_sc >= 40000) out_discs = (float)std::clamp(best_sc - 50000, 1, 64);
    else if (best_sc <= -40000) out_discs = (float)std::clamp(best_sc + 50000, -64, -1);
    else out_discs = std::clamp((float)best_sc / 14.0f, -60.0f, 60.0f);

    if (top2_branch && !exact && sec_sq != best_sq && (best_sc - sec_sc) <= 28 && (rng() % 2 == 0)) {
        return sec_sq;
    }
    return best_sq;
}

static std::vector<Sample> generate_v4_corpus(const BoardDefV4& bd, const PatternEvalBank* ev_seed,
                                              int n_games, int depth, int exact_at, uint64_t seed) {
    Topology topo = Topology::build(bd.blocked);
    std::vector<std::vector<Sample>> per_th(16);
    std::atomic<int> next{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) {
        ths.emplace_back([&, t]() {
            Worker w;
            std::mt19937_64 rng(seed + t * 1315423911ULL);
            auto& out = per_th[t];
            out.reserve((n_games / 16 + 4) * 44);
            struct Rec { uint64_t me, op; int side; int8_t emp; float d_sc; };
            std::vector<Rec> hist; hist.reserve(64);
            while (true) {
                int g = next++;
                if (g >= n_games) break;
                hist.clear();
                uint64_t b = (1ULL << 28) | (1ULL << 35);
                uint64_t wh = (1ULL << 27) | (1ULL << 36);
                int side = BLACK;
                // Wide clean opening diversity (2..10 plies), then 0% random midgame noise!
                int rand_plies = 2 + (int)(rng() % 9);
                bool explore_top2 = ((g % 3) == 0);
                for (int ply = 0; ply < 72; ++ply) {
                    uint64_t me = (side == BLACK) ? b : wh;
                    uint64_t op = (side == BLACK) ? wh : b;
                    uint64_t lm = legal_moves_bb(me, op, bd.blocked);
                    if (!lm) { if (!legal_moves_bb(op, me, bd.blocked)) break; side = -side; continue; }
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
                            hist.push_back({me, op, side, (int8_t)emp, sc});
                        }
                    }
                    uint64_t fl = compute_flips_bb(me, op, sq);
                    if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                    else { wh |= (1ULL << sq) | fl; b ^= fl; }
                    side = -side;
                }
                float final_bw = (float)(popcnt64(b) - popcnt64(wh));
                for (const auto& r : hist) {
                    float f_me = (r.side == BLACK) ? final_bw : -final_bw;
                    float tgt = (r.emp <= exact_at) ? r.d_sc : (0.45f * r.d_sc + 0.55f * f_me);
                    out.push_back({r.me, r.op, r.emp, std::clamp(tgt, -60.0f, 60.0f)});
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    std::vector<Sample> all;
    size_t tot = 0; for (auto& v : per_th) tot += v.size();
    all.reserve(tot);
    for (auto& v : per_th) { all.insert(all.end(), v.begin(), v.end()); v.clear(); v.shrink_to_fit(); }
    return all;
}

static void init_board_eval_v4(TrainedBoardEval& tb, const BoardDefV4& bd) {
    tb.blocked = bd.blocked;
    tb.max_empties = bd.max_empties;
    tb.n_phases = V4_PHASES;
    uint32_t stride = 0;
    for (int p = 0; p < V4_PATS; ++p) {
        tb.pat_len[p] = bd.pats[p].len;
        tb.n_syms[p] = bd.pats[p].n_syms;
        tb.pat_off[p] = stride;
        stride += (bd.pats[p].len == 10) ? 59049u : 6561u;
        for (int si = 0; si < bd.pats[p].n_syms; ++si) {
            std::memcpy(tb.sq[p][si], bd.pats[p].sq[si], bd.pats[p].len);
        }
    }
    tb.phase_stride = stride;
    tb.w.assign((size_t)V4_PHASES * stride, 0);
    std::memset(tb.scalars, 0, sizeof(tb.scalars));
    tb.loaded = true;
}

// Parallel 12-phase SGD with adjacent-phase smoothing (0.25 weight into ph-1, ph+1) + 100% antisymmetry!
static double train_board_v4(TrainedBoardEval& tb, const BoardDefV4& bd,
                             const std::vector<Sample>& samples, int epochs) {
    Topology topo = Topology::build(bd.blocked);
    const size_t stride = tb.phase_stride;

    // Bin sample indices by phase (+ adjacent phase smoothing pointers!)
    struct PhItem { uint32_t sample_idx; uint8_t flip; float wt; };
    std::vector<PhItem> by_ph[V4_PHASES];
    for (int ph = 0; ph < V4_PHASES; ++ph) by_ph[ph].reserve(samples.size() * 3 / V4_PHASES + 1024);

    for (uint32_t i = 0; i < (uint32_t)samples.size(); ++i) {
        int ph = std::clamp(V4_PHASES - 1 - (samples[i].emp * V4_PHASES) / (bd.max_empties + 1), 0, V4_PHASES - 1);
        by_ph[ph].push_back({i, 0, 1.0f});
        by_ph[ph].push_back({i, 1, 1.0f});
        if (ph > 0) {
            by_ph[ph - 1].push_back({i, 0, 0.25f});
            by_ph[ph - 1].push_back({i, 1, 0.25f});
        }
        if (ph + 1 < V4_PHASES) {
            by_ph[ph + 1].push_back({i, 0, 0.25f});
            by_ph[ph + 1].push_back({i, 1, 0.25f});
        }
    }

    std::atomic<double> tot_sse{0};
    std::atomic<size_t> tot_cnt{0};
    std::vector<std::thread> ths;
    for (int ph = 0; ph < V4_PHASES; ++ph) {
        ths.emplace_back([&, ph]() {
            auto& items = by_ph[ph];
            if (items.empty()) return;
            std::vector<float> wp(stride, 0.0f);
            float sp[7] = {0.8f, 0.2f, 0.2f, 0.5f, 1.2f, 1.5f, 0.0f};
            std::mt19937_64 rng(991122ULL + ph * 10007ULL);

            double last_sse = 0;
            size_t primary_n = 0;
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(items.begin(), items.end(), rng);
                float lr = 0.0052f * (1.0f - 0.72f * (float)ep / (float)epochs);
                float decay = 1.0f - 0.015f * lr;
                last_sse = 0;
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
                    uint64_t adj_e = 0, adj_o = 0, adj_m = 0;
                    for (int d = 0; d < 8; ++d) { adj_e |= shift_dir(empty, d); adj_o |= shift_dir(opp, d); adj_m |= shift_dir(me, d); }
                    int my_f = popcnt64(me & adj_e), op_f = popcnt64(opp & adj_e);
                    int my_p = popcnt64(adj_o & empty), op_p = popcnt64(adj_m & empty);
                    int my_c = popcnt64(mm & topo.corners), op_c = popcnt64(om & topo.corners);

                    float feat[6] = {
                        (float)(my_m - op_m),
                        (float)(my_p - op_p),
                        (float)(op_f - my_f),
                        (s.emp & 1) ? 1.0f : -1.0f,
                        (float)(my_c - op_c),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };

                    float pred = 0.0f;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];

                    int pidx[64];
                    int np_tot = 0;
                    for (int p = 0; p < V4_PATS; ++p) {
                        int off = (int)tb.pat_off[p];
                        int ns = tb.n_syms[p];
                        int len = tb.pat_len[p];
                        for (int si = 0; si < ns; ++si) {
                            int idx = off + extract_pat_v4(me, opp, tb.sq[p][si], len);
                            pidx[np_tot++] = idx;
                            pred += wp[idx];
                        }
                    }

                    float err = tgt - pred;
                    if (it.wt > 0.5f) { last_sse += (double)err * err; primary_n++; }
                    float g = std::clamp(err, -24.0f, 24.0f) * lr * it.wt;
                    for (int k = 0; k < 6; ++k) sp[k] = sp[k] * decay + g * feat[k] * 0.08f;
                    float gp = g / (float)(np_tot * 0.30f + 4.0f);
                    for (int k = 0; k < np_tot; ++k) {
                        int idx = pidx[k];
                        wp[idx] = wp[idx] * decay + gp;
                    }
                }
            }

            // Enforce 100.000% exact zero-sum color antisymmetry across BOTH 10-sq and 8-sq tables!
            sp[6] = 0.0f;
            for (int p = 0; p < V4_PATS; ++p) {
                int off = (int)tb.pat_off[p];
                int nst = (tb.pat_len[p] == 10) ? 59049 : 6561;
                const int* sw = (tb.pat_len[p] == 10) ? g_swap10 : g_swap8;
                for (int st = 0; st < nst; ++st) {
                    int inv = sw[st];
                    if (st <= inv) {
                        float a = 0.5f * (wp[off + st] - wp[off + inv]);
                        wp[off + st] = a;
                        wp[off + inv] = -a;
                    }
                }
            }

            for (int k = 0; k < 6; ++k)
                tb.scalars[ph][k] = (int16_t)std::clamp((int)std::round(sp[k] * SCALE_V4), -30000, 30000);
            tb.scalars[ph][6] = 0;
            size_t base_off = (size_t)ph * stride;
            for (size_t j = 0; j < stride; ++j)
                tb.w[base_off + j] = (int16_t)std::clamp((int)std::round(wp[j] * SCALE_V4), -30000, 30000);

            double cur = tot_sse.load(); while (!tot_sse.compare_exchange_weak(cur, cur + last_sse)) {}
            tot_cnt += primary_n;
        });
    }
    for (auto& th : ths) th.join();
    return std::sqrt(tot_sse.load() / std::max<size_t>(1, tot_cnt.load()));
}

static void save_eval_v4(const PatternEvalBank& bank, const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("ERROR writing %s\n", path); exit(1); }
    const char magic[4] = {'O', 'T', 'H', 'E'};
    uint8_t ver = 4, nb = 3, nph = (uint8_t)bank.boards[0].n_phases;
    fwrite(magic, 1, 4, f); fwrite(&ver, 1, 1, f); fwrite(&nb, 1, 1, f); fwrite(&nph, 1, 1, f);
    for (int i = 0; i < 3; ++i) {
        const auto& tb = bank.boards[i];
        uint8_t me = (uint8_t)tb.max_empties, np = V4_PATS;
        fwrite(&tb.blocked, 8, 1, f); fwrite(&me, 1, 1, f); fwrite(&np, 1, 1, f);
        for (int p = 0; p < V4_PATS; ++p) {
            uint8_t plen = tb.pat_len[p], ns = tb.n_syms[p];
            fwrite(&plen, 1, 1, f);
            fwrite(&ns, 1, 1, f);
            for (int si = 0; si < ns; ++si) fwrite(tb.sq[p][si], 1, plen, f);
        }
        for (int ph = 0; ph < tb.n_phases; ++ph) {
            fwrite(tb.scalars[ph], 2, 7, f);
            fwrite(tb.w.data() + (size_t)ph * tb.phase_stride, 2, tb.phase_stride, f);
        }
    }
    fclose(f);
}

// Fast unseen verification gate: v4 vs v3 AND v4 vs D6-Heur!
struct Op { uint64_t b, w; int side; };
static std::vector<Op> gen_ops(uint64_t blk, int n_pairs, uint64_t seed) {
    std::vector<Op> ops; std::mt19937_64 rng(seed);
    while ((int)ops.size() < n_pairs) {
        uint64_t b = (1ULL<<28)|(1ULL<<35), w = (1ULL<<27)|(1ULL<<36); int s = BLACK; bool ok = true;
        for (int p = 0; p < 4; ++p) {
            uint64_t me = s==BLACK?b:w, op = s==BLACK?w:b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm]; uint64_t fl = compute_flips_bb(me, op, sq);
            if (s==BLACK) { b|=(1ULL<<sq)|fl; w^=fl; } else { w|=(1ULL<<sq)|fl; b^=fl; }
            s = -s;
        }
        if (ok) ops.push_back({b, w, s});
    }
    return ops;
}

static int pick_d(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                  const PatternEvalBank* ev, const OpeningBook* bk, int d_mid, int ex_at) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) return ctz64(lm);
    if (bk) { int32_t sc = 0; uint8_t bsq = bk->probe(me, opp, topo.blocked, sc); if (bsq < 64 && (lm & (1ULL<<bsq))) return bsq; }
    tl_pat_bank = ev;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= ex_at);
    int d = exact ? emp : std::min(d_mid, emp - 1);
    std::atomic<bool> ab{false}; w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    int best_sq = ms[0], best_sc = -INF - 1;
    int a = exact ? -64 : -INF, b = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc = -w.negamax(opp ^ fl, me | (1ULL<<ms[i]) | fl, (int8_t)(d - 1), -b, -a, exact, topo, ab, false, true);
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > a) a = sc;
    }
    return best_sq;
}

static void run_match(const char* label, uint64_t blk, const std::vector<Op>& ops,
                      const PatternEvalBank* eA, const OpeningBook* bkA, int dA, int exA,
                      const PatternEvalBank* eB, const OpeningBook* bkB, int dB, int exB) {
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0};
    std::atomic<long long> sd{0};
    int tot = (int)ops.size() * 2;
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) ths.emplace_back([&]() {
        Worker wA, wB;
        while (true) {
            int idx = next++; if (idx >= tot) break;
            const Op& op = ops[idx / 2]; int ac = (idx & 1) ? WHITE : BLACK;
            uint64_t b = op.b, wh = op.w; int s = op.side;
            for (int ply = 0; ply < 72; ++ply) {
                uint64_t me = s==BLACK?b:wh, o = s==BLACK?wh:b;
                uint64_t lm = legal_moves_bb(me, o, blk);
                if (!lm) { if (!legal_moves_bb(o, me, blk)) break; s = -s; continue; }
                int sq = (s == ac) ? pick_d(wA, me, o, topo, eA, bkA, dA, exA)
                                   : pick_d(wB, me, o, topo, eB, bkB, dB, exB);
                uint64_t fl = compute_flips_bb(me, o, sq);
                if (s==BLACK) { b|=(1ULL<<sq)|fl; wh^=fl; } else { wh|=(1ULL<<sq)|fl; b^=fl; }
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
    printf("  %-26s | %3dW-%2dD-%3dL (%5.1f%%, %+6.1f Elo) avg=%+6.2f\n",
           label, (int)W, (int)D, (int)L, sc, elo, (double)sd / tot);
    fflush(stdout);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    init_swap_tables();
    int n_games = (argc > 1) ? atoi(argv[1]) : 24000;
    auto t_all = Clock::now();

    PatternEvalBank ev_v3, ev_v4, ev_heur;
    if (ev_v3.load("models/eval_20xu_v3.bin") != 3) { printf("FAIL load v3\n"); return 1; }
    OpeningBook cbk; cbk.load("models/cross.bin");

    auto bdefs = build_v4_boards();
    printf("=== TRAINING OTHE v4 (3x10-sq + 5x8-sq x 12 PHASES, %d clean games/board, seed=v2.5.0) ===\n", n_games);
    for (int bi = 0; bi < 3; ++bi) {
        auto t0 = Clock::now();
        init_board_eval_v4(ev_v4.boards[bi], bdefs[bi]);
        auto samples = generate_v4_corpus(bdefs[bi], &ev_v3, n_games, 5, 15, 8880000ULL + bi * 100000ULL);
        auto t1 = Clock::now();
        double rmse = train_board_v4(ev_v4.boards[bi], bdefs[bi], samples, 14);
        auto t2 = Clock::now();
        printf("  %-10s | samples=%7zu (x2=%7zu) | gen=%llds fit=%llds | train_RMSE=%.2f discs | stride=%u\n",
               bdefs[bi].name, samples.size(), samples.size() * 2,
               (long long)std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count(),
               (long long)std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count(),
               rmse, ev_v4.boards[bi].phase_stride);
        fflush(stdout);
    }
    ev_v4.ready.store(true);
    save_eval_v4(ev_v4, "models/eval_20xu_v4_base.bin");

    // Verify file reload integrity!
    PatternEvalBank ev_v4_chk;
    int loaded = ev_v4_chk.load("models/eval_20xu_v4_base.bin");
    printf("\nSaved & Reloaded eval_20xu_v4_base.bin (loaded=%d boards, nph=%d)\n", loaded, ev_v4_chk.boards[0].n_phases);

    printf("\n=== UNSEEN BENCHMARK: OTHE v4 BASE (10-sq x 12ph) vs OTHE v3 (8-sq x 6ph) at D8+EX16 ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        const OpeningBook* bk = (bi == 2) ? &cbk : nullptr;
        auto ops_d6  = gen_ops(bdefs[bi].blocked, 80, 9100000ULL + bi * 1000ULL);
        auto ops_h2h = gen_ops(bdefs[bi].blocked, 80, 9200000ULL + bi * 1000ULL);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "%s v4 vs D6(160g)", bdefs[bi].name);
        run_match(lbl, bdefs[bi].blocked, ops_d6, &ev_v4_chk, bk, 8, 16, &ev_heur, nullptr, 6, 12);
        snprintf(lbl, sizeof(lbl), "%s v3 vs D6(160g)", bdefs[bi].name);
        run_match(lbl, bdefs[bi].blocked, ops_d6, &ev_v3,     bk, 8, 16, &ev_heur, nullptr, 6, 12);
        snprintf(lbl, sizeof(lbl), "%s H2H v4 vs v3", bdefs[bi].name);
        run_match(lbl, bdefs[bi].blocked, ops_h2h, &ev_v4_chk, bk, 8, 16, &ev_v3, bk, 8, 16);
    }
    printf("TOTAL TIME: %llds\n", (long long)std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t_all).count());
    return 0;
}
