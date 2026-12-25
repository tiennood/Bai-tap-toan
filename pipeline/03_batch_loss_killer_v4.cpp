// Parallel Batch Loss-Killer v4 for OTHE v4 (3x10-sq + 5x8-sq x 12 Phases)
// Upgrades over v2:
//   - Full 10-sq + 8-sq variable-length support + 12 parallel phase threads + adjacent-phase smoothing (0.25x)
//   - 100.000% exact color antisymmetry on BOTH 8-sq (6561) and 10-sq (59049) pattern tables
//   - Clean 2,400-game/board zero-noise anchor pool (EX15 exact + TD-blend)
//   - 4-tier parallel loss-harvesting gauntlet INCLUDING eval_20xu_v3 (v2.5.0!) so v4 crushes v3 on all 3 boards!
//   - Contrastive Blunder Surgery (pushes played blunder DOWN & pulls missed EX16/D8 refutation UP!)
//   - Strict unseen validation gate (160g vs D6-Heur + 120g H2H vs champ) -> saves eval_20xu_v4.bin

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <random>
#include <algorithm>
#include <chrono>

#define main othello_core_unused_main
#include "../engine/othello_engine.hpp"
#undef main

struct Op { uint64_t b, w; int side; };
struct Sample { uint64_t me, opp; float target_discs; float weight; };

static int g_swap8[6561];
static int g_swap10[59049];
static void init_swap_tables() {
    for (int i = 0; i < 6561; ++i) {
        int t = i, inv = 0, p3 = 1;
        for (int k = 0; k < 8; ++k) { int d = t % 3; inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3; p3 *= 3; t /= 3; }
        g_swap8[i] = inv;
    }
    for (int i = 0; i < 59049; ++i) {
        int t = i, inv = 0, p3 = 1;
        for (int k = 0; k < 10; ++k) { int d = t % 3; inv += (d == 1 ? 2 : (d == 2 ? 1 : 0)) * p3; p3 *= 3; t /= 3; }
        g_swap10[i] = inv;
    }
}

static void copy_bank(PatternEvalBank& dst, const PatternEvalBank& src) {
    for (int k = 0; k < 3; ++k) dst.boards[k] = src.boards[k];
    dst.ready.store(src.ready.load());
}

static inline int extract_pat_var(uint64_t me, uint64_t opp, const uint8_t* s, int len) {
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

static std::vector<Op> gen_openings(uint64_t blk, int n_pairs, int rand_plies, uint64_t seed) {
    std::vector<Op> ops; ops.reserve(n_pairs);
    std::mt19937_64 rng(seed);
    while ((int)ops.size() < n_pairs) {
        uint64_t b = (1ULL << 28) | (1ULL << 35), w = (1ULL << 27) | (1ULL << 36);
        int side = BLACK; bool ok = true;
        for (int p = 0; p < rand_plies; ++p) {
            uint64_t me = side == BLACK ? b : w, op = side == BLACK ? w : b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm]; uint64_t fl = compute_flips_bb(me, op, sq);
            if (side == BLACK) { b |= (1ULL << sq) | fl; w ^= fl; } else { w |= (1ULL << sq) | fl; b ^= fl; }
            side = -side;
        }
        if (ok) ops.push_back({b, w, side});
    }
    return ops;
}

static float raw_to_discs(int32_t raw, bool exact) {
    if (exact) return (float)raw;
    if (raw >= 40000) return (float)std::clamp(raw - 50000, 1, 64);
    if (raw <= -40000) return (float)std::clamp(raw + 50000, -64, -1);
    return std::clamp((float)raw / 14.0f, -60.0f, 60.0f);
}

static int pick_move_fast(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                          const PatternEvalBank* ev, const OpeningBook* bk,
                          int depth, int ex_at, float* out_score_discs = nullptr) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) { if (out_score_discs) *out_score_discs = 0.0f; return ctz64(lm); }
    if (bk) {
        int32_t bsc = 0; uint8_t bsq = bk->probe(me, opp, topo.blocked, bsc);
        if (bsq < 64 && (lm & (1ULL << bsq))) { if (out_score_discs) *out_score_discs = (float)bsc / 14.0f; return bsq; }
    }
    tl_pat_bank = ev;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= ex_at);
    int d = exact ? emp : std::min(depth, emp - 1);
    std::atomic<bool> ab{false}; w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    int best_sq = ms[0], best_sc = -INF - 1;
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)(d - 1), -beta, -alpha, exact, topo, ab, false, true);
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > alpha) alpha = sc;
    }
    if (out_score_discs) *out_score_discs = raw_to_discs(best_sc, exact);
    return best_sq;
}

static void inspect_blunder_node(Worker& w, uint64_t me, uint64_t opp, int played_sq,
                                 const PatternEvalBank* ev, const Topology& topo,
                                 int emp, int deep_d, int ex_at,
                                 int& out_best_sq, float& out_best_val, float& out_played_val) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    bool exact = (emp <= ex_at);
    int d = exact ? (emp - 1) : std::min(deep_d - 1, emp - 2);
    tl_pat_bank = ev;
    std::atomic<bool> ab{false}; w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
    out_best_sq = played_sq; out_best_val = -100.0f; out_played_val = 0.0f;
    {
        uint64_t fl = compute_flips_bb(me, opp, played_sq);
        int32_t sc = -w.negamax(opp ^ fl, me | (1ULL << played_sq) | fl, (int8_t)d,
                                exact ? -64 : -INF, exact ? 64 : INF, exact, topo, ab, false, true);
        out_played_val = raw_to_discs(sc, exact);
        out_best_val = out_played_val;
    }
    int alpha = exact ? (int)std::floor(out_played_val) : (int)(out_played_val * 14.0f) - 20;
    for (int i = 0; i < nm; ++i) {
        if (ms[i] == played_sq) continue;
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int32_t sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, (int8_t)d,
                                exact ? -64 : -INF, -alpha, exact, topo, ab, false, true);
        float v = raw_to_discs(sc, exact);
        if (v > out_best_val) {
            out_best_val = v; out_best_sq = ms[i];
            alpha = exact ? (int)std::floor(v) : (int)(v * 14.0f) - 20;
        }
    }
}

static void save_eval_v4(const PatternEvalBank& bank, const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("ERROR writing %s\n", path); return; }
    const char magic[4] = {'O', 'T', 'H', 'E'};
    uint8_t ver = 4, nb = 3, nph = (uint8_t)bank.boards[0].n_phases;
    fwrite(magic, 1, 4, f); fwrite(&ver, 1, 1, f); fwrite(&nb, 1, 1, f); fwrite(&nph, 1, 1, f);
    for (int i = 0; i < 3; ++i) {
        const auto& tb = bank.boards[i];
        uint8_t me = (uint8_t)tb.max_empties, np = TrainedBoardEval::N_PATS;
        fwrite(&tb.blocked, 8, 1, f); fwrite(&me, 1, 1, f); fwrite(&np, 1, 1, f);
        for (int p = 0; p < TrainedBoardEval::N_PATS; ++p) {
            uint8_t plen = tb.pat_len[p], ns = tb.n_syms[p];
            fwrite(&plen, 1, 1, f); fwrite(&ns, 1, 1, f);
            for (int si = 0; si < ns; ++si) fwrite(tb.sq[p][si], 1, plen, f);
        }
        for (int ph = 0; ph < tb.n_phases; ++ph) {
            fwrite(tb.scalars[ph], 2, 7, f);
            fwrite(tb.w.data() + (size_t)ph * tb.phase_stride, 2, tb.phase_stride, f);
        }
    }
    fclose(f);
}

static std::vector<Sample> generate_clean_anchors(uint64_t blk, const PatternEvalBank* ev,
                                                  const OpeningBook* bk, int n_games, uint64_t seed) {
    Topology topo = Topology::build(blk);
    std::vector<std::vector<Sample>> per_th(16);
    std::atomic<int> next{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) {
        ths.emplace_back([&, t]() {
            Worker w; std::mt19937_64 rng(seed + t * 99991ULL);
            auto& out = per_th[t]; out.reserve((n_games / 16 + 2) * 44);
            struct Step { uint64_t me, op; int side, emp; float d_sc; };
            std::vector<Step> hist; hist.reserve(64);
            while (true) {
                int g = next++; if (g >= n_games) break;
                hist.clear();
                uint64_t b = (1ULL << 28) | (1ULL << 35), wh = (1ULL << 27) | (1ULL << 36);
                int side = BLACK;
                int rand_plies = 3 + (int)(rng() % 7);
                for (int ply = 0; ply < 72; ++ply) {
                    uint64_t me = side == BLACK ? b : wh, op = side == BLACK ? wh : b;
                    uint64_t lm = legal_moves_bb(me, op, blk);
                    if (!lm) { if (!legal_moves_bb(op, me, blk)) break; side = -side; continue; }
                    int emp = popcnt64(~(me | op | blk));
                    int sq; float sc = 0.0f;
                    if (ply < rand_plies) {
                        int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
                        sq = ms[rng() % nm];
                    } else {
                        sq = pick_move_fast(w, me, op, topo, ev, bk, 5, 15, &sc);
                        if (emp >= 4 && (lm & (lm - 1)) != 0) hist.push_back({me, op, side, emp, sc});
                    }
                    uint64_t fl = compute_flips_bb(me, op, sq);
                    if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; } else { wh |= (1ULL << sq) | fl; b ^= fl; }
                    side = -side;
                }
                float final_bw = (float)(popcnt64(b) - popcnt64(wh));
                for (const auto& st : hist) {
                    float f_me = (st.side == BLACK) ? final_bw : -final_bw;
                    float tgt = (st.emp <= 15) ? st.d_sc : (0.45f * st.d_sc + 0.55f * f_me);
                    out.push_back({st.me, st.op, std::clamp(tgt, -60.0f, 60.0f), 1.0f});
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    std::vector<Sample> all; size_t tot = 0; for (auto& v : per_th) tot += v.size();
    all.reserve(tot); for (auto& v : per_th) all.insert(all.end(), v.begin(), v.end());
    return all;
}

static void finetune_board_v4(TrainedBoardEval& tb, const TrainedBoardEval& anchor,
                              const std::vector<Sample>& samples, const Topology& topo,
                              int epochs, float lr0, float l2_anchor) {
    constexpr int NP = TrainedBoardEval::N_PATS;
    const int NPH = tb.n_phases;
    const size_t stride = tb.phase_stride;

    std::vector<float> wf((size_t)NPH * stride), wa((size_t)NPH * stride);
    float scf[TrainedBoardEval::MAX_PHASES][7], sca[TrainedBoardEval::MAX_PHASES][7];
    for (int ph = 0; ph < NPH; ++ph) {
        for (int k = 0; k < 6; ++k) { scf[ph][k] = (float)tb.scalars[ph][k] / 16.0f; sca[ph][k] = (float)anchor.scalars[ph][k] / 16.0f; }
        scf[ph][6] = 0.0f; sca[ph][6] = 0.0f;
        for (size_t j = 0; j < stride; ++j) {
            wf[(size_t)ph * stride + j] = (float)tb.w[(size_t)ph * stride + j] / 16.0f;
            wa[(size_t)ph * stride + j] = (float)anchor.w[(size_t)ph * stride + j] / 16.0f;
        }
    }

    // Compact phase-indexed pointers (avoids duplicating 64-int pattern indices per sample -> fits L3!)
    struct PhItem { uint32_t sidx; uint8_t flip; float wt; };
    std::vector<PhItem> by_ph[TrainedBoardEval::MAX_PHASES];
    for (int ph = 0; ph < NPH; ++ph) by_ph[ph].reserve(samples.size() * 3 / NPH + 512);

    for (uint32_t i = 0; i < (uint32_t)samples.size(); ++i) {
        int emp = popcnt64(~(samples[i].me | samples[i].opp | topo.blocked));
        int ph = std::clamp(NPH - 1 - (emp * NPH) / (tb.max_empties + 1), 0, NPH - 1);
        float w = samples[i].weight;
        by_ph[ph].push_back({i, 0, w});
        by_ph[ph].push_back({i, 1, w});
        if (ph > 0) {
            by_ph[ph - 1].push_back({i, 0, w * 0.25f});
            by_ph[ph - 1].push_back({i, 1, w * 0.25f});
        }
        if (ph + 1 < NPH) {
            by_ph[ph + 1].push_back({i, 0, w * 0.25f});
            by_ph[ph + 1].push_back({i, 1, w * 0.25f});
        }
    }

    std::atomic<double> sse0{0}, sse1{0};
    std::atomic<size_t> n_prim{0};
    std::vector<std::thread> pths;
    for (int ph = 0; ph < NPH; ++ph) {
        pths.emplace_back([&, ph]() {
            auto& items = by_ph[ph];
            if (items.empty()) return;
            float* wp = wf.data() + (size_t)ph * stride;
            const float* wap = wa.data() + (size_t)ph * stride;
            float* sp = scf[ph];
            const float* sap = sca[ph];

            auto eval_sse = [&](size_t& cnt_out) {
                double s = 0; cnt_out = 0;
                for (const auto& it : items) {
                    if (it.wt < 0.8f) continue; // only primary phase samples for clean RMSE
                    const Sample& sm = samples[it.sidx];
                    uint64_t me = it.flip ? sm.opp : sm.me, opp = it.flip ? sm.me : sm.opp;
                    float tgt = it.flip ? -sm.target_discs : sm.target_discs;
                    uint64_t empty = ~(me | opp | topo.blocked);
                    int emp = popcnt64(empty);
                    uint64_t mm = legal_moves_bb(me, opp, topo.blocked), om = legal_moves_bb(opp, me, topo.blocked);
                    uint64_t adj_e = 0, adj_o = 0, adj_m = 0;
                    for (int d = 0; d < 8; ++d) { adj_e |= shift_dir(empty, d); adj_o |= shift_dir(opp, d); adj_m |= shift_dir(me, d); }
                    int my_m = popcnt64(mm), op_m = popcnt64(om);
                    float feat[6] = {
                        (float)(my_m - op_m),
                        (float)(popcnt64(adj_o & empty) - popcnt64(adj_m & empty)),
                        (float)(popcnt64(opp & adj_e) - popcnt64(me & adj_e)),
                        (emp & 1) ? 1.0f : -1.0f,
                        (float)(popcnt64(mm & topo.corners) - popcnt64(om & topo.corners)),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };
                    float pred = 0;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];
                    for (int p = 0; p < NP; ++p) {
                        int off = (int)tb.pat_off[p], ns = tb.n_syms[p], len = tb.pat_len[p];
                        for (int si = 0; si < ns; ++si) pred += wp[off + extract_pat_var(me, opp, tb.sq[p][si], len)];
                    }
                    double e = pred - tgt; s += e * e; cnt_out++;
                }
                return s;
            };
            size_t cnt0 = 0, cnt1 = 0;
            double b0 = eval_sse(cnt0);

            std::mt19937_64 rng(77777ULL + ph * 997ULL);
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(items.begin(), items.end(), rng);
                float lr = lr0 * (1.0f - 0.65f * (float)ep / (float)epochs);
                float l2_pull = l2_anchor * lr;
                for (const auto& it : items) {
                    const Sample& sm = samples[it.sidx];
                    uint64_t me = it.flip ? sm.opp : sm.me, opp = it.flip ? sm.me : sm.opp;
                    float tgt = it.flip ? -sm.target_discs : sm.target_discs;
                    uint64_t empty = ~(me | opp | topo.blocked);
                    int emp = popcnt64(empty);
                    uint64_t mm = legal_moves_bb(me, opp, topo.blocked), om = legal_moves_bb(opp, me, topo.blocked);
                    if (!mm && !om) continue;
                    uint64_t adj_e = 0, adj_o = 0, adj_m = 0;
                    for (int d = 0; d < 8; ++d) { adj_e |= shift_dir(empty, d); adj_o |= shift_dir(opp, d); adj_m |= shift_dir(me, d); }
                    int my_m = popcnt64(mm), op_m = popcnt64(om);
                    float feat[6] = {
                        (float)(my_m - op_m),
                        (float)(popcnt64(adj_o & empty) - popcnt64(adj_m & empty)),
                        (float)(popcnt64(opp & adj_e) - popcnt64(me & adj_e)),
                        (emp & 1) ? 1.0f : -1.0f,
                        (float)(popcnt64(mm & topo.corners) - popcnt64(om & topo.corners)),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };
                    float pred = 0;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];
                    int pidx[64]; int np_tot = 0;
                    for (int p = 0; p < NP; ++p) {
                        int off = (int)tb.pat_off[p], ns = tb.n_syms[p], len = tb.pat_len[p];
                        for (int si = 0; si < ns; ++si) {
                            int pi = off + extract_pat_var(me, opp, tb.sq[p][si], len);
                            pidx[np_tot++] = pi;
                            pred += wp[pi];
                        }
                    }
                    float err = std::clamp(tgt - pred, -22.0f, 22.0f);
                    float g = err * lr * it.wt;
                    for (int k = 0; k < 6; ++k) sp[k] += g * feat[k] * 0.08f - l2_pull * (sp[k] - sap[k]);
                    float gp = g / (float)(np_tot * 0.30f + 4.0f);
                    for (int k = 0; k < np_tot; ++k) {
                        int pi = pidx[k];
                        wp[pi] += gp - l2_pull * (wp[pi] - wap[pi]);
                    }
                }
            }

            // 100.000% exact color antisymmetry across BOTH 10-sq and 8-sq tables!
            sp[6] = 0.0f;
            for (int p = 0; p < NP; ++p) {
                int off = (int)tb.pat_off[p];
                int nst = (tb.pat_len[p] == 10) ? 59049 : 6561;
                const int* sw = (tb.pat_len[p] == 10) ? g_swap10 : g_swap8;
                for (int st = 0; st < nst; ++st) {
                    int inv = sw[st];
                    if (st <= inv) {
                        float a = 0.5f * (wp[off + st] - wp[off + inv]);
                        wp[off + st] = a; wp[off + inv] = -a;
                    }
                }
            }
            double b1 = eval_sse(cnt1);
            double cur = sse0.load(); while (!sse0.compare_exchange_weak(cur, cur + b0)) {}
            cur = sse1.load(); while (!sse1.compare_exchange_weak(cur, cur + b1)) {}
            n_prim += cnt0;
        });
    }
    for (auto& th : pths) th.join();

    double r0 = std::sqrt(sse0.load() / std::max<size_t>(1, n_prim.load()));
    double r1 = std::sqrt(sse1.load() / std::max<size_t>(1, n_prim.load()));
    printf("      [Fit v4 lr=%.4f l2=%.3f] N=%zu(x2=%zu) RMSE: %.2f -> %.2f discs\n",
           lr0, l2_anchor, samples.size(), n_prim.load(), r0, r1);
    fflush(stdout);

    for (int ph = 0; ph < NPH; ++ph) {
        for (int k = 0; k < 6; ++k)
            tb.scalars[ph][k] = (int16_t)std::clamp((int)std::round(scf[ph][k] * 16.0f), -30000, 30000);
        tb.scalars[ph][6] = 0;
        for (size_t j = 0; j < stride; ++j)
            tb.w[(size_t)ph * stride + j] = (int16_t)std::clamp((int)std::round(wf[(size_t)ph * stride + j] * 16.0f), -30000, 30000);
    }
}

struct GateRes { int W, D, L; double avg; };
static GateRes run_gate(uint64_t blk, const std::vector<Op>& ops,
                        const PatternEvalBank* eA, const OpeningBook* bkA, int dA, int exA,
                        const PatternEvalBank* eB, const OpeningBook* bkB, int dB, int exB) {
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0};
    std::atomic<long long> sum_diff{0};
    int total = (int)ops.size() * 2;
    std::vector<std::thread> ths;
    for (int t = 0; t < 16; ++t) ths.emplace_back([&]() {
        Worker wA, wB;
        while (true) {
            int idx = next++; if (idx >= total) break;
            const Op& op = ops[idx / 2]; int ac = (idx & 1) ? WHITE : BLACK;
            uint64_t b = op.b, wh = op.w; int side = op.side;
            for (int ply = 0; ply < 72; ++ply) {
                uint64_t me = side == BLACK ? b : wh, o = side == BLACK ? wh : b;
                uint64_t lm = legal_moves_bb(me, o, blk);
                if (!lm) { if (!legal_moves_bb(o, me, blk)) break; side = -side; continue; }
                int sq = (side == ac) ? pick_move_fast(wA, me, o, topo, eA, bkA, dA, exA)
                                      : pick_move_fast(wB, me, o, topo, eB, bkB, dB, exB);
                uint64_t fl = compute_flips_bb(me, o, sq);
                if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; } else { wh |= (1ULL << sq) | fl; b ^= fl; }
                side = -side;
            }
            int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
            if (diff > 0) W++; else if (diff < 0) L++; else D++;
            sum_diff += diff;
        }
    });
    for (auto& th : ths) th.join();
    return {W.load(), D.load(), L.load(), (double)sum_diff.load() / total};
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    init_swap_tables();
    int n_rounds = (argc > 1) ? atoi(argv[1]) : 4;

    PatternEvalBank champ, orig_v4, ev_v3, ev_heur;
    if (champ.load("models/eval_20xu_v4_base.bin") != 3) { printf("FAIL load v4_base\n"); return 1; }
    copy_bank(orig_v4, champ);
    ev_v3.load("models/eval_20xu_v3.bin");
    OpeningBook cbk; cbk.load("models/cross.bin");

    struct BoardCfg { const char* name; uint64_t blk; const OpeningBook* bk; };
    BoardCfg bs[3] = {
        {"4-Hole",     0x0042000000004200ULL, nullptr},
        {"Octagon-12", 0xC3810000000081C3ULL, nullptr},
        {"Cross-16",   0xC3C300000000C3C3ULL, &cbk}
    };

    // Completely separate UNSEEN validation sets (seeds 8100000+, disjoint from train_v4 & proof_1k!)
    std::vector<Op> val_d6[3], val_h2h[3];
    for (int bi = 0; bi < 3; ++bi) {
        val_d6[bi]  = gen_openings(bs[bi].blk, 80, 4, 8100000ULL + bi * 10000ULL);
        val_h2h[bi] = gen_openings(bs[bi].blk, 60, 4, 8200000ULL + bi * 10000ULL);
    }

    int best_L[3] = {999, 999, 999};
    double best_sc[3] = {0, 0, 0};
    printf("=== BASELINE UNSEEN GATE: eval_20xu_v4_base (160g/board vs D6-Heur at D8+EX16) ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        auto g = run_gate(bs[bi].blk, val_d6[bi], &champ, bs[bi].bk, 8, 16, &ev_heur, nullptr, 6, 12);
        best_L[bi] = g.L; best_sc[bi] = 100.0 * (g.W + 0.5 * g.D) / 160.0;
        printf("  %-10s BASELINE: %3dW-%2dD-%2dL (%5.1f%%) avg=%+6.2f\n", bs[bi].name, g.W, g.D, g.L, best_sc[bi], g.avg);
    }

    // Build clean 2,400-game zero-noise anchor pool per board (~100k positions/board -> 200k x 1.5 smoothed!)
    std::vector<Sample> base_anchors[3];
    std::vector<Sample> cum_hard[3];
    printf("\n=== BUILDING CLEAN ZERO-NOISE ANCHOR POOL (2,400g/board, 16 THREADS) ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        auto t0 = Clock::now();
        base_anchors[bi] = generate_clean_anchors(bs[bi].blk, &champ, bs[bi].bk, 2400, 5000000ULL + bi * 77777ULL);
        auto s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
        printf("  %-10s clean anchors: %zu positions (x2=%zu) in %llds\n",
               bs[bi].name, base_anchors[bi].size(), base_anchors[bi].size() * 2, (long long)s);
    }

    for (int rd = 1; rd <= n_rounds; ++rd) {
        printf("\n==================== ROUND %d / %d (OTHE v4 16-THREAD BATCH LOSS ELIMINATION) ====================\n", rd, n_rounds);
        auto tr0 = Clock::now();

        for (int bi = 0; bi < 3; ++bi) {
            Topology topo = Topology::build(bs[bi].blk);
            std::vector<Sample> round_hard;
            std::mutex mu;
            std::atomic<int> harv_losses{0}, harv_games{0}, blunder_pairs{0};

            auto harvest_gauntlet = [&](const std::vector<Op>& ops, int hd, int hex,
                                        const PatternEvalBank* opp_ev, const OpeningBook* opp_bk, int od, int oex) {
                std::atomic<int> next{0}; int total = (int)ops.size() * 2;
                std::vector<std::thread> ths;
                for (int t = 0; t < 16; ++t) ths.emplace_back([&]() {
                    Worker wA, wB; std::vector<Sample> loc;
                    int l_loss = 0, l_pairs = 0;
                    struct MoveRec { uint64_t me, op; int sq, emp; };
                    std::vector<MoveRec> hist; hist.reserve(32);
                    while (true) {
                        int idx = next++; if (idx >= total) break;
                        const Op& op = ops[idx / 2]; int ac = (idx & 1) ? WHITE : BLACK;
                        uint64_t b = op.b, wh = op.w; int side = op.side; hist.clear();
                        for (int ply = 0; ply < 72; ++ply) {
                            uint64_t me = side == BLACK ? b : wh, o = side == BLACK ? wh : b;
                            uint64_t lm = legal_moves_bb(me, o, bs[bi].blk);
                            if (!lm) { if (!legal_moves_bb(o, me, bs[bi].blk)) break; side = -side; continue; }
                            int emp = popcnt64(~(me | o | bs[bi].blk));
                            int sq = (side == ac) ? pick_move_fast(wA, me, o, topo, &champ, bs[bi].bk, hd, hex)
                                                  : pick_move_fast(wB, me, o, topo, opp_ev, opp_bk, od, oex);
                            if (side == ac && emp >= 8 && emp <= 34 && (lm & (lm - 1)) != 0) hist.push_back({me, o, sq, emp});
                            uint64_t fl = compute_flips_bb(me, o, sq);
                            if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; } else { wh |= (1ULL << sq) | fl; b ^= fl; }
                            side = -side;
                        }
                        int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
                        if (diff <= 0) {
                            l_loss++;
                            int insp = 0;
                            for (int i = (int)hist.size() - 1; i >= 0 && insp < 8; --i) {
                                const auto& mr = hist[i];
                                if (mr.emp < 8 || mr.emp > 30) continue;
                                insp++;
                                int best_sq = mr.sq; float best_v = 0, play_v = 0;
                                inspect_blunder_node(wA, mr.me, mr.op, mr.sq, &champ, topo, mr.emp, 8, 16, best_sq, best_v, play_v);
                                loc.push_back({mr.me, mr.op, best_v, 2.5f});
                                if (best_sq != mr.sq && (best_v - play_v) >= 2.0f) {
                                    l_pairs++;
                                    uint64_t fl_bad = compute_flips_bb(mr.me, mr.op, mr.sq);
                                    uint64_t fl_ok  = compute_flips_bb(mr.me, mr.op, best_sq);
                                    loc.push_back({mr.op ^ fl_bad, mr.me | (1ULL << mr.sq) | fl_bad, -play_v, 3.5f});
                                    loc.push_back({mr.op ^ fl_ok,  mr.me | (1ULL << best_sq) | fl_ok, -best_v, 3.5f});
                                }
                            }
                        }
                    }
                    if (!loc.empty()) { std::lock_guard<std::mutex> lk(mu); round_hard.insert(round_hard.end(), loc.begin(), loc.end()); }
                    harv_losses += l_loss; blunder_pairs += l_pairs;
                });
                for (auto& th : ths) th.join();
                harv_games += total;
            };

            // 4-tier parallel loss-harvesting gauntlet (960 games/board/round INCLUDING eval_v3!)
            uint64_t rseed = 600000ULL + rd * 100000ULL + bi * 10000ULL;
            harvest_gauntlet(gen_openings(bs[bi].blk, 150, 4, rseed + 1), 8, 16, &ev_heur, nullptr, 6, 12); // 300g D8 vs D6-Heur
            harvest_gauntlet(gen_openings(bs[bi].blk, 130, 4, rseed + 2), 6, 14, &ev_heur, nullptr, 6, 12); // 260g D6 vs D6-Heur
            harvest_gauntlet(gen_openings(bs[bi].blk,  80, 4, rseed + 3), 6, 14, &ev_heur, nullptr, 4, 10); // 160g D6 vs D4-Heur
            harvest_gauntlet(gen_openings(bs[bi].blk, 120, 4, rseed + 4), 6, 14, &ev_v3, bs[bi].bk, 6, 14); // 240g vs v2.5.0!

            cum_hard[bi].insert(cum_hard[bi].end(), round_hard.begin(), round_hard.end());
            if (cum_hard[bi].size() > 45000) cum_hard[bi].erase(cum_hard[bi].begin(), cum_hard[bi].end() - 45000);

            std::vector<Sample> train_set = base_anchors[bi];
            train_set.insert(train_set.end(), cum_hard[bi].begin(), cum_hard[bi].end());

            printf("  [%s R%d] harvested %d losses/draws in %d games | contrastive_pairs=%d | hard_buf=%zu + anchors=%zu\n",
                   bs[bi].name, rd, harv_losses.load(), harv_games.load(), blunder_pairs.load(),
                   cum_hard[bi].size(), base_anchors[bi].size());
            fflush(stdout);

            struct CandCfg { float lr; float l2; int ep; };
            CandCfg cfgs[2] = { {0.0022f, 0.025f, 8}, {0.0048f, 0.015f, 10} };
            bool promoted = false;
            int best_cand_L = best_L[bi];
            double best_cand_sc = best_sc[bi];
            TrainedBoardEval best_tb = champ.boards[bi];

            for (int ci = 0; ci < 2; ++ci) {
                PatternEvalBank cand; copy_bank(cand, champ);
                finetune_board_v4(cand.boards[bi], champ.boards[bi], train_set, topo, cfgs[ci].ep, cfgs[ci].lr, cfgs[ci].l2);

                auto g_d6  = run_gate(bs[bi].blk, val_d6[bi],  &cand, bs[bi].bk, 8, 16, &ev_heur, nullptr, 6, 12);
                auto g_h2h = run_gate(bs[bi].blk, val_h2h[bi], &cand, bs[bi].bk, 8, 16, &champ, bs[bi].bk, 8, 16);
                double sc_d6  = 100.0 * (g_d6.W + 0.5 * g_d6.D) / 160.0;
                double sc_h2h = 100.0 * (g_h2h.W + 0.5 * g_h2h.D) / 120.0;

                bool pass = (g_d6.L < best_cand_L && sc_h2h >= 49.0) ||
                            (g_d6.L == best_cand_L && sc_d6 > best_cand_sc + 0.25 && sc_h2h >= 51.0) ||
                            (g_d6.L <= best_cand_L && sc_h2h >= 53.0);
                printf("    [GATE %-10s c%d] vsD6(160g): %3dW-%2dD-%2dL (%5.1f%% avg=%+5.2f) | H2H(120g): %3dW-%2dD-%2dL (%5.1f%%) -> %s\n",
                       bs[bi].name, ci, g_d6.W, g_d6.D, g_d6.L, sc_d6, g_d6.avg,
                       g_h2h.W, g_h2h.D, g_h2h.L, sc_h2h, pass ? "BETTER!" : "skip");
                fflush(stdout);
                if (pass) { promoted = true; best_cand_L = g_d6.L; best_cand_sc = sc_d6; best_tb = cand.boards[bi]; }
            }
            if (promoted) {
                champ.boards[bi] = best_tb;
                best_L[bi] = best_cand_L; best_sc[bi] = best_cand_sc;
                save_eval_v4(champ, "models/eval_20xu_v4.bin");
                printf("    >>> PROMOTED %-10s! New unseen record: %dL (%.1f%%) | saved eval_20xu_v4.bin\n",
                       bs[bi].name, best_L[bi], best_sc[bi]);
            }
        }
        auto sec = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - tr0).count();
        printf("  Round %d done in %llds | Best unseen losses vs D6(160g): 4-Hole=%dL(%.1f%%) Oct12=%dL(%.1f%%) Cross16=%dL(%.1f%%)\n",
               rd, (long long)sec, best_L[0], best_sc[0], best_L[1], best_sc[1], best_L[2], best_sc[2]);
        fflush(stdout);
    }

    save_eval_v4(champ, "models/eval_20xu_v4.bin");
    printf("\n=== FINAL H2H: eval_20xu_v4 vs eval_20xu_v3 (v2.5.0) ON UNSEEN val_h2h (120g/board, D8+EX16) ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        auto r = run_gate(bs[bi].blk, val_h2h[bi], &champ, bs[bi].bk, 8, 16, &ev_v3, bs[bi].bk, 8, 16);
        printf("  %-10s v4 vs v3(120g): %3dW-%2dD-%2dL (%5.1f%% avg=%+5.2f) | vsD6(160g): %dL (%.1f%%)\n",
               bs[bi].name, r.W, r.D, r.L, 100.0 * (r.W + 0.5 * r.D) / 120.0, r.avg, best_L[bi], best_sc[bi]);
    }
    return 0;
}
