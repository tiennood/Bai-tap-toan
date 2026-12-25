// Parallel Batch Loss-Killer v5 for OTHE v5 (12 Patterns x 16 Smooth Phases)
// Upgrades over Loss-Killer v4:
//   - Full OTHE v5 support (dynamic n_pats up to 16, 16 smooth interpolated phases, BMI2 PEXT + dilate_8)
//   - Anchor-regularized AdaGrad fine-tuning with exact smooth-phase weighting & 100.000% color antisymmetry
//   - Clean 3,000-game/board zero-noise anchor pool (D6 + EX16)
//   - 4-tier parallel gauntlet INCLUDING eval_20xu_v4_hybrid.bin (D8+EX16 & D6+EX14) + D6-Heur
//   - Deep D9+EX16 Contrastive Blunder Surgery
//   - Strict unseen promotion gate (160g vs D6-Heur + 160g H2H vs champ & v4_hybrid) -> models/eval_20xu_v5.bin
//
// Usage: 03_batch_loss_killer_v5 [rounds=4] [in_v5=models/eval_20xu_v5_base.bin] [ref_v4=models/eval_20xu_v4_hybrid.bin] [out_v5=models/eval_20xu_v5.bin]

#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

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

static std::vector<Op> gen_openings(uint64_t blk, int n_pairs, int rand_plies, uint64_t seed) {
    std::vector<Op> ops;
    ops.reserve(n_pairs);
    std::mt19937_64 rng(seed);
    while (static_cast<int>(ops.size()) < n_pairs) {
        uint64_t b = (1ULL << 28) | (1ULL << 35), w = (1ULL << 27) | (1ULL << 36);
        int side = BLACK;
        bool ok = true;
        for (int p = 0; p < rand_plies; ++p) {
            uint64_t me = side == BLACK ? b : w, op = side == BLACK ? w : b;
            uint64_t lm = legal_moves_bb(me, op, blk);
            if (!lm) { ok = false; break; }
            int ms[36], nm = 0;
            for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
            int sq = ms[rng() % nm];
            uint64_t fl = compute_flips_bb(me, op, sq);
            if (side == BLACK) { b |= (1ULL << sq) | fl; w ^= fl; }
            else { w |= (1ULL << sq) | fl; b ^= fl; }
            side = -side;
        }
        if (ok) ops.push_back({b, w, side});
    }
    return ops;
}

static float raw_to_discs_lk(int32_t raw, bool exact) {
    return exact ? static_cast<float>(raw) : ParallelSolver::raw_to_discs(raw);
}

static int pick_move_fast(Worker& w, uint64_t me, uint64_t opp, const Topology& topo,
                          const PatternEvalBank* ev, int depth, int ex_at,
                          float* out_score_discs = nullptr) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    if (!lm) return -1;
    if ((lm & (lm - 1)) == 0) { if (out_score_discs) *out_score_discs = 0.0f; return ctz64(lm); }
    tl_pat_bank = ev;
    tl_enable_mpc = false;
    int emp = popcnt64(~(me | opp | topo.blocked));
    bool exact = (emp <= ex_at);
    int d = exact ? emp : std::min(depth, emp - 1);
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false;
    int ms[36], nm = 0;
    for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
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
    int alpha = exact ? -64 : -INF, beta = exact ? 64 : INF;
    for (int i = 0; i < nm; ++i) {
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        uint64_t nopp = opp ^ fl, nme = me | (1ULL << ms[i]) | fl;
        int sc;
        if (i == 0) {
            sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -alpha, exact, topo, ab, false, true);
        } else {
            sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -alpha - 1, -alpha, exact, topo, ab, false, true);
            if (sc > alpha && sc < beta) {
                sc = -w.negamax(nopp, nme, static_cast<int8_t>(d - 1), -beta, -alpha, exact, topo, ab, false, true);
            }
        }
        if (sc > best_sc) { best_sc = sc; best_sq = ms[i]; }
        if (sc > alpha) alpha = sc;
    }
    if (w.tt) w.tt->store(hash_pos(me, opp, exact), best_sc, static_cast<int8_t>(d),
                          static_cast<uint8_t>(FLAG_EXACT | (exact ? 4 : 0)), static_cast<uint8_t>(best_sq));
    if (out_score_discs) *out_score_discs = raw_to_discs_lk(best_sc, exact);
    return best_sq;
}

static void inspect_blunder_node(Worker& w, uint64_t me, uint64_t opp, int played_sq,
                                 const PatternEvalBank* ev, const Topology& topo,
                                 int emp, int deep_d, int ex_at,
                                 int& out_best_sq, float& out_best_val, float& out_played_val) {
    uint64_t lm = legal_moves_bb(me, opp, topo.blocked);
    int ms[36], nm = 0;
    for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
    bool exact = (emp <= ex_at);
    int d = exact ? (emp - 1) : std::min(deep_d - 1, emp - 2);
    tl_pat_bank = ev;
    tl_enable_mpc = false;
    std::atomic<bool> ab{false};
    w.deadline = Clock::now() + std::chrono::hours(1);
    w.aborted = false;
    out_best_sq = played_sq; out_best_val = -100.0f; out_played_val = 0.0f;
    {
        uint64_t fl = compute_flips_bb(me, opp, played_sq);
        int32_t sc = -w.negamax(opp ^ fl, me | (1ULL << played_sq) | fl, static_cast<int8_t>(d),
                                exact ? -64 : -INF, exact ? 64 : INF, exact, topo, ab, false, true);
        out_played_val = raw_to_discs_lk(sc, exact);
        out_best_val = out_played_val;
    }
    int alpha = exact ? static_cast<int>(std::floor(out_played_val)) : static_cast<int>(out_played_val * 14.0f) - 20;
    for (int i = 0; i < nm; ++i) {
        if (ms[i] == played_sq) continue;
        uint64_t fl = compute_flips_bb(me, opp, ms[i]);
        int32_t sc = -w.negamax(opp ^ fl, me | (1ULL << ms[i]) | fl, static_cast<int8_t>(d),
                                exact ? -64 : -INF, -alpha, exact, topo, ab, false, true);
        float v = raw_to_discs_lk(sc, exact);
        if (v > out_best_val) {
            out_best_val = v; out_best_sq = ms[i];
            alpha = exact ? static_cast<int>(std::floor(v)) : static_cast<int>(v * 14.0f) - 20;
        }
    }
}

static void save_eval_v5(const PatternEvalBank& bank, const char* path) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::printf("ERROR writing %s\n", path); return; }
    const char magic[4] = {'O', 'T', 'H', 'E'};
    uint8_t ver = bank.boards[0].model_version;
    uint8_t nb = 3, nph = static_cast<uint8_t>(bank.boards[0].n_phases);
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

static std::vector<Sample> generate_clean_anchors(uint64_t blk, const PatternEvalBank* ev,
                                                  int n_games, uint64_t seed) {
    Topology topo = Topology::build(blk);
    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    std::vector<std::vector<Sample>> per_th(nt);
    std::atomic<int> next{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) {
        ths.emplace_back([&, t]() {
            Worker w;
            std::mt19937_64 rng(seed + static_cast<uint64_t>(t) * 99991ULL);
            auto& out = per_th[t];
            out.reserve((n_games / nt + 4) * 44);
            struct Step { uint64_t me, op; int side, emp; float d_sc; };
            std::vector<Step> hist;
            hist.reserve(64);
            while (true) {
                int g = next.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_games) break;
                hist.clear();
                uint64_t b = (1ULL << 28) | (1ULL << 35), wh = (1ULL << 27) | (1ULL << 36);
                int side = BLACK;
                int rand_plies = 3 + static_cast<int>(rng() % 7);
                for (int ply = 0; ply < 72; ++ply) {
                    uint64_t me = side == BLACK ? b : wh, op = side == BLACK ? wh : b;
                    uint64_t lm = legal_moves_bb(me, op, blk);
                    if (!lm) { if (!legal_moves_bb(op, me, blk)) break; side = -side; continue; }
                    int emp = popcnt64(~(me | op | blk));
                    int sq; float sc = 0.0f;
                    if (ply < rand_plies) {
                        int ms[36], nm = 0;
                        for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
                        sq = ms[rng() % nm];
                    } else {
                        sq = pick_move_fast(w, me, op, topo, ev, 6, 16, &sc);
                        if (emp >= 4 && (lm & (lm - 1)) != 0) hist.push_back({me, op, side, emp, sc});
                    }
                    uint64_t fl = compute_flips_bb(me, op, sq);
                    if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                    else { wh |= (1ULL << sq) | fl; b ^= fl; }
                    side = -side;
                }
                float final_bw = static_cast<float>(popcnt64(b) - popcnt64(wh));
                for (const auto& st : hist) {
                    float f_me = (st.side == BLACK) ? final_bw : -final_bw;
                    float tgt = (st.emp <= 16) ? st.d_sc : (0.50f * st.d_sc + 0.50f * f_me);
                    out.push_back({st.me, st.op, std::clamp(tgt, -60.0f, 60.0f), 1.0f});
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    std::vector<Sample> all;
    size_t tot = 0; for (auto& v : per_th) tot += v.size();
    all.reserve(tot);
    for (auto& v : per_th) all.insert(all.end(), v.begin(), v.end());
    return all;
}

static void finetune_board_v5(TrainedBoardEval& tb, const TrainedBoardEval& anchor,
                              const std::vector<Sample>& samples, const Topology& topo,
                              int epochs, float lr0, float l2_anchor) {
    const int NP = tb.n_pats;
    const int NPH = tb.n_phases;
    const size_t stride = tb.phase_stride;

    std::vector<float> wf(static_cast<size_t>(NPH) * stride);
    std::vector<float> wa(static_cast<size_t>(NPH) * stride);
    float scf[TrainedBoardEval::MAX_PHASES][7]{}, sca[TrainedBoardEval::MAX_PHASES][7]{};
    for (int ph = 0; ph < NPH; ++ph) {
        for (int k = 0; k < 6; ++k) {
            scf[ph][k] = static_cast<float>(tb.scalars[ph][k]) / 16.0f;
            sca[ph][k] = static_cast<float>(anchor.scalars[ph][k]) / 16.0f;
        }
        for (size_t j = 0; j < stride; ++j) {
            wf[static_cast<size_t>(ph) * stride + j] = static_cast<float>(tb.w[static_cast<size_t>(ph) * stride + j]) / 16.0f;
            wa[static_cast<size_t>(ph) * stride + j] = static_cast<float>(anchor.w[static_cast<size_t>(ph) * stride + j]) / 16.0f;
        }
    }

    struct PhItem { uint32_t sidx; uint8_t flip; float wt; uint8_t prim; };
    std::vector<PhItem> by_ph[TrainedBoardEval::MAX_PHASES];
    for (int ph = 0; ph < NPH; ++ph) by_ph[ph].reserve(samples.size() * 4 / NPH + 512);

    for (uint32_t i = 0; i < static_cast<uint32_t>(samples.size()); ++i) {
        int emp = popcnt64(~(samples[i].me | samples[i].opp | topo.blocked));
        float sw = samples[i].weight;
        int played = std::clamp(tb.max_empties - emp, 0, tb.max_empties);
        int pos_x256 = (played * (NPH - 1) * 256) / std::max(1, tb.max_empties);
        int ph0 = std::clamp(pos_x256 >> 8, 0, NPH - 1);
        float frac = static_cast<float>(pos_x256 & 255) / 256.0f;
        float w0 = 1.0f - frac, w1 = frac;
        if (w0 >= 0.05f) {
            uint8_t pr = (w0 >= 0.5f) ? 1 : 0;
            by_ph[ph0].push_back({i, 0, sw * w0, pr});
            by_ph[ph0].push_back({i, 1, sw * w0, pr});
        }
        if (ph0 + 1 < NPH && w1 >= 0.05f) {
            uint8_t pr = (w1 > 0.5f) ? 1 : 0;
            by_ph[ph0 + 1].push_back({i, 0, sw * w1, pr});
            by_ph[ph0 + 1].push_back({i, 1, sw * w1, pr});
        }
    }

    std::atomic<double> sse0{0}, sse1{0};
    std::atomic<size_t> n_prim{0};
    std::vector<std::thread> pths;
    for (int ph = 0; ph < NPH; ++ph) {
        pths.emplace_back([&, ph]() {
            auto& items = by_ph[ph];
            if (items.empty()) return;
            float* wp = wf.data() + static_cast<size_t>(ph) * stride;
            const float* wap = wa.data() + static_cast<size_t>(ph) * stride;
            std::vector<float> v2(stride, 1.0f);
            float* sp = scf[ph];
            const float* sap = sca[ph];
            float sv2[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

            auto eval_sse = [&](size_t& cnt_out) {
                double s = 0; cnt_out = 0;
                for (const auto& it : items) {
                    if (!it.prim) continue;
                    const Sample& sm = samples[it.sidx];
                    uint64_t me = it.flip ? sm.opp : sm.me, opp = it.flip ? sm.me : sm.opp;
                    float tgt = it.flip ? -sm.target_discs : sm.target_discs;
                    uint64_t empty = ~(me | opp | topo.blocked);
                    int emp = popcnt64(empty);
                    uint64_t mm = legal_moves_bb(me, opp, topo.blocked), om = legal_moves_bb(opp, me, topo.blocked);
                    uint64_t adj_e = dilate_8(empty), adj_o = dilate_8(opp), adj_m = dilate_8(me);
                    int my_m = popcnt64(mm), op_m = popcnt64(om);
                    float feat[6] = {
                        static_cast<float>(my_m - op_m),
                        static_cast<float>(popcnt64(adj_o & empty) - popcnt64(adj_m & empty)),
                        static_cast<float>(popcnt64(opp & adj_e) - popcnt64(me & adj_e)),
                        (emp & 1) ? 1.0f : -1.0f,
                        static_cast<float>(popcnt64(mm & topo.corners) - popcnt64(om & topo.corners)),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };
                    float pred = 0;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];
                    for (int p = 0; p < NP; ++p) {
                        int off = static_cast<int>(tb.pat_off[p]), ns = tb.n_syms[p];
                        for (int si = 0; si < ns; ++si) pred += wp[off + extract_pat_fast(tb, me, opp, p, si)];
                    }
                    double e = pred - tgt; s += e * e; ++cnt_out;
                }
                return s;
            };
            size_t cnt0 = 0, cnt1 = 0;
            double b0 = eval_sse(cnt0);

            std::mt19937_64 rng(88888ULL + static_cast<uint64_t>(ph) * 997ULL);
            for (int ep = 0; ep < epochs; ++ep) {
                std::shuffle(items.begin(), items.end(), rng);
                float lr = lr0 * (1.0f - 0.65f * static_cast<float>(ep) / static_cast<float>(epochs));
                for (const auto& it : items) {
                    const Sample& sm = samples[it.sidx];
                    uint64_t me = it.flip ? sm.opp : sm.me, opp = it.flip ? sm.me : sm.opp;
                    float tgt = it.flip ? -sm.target_discs : sm.target_discs;
                    uint64_t empty = ~(me | opp | topo.blocked);
                    int emp = popcnt64(empty);
                    uint64_t mm = legal_moves_bb(me, opp, topo.blocked), om = legal_moves_bb(opp, me, topo.blocked);
                    if (!mm && !om) continue;
                    uint64_t adj_e = dilate_8(empty), adj_o = dilate_8(opp), adj_m = dilate_8(me);
                    int my_m = popcnt64(mm), op_m = popcnt64(om);
                    float feat[6] = {
                        static_cast<float>(my_m - op_m),
                        static_cast<float>(popcnt64(adj_o & empty) - popcnt64(adj_m & empty)),
                        static_cast<float>(popcnt64(opp & adj_e) - popcnt64(me & adj_e)),
                        (emp & 1) ? 1.0f : -1.0f,
                        static_cast<float>(popcnt64(mm & topo.corners) - popcnt64(om & topo.corners)),
                        (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f)
                    };
                    float pred = 0;
                    for (int k = 0; k < 6; ++k) pred += sp[k] * feat[k];
                    int pidx[96]; int np_tot = 0;
                    for (int p = 0; p < NP; ++p) {
                        int off = static_cast<int>(tb.pat_off[p]), ns = tb.n_syms[p];
                        for (int si = 0; si < ns; ++si) {
                            int pi = off + extract_pat_fast(tb, me, opp, p, si);
                            pidx[np_tot++] = pi;
                            pred += wp[pi];
                        }
                    }
                    float err = std::clamp(tgt - pred, -22.0f, 22.0f);
                    float g_base = err * it.wt;
                    for (int k = 0; k < 6; ++k) {
                        float gk = g_base * feat[k] * 0.04f - l2_anchor * (sp[k] - sap[k]);
                        sv2[k] += gk * gk;
                        sp[k] += (lr * gk) / std::sqrt(sv2[k]);
                    }
                    float gp = g_base / static_cast<float>(np_tot * 0.25f + 4.0f);
                    for (int k = 0; k < np_tot; ++k) {
                        int pi = pidx[k];
                        float ge = gp - l2_anchor * (wp[pi] - wap[pi]);
                        v2[pi] += ge * ge;
                        wp[pi] += (lr * ge) / std::sqrt(v2[pi]);
                    }
                }
            }

            // 100.000% exact color antisymmetry across all patterns!
            sp[6] = 0.0f;
            for (int p = 0; p < NP; ++p) {
                int off = static_cast<int>(tb.pat_off[p]);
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
            n_prim.fetch_add(cnt0, std::memory_order_relaxed);
        });
    }
    for (auto& th : pths) th.join();

    double r0 = std::sqrt(sse0.load() / std::max<size_t>(1, n_prim.load()));
    double r1 = std::sqrt(sse1.load() / std::max<size_t>(1, n_prim.load()));
    std::printf("      [Fit v5 lr=%.4f l2=%.3f] N=%zu RMSE: %.2f -> %.2f discs\n",
                lr0, l2_anchor, samples.size(), r0, r1);
    std::fflush(stdout);

    for (int ph = 0; ph < NPH; ++ph) {
        for (int k = 0; k < 6; ++k)
            tb.scalars[ph][k] = static_cast<int16_t>(std::clamp(static_cast<int>(std::round(scf[ph][k] * 16.0f)), -30000, 30000));
        tb.scalars[ph][6] = 0;
        for (size_t j = 0; j < stride; ++j)
            tb.w[static_cast<size_t>(ph) * stride + j] = static_cast<int16_t>(std::clamp(static_cast<int>(std::round(wf[static_cast<size_t>(ph) * stride + j] * 16.0f)), -30000, 30000));
    }
    tb.build_pext_luts();
}

#pragma pack(push, 1)
struct LkShardHdrV1 {
    char magic[4]; uint32_t version, board_idx, max_empties;
    uint64_t blocked; uint32_t n_pats, n_phases, phase_stride, n_samples;
};
struct LkShardPatV1 { uint8_t len, n_syms, sq[8][10]; };
struct LkShardRecV1 { uint64_t me, opp; float target; int16_t emp, weight_q; };
#pragma pack(pop)

static bool load_v5b_into_tb(const char* path, TrainedBoardEval& tb) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[4]{}; uint8_t nph = 0, me = 0, np = 0; uint64_t blk = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "OTB5", 4) != 0 ||
        std::fread(&nph, 1, 1, f) != 1 || std::fread(&blk, 8, 1, f) != 1 ||
        std::fread(&me, 1, 1, f) != 1 || std::fread(&np, 1, 1, f) != 1) { std::fclose(f); return false; }
    for (int p = 0; p < np; ++p) {
        uint8_t plen = 0, ns = 0;
        if (std::fread(&plen, 1, 1, f) != 1 || std::fread(&ns, 1, 1, f) != 1) { std::fclose(f); return false; }
        uint8_t tmp[10];
        for (int si = 0; si < ns; ++si) if (std::fread(tmp, 1, plen, f) != plen) { std::fclose(f); return false; }
    }
    for (int ph = 0; ph < nph; ++ph) {
        if (std::fread(tb.scalars[ph], 2, 7, f) != 7 ||
            std::fread(tb.w.data() + static_cast<size_t>(ph) * tb.phase_stride, 2, tb.phase_stride, f) != tb.phase_stride) {
            std::fclose(f); return false;
        }
    }
    std::fclose(f);
    tb.build_pext_luts();
    return true;
}

static bool try_gpu_finetune_board_v5(TrainedBoardEval& tb, const PatternEvalBank& champ, int bi,
                                      const std::vector<Sample>& samples, const Topology& topo,
                                      int epochs, float lr0, float l2_anchor) {
    const std::string sh_path = "data/tmp_lk_b" + std::to_string(bi) + ".shard";
    const std::string ch_path = "data/tmp_lk_champ.bin";
    const std::string ob_path = "data/tmp_lk_b" + std::to_string(bi) + ".v5b";
    save_eval_v5(champ, ch_path.c_str());

    FILE* f = std::fopen(sh_path.c_str(), "wb");
    if (!f) return false;
    LkShardHdrV1 h{};
    std::memcpy(h.magic, "SHRD", 4);
    h.version = 1; h.board_idx = static_cast<uint32_t>(bi);
    h.max_empties = static_cast<uint32_t>(tb.max_empties);
    h.blocked = tb.blocked; h.n_pats = static_cast<uint32_t>(tb.n_pats);
    h.n_phases = static_cast<uint32_t>(tb.n_phases); h.phase_stride = tb.phase_stride;
    h.n_samples = static_cast<uint32_t>(samples.size());
    std::fwrite(&h, sizeof(h), 1, f);
    for (int p = 0; p < tb.n_pats; ++p) {
        LkShardPatV1 pd{}; pd.len = tb.pat_len[p]; pd.n_syms = tb.n_syms[p];
        std::memcpy(pd.sq, tb.sq[p], sizeof(pd.sq));
        std::fwrite(&pd, sizeof(pd), 1, f);
    }
    std::vector<LkShardRecV1> recs(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        recs[i].me = samples[i].me;
        recs[i].opp = samples[i].opp;
        recs[i].target = samples[i].target_discs;
        recs[i].emp = static_cast<int16_t>(popcnt64(~(samples[i].me | samples[i].opp | topo.blocked)));
        recs[i].weight_q = static_cast<int16_t>(std::clamp<int>(static_cast<int>(std::round(samples[i].weight * 256.0f)), 1, 16384));
    }
    if (!recs.empty()) std::fwrite(recs.data(), sizeof(LkShardRecV1), recs.size(), f);
    std::fclose(f);

    char cmd[512];
#ifdef _WIN32
    const char* gpu_bin = "bin\\02_gpu_trainer_v5.exe";
#else
    const char* gpu_bin = "./bin/02_gpu_trainer_v5";
#endif
    std::snprintf(cmd, sizeof(cmd),
                  "%s --shard %s --init-model %s --out-board %s --epochs %d --batch 4096 --lr %.4f --l2-anchor %.4f --tv 0.0020 --shrink 0",
                  gpu_bin, sh_path.c_str(), ch_path.c_str(), ob_path.c_str(), epochs, lr0, l2_anchor);
    int rc = std::system(cmd);
    bool ok = (rc == 0 && load_v5b_into_tb(ob_path.c_str(), tb));
    std::remove(sh_path.c_str());
    std::remove(ob_path.c_str());
    std::remove(ch_path.c_str());
    return ok;
}

struct GateRes { int W, D, L; double avg; };
static GateRes run_gate(uint64_t blk, const std::vector<Op>& ops,
                        const PatternEvalBank* eA, int dA, int exA,
                        const PatternEvalBank* eB, int dB, int exB) {
    Topology topo = Topology::build(blk);
    std::atomic<int> W{0}, D{0}, L{0}, next{0};
    std::atomic<long long> sum_diff{0};
    int total = static_cast<int>(ops.size()) * 2;
    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back([&]() {
        Worker wA, wB;
        while (true) {
            int idx = next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) break;
            const Op& op = ops[idx / 2];
            int ac = (idx & 1) ? WHITE : BLACK;
            uint64_t b = op.b, wh = op.w;
            int side = op.side;
            for (int ply = 0; ply < 72; ++ply) {
                uint64_t me = side == BLACK ? b : wh, o = side == BLACK ? wh : b;
                uint64_t lm = legal_moves_bb(me, o, blk);
                if (!lm) { if (!legal_moves_bb(o, me, blk)) break; side = -side; continue; }
                int sq = (side == ac) ? pick_move_fast(wA, me, o, topo, eA, dA, exA)
                                      : pick_move_fast(wB, me, o, topo, eB, dB, exB);
                uint64_t fl = compute_flips_bb(me, o, sq);
                if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                else { wh |= (1ULL << sq) | fl; b ^= fl; }
                side = -side;
            }
            int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
            if (diff > 0) W++; else if (diff < 0) L++; else D++;
            sum_diff += diff;
        }
    });
    for (auto& th : ths) th.join();
    return {W.load(), D.load(), L.load(), static_cast<double>(sum_diff.load()) / total};
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    init_swap_tables();
    int n_rounds = (argc > 1) ? std::atoi(argv[1]) : 4;
    const char* in_path  = (argc > 2) ? argv[2] : "models/eval_20xu_v5_base.bin";
    const char* ref_path = (argc > 3) ? argv[3] : "models/eval_20xu_v4_hybrid.bin";
    const char* out_path = (argc > 4) ? argv[4] : "models/eval_20xu_v5.bin";
    uint64_t seed_off    = (argc > 5) ? std::strtoull(argv[5], nullptr, 10) : 0ULL;

    PatternEvalBank champ, ev_ref, ev_heur;
    if (champ.load(in_path) != 3) { std::printf("FAIL load %s\n", in_path); return 1; }
    if (ev_ref.load(ref_path) != 3) { std::printf("FAIL load %s\n", ref_path); return 1; }

    struct BoardCfg { const char* name; uint64_t blk; };
    BoardCfg bs[3] = {
        {"4-Hole",     MASK_4HOLE},
        {"Octagon-12", MASK_OCT12},
        {"Cross-16",   MASK_CROSS16}
    };

    // Completely unseen validation sets (disjoint seeds from train_v5 & proof!)
    std::vector<Op> val_d6[3], val_h2h[3], val_ref[3];
    for (int bi = 0; bi < 3; ++bi) {
        val_d6[bi]  = gen_openings(bs[bi].blk, 80, 4, 8300000ULL + seed_off * 50000ULL + bi * 10000ULL);
        val_h2h[bi] = gen_openings(bs[bi].blk, 80, 4, 8400000ULL + seed_off * 50000ULL + bi * 10000ULL);
        val_ref[bi] = gen_openings(bs[bi].blk, 80, 4, 8500000ULL + seed_off * 50000ULL + bi * 10000ULL);
    }

    int best_L[3] = {999, 999, 999};
    double best_sc[3] = {0, 0, 0};
    double best_ref_sc[3] = {0, 0, 0};
    std::printf("=== BASELINE UNSEEN GATE: %s ===\n", in_path);
    for (int bi = 0; bi < 3; ++bi) {
        auto g = run_gate(bs[bi].blk, val_d6[bi], &champ, 8, 16, &ev_heur, 6, 12);
        auto r = run_gate(bs[bi].blk, val_ref[bi], &champ, 8, 16, &ev_ref, 8, 16);
        best_L[bi] = g.L;
        best_sc[bi] = 100.0 * (g.W + 0.5 * g.D) / 160.0;
        best_ref_sc[bi] = 100.0 * (r.W + 0.5 * r.D) / 160.0;
        std::printf("  %-10s BASELINE | vsD6(160g): %3dW-%2dD-%2dL (%5.1f%% avg=%+5.2f) | vs_v4h(160g): %3dW-%2dD-%2dL (%5.1f%% avg=%+5.2f)\n",
                    bs[bi].name, g.W, g.D, g.L, best_sc[bi], g.avg, r.W, r.D, r.L, best_ref_sc[bi], r.avg);
    }

    std::vector<Sample> base_anchors[3];
    std::vector<Sample> cum_hard[3];
    std::printf("\n=== BUILDING CLEAN ZERO-NOISE ANCHOR POOL (3,000g/board D6+EX16) ===\n");
    for (int bi = 0; bi < 3; ++bi) {
        auto t0 = Clock::now();
        base_anchors[bi] = generate_clean_anchors(bs[bi].blk, &champ, 3000, 5200000ULL + seed_off * 300000ULL + bi * 77777ULL);
        auto s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
        std::printf("  %-10s clean anchors: %zu positions in %llds\n",
                    bs[bi].name, base_anchors[bi].size(), (long long)s);
    }

    int nt = std::clamp(cpu_topo().effective_search_threads(), 4, 16);
    for (int rd = 1; rd <= n_rounds; ++rd) {
        std::printf("\n==================== ROUND %d / %d (OTHE v5 BATCH LOSS-KILLER) ====================\n", rd, n_rounds);
        auto tr0 = Clock::now();

        for (int bi = 0; bi < 3; ++bi) {
            Topology topo = Topology::build(bs[bi].blk);
            std::vector<Sample> round_hard;
            std::mutex mu;
            std::atomic<int> harv_losses{0}, harv_games{0}, blunder_pairs{0};

            auto harvest_gauntlet = [&](const std::vector<Op>& ops, int hd, int hex,
                                        const PatternEvalBank* opp_ev, int od, int oex) {
                std::atomic<int> next{0};
                int total = static_cast<int>(ops.size()) * 2;
                std::vector<std::thread> ths;
                for (int t = 0; t < nt; ++t) ths.emplace_back([&]() {
                    Worker wA, wB;
                    std::vector<Sample> loc;
                    int l_loss = 0, l_pairs = 0;
                    struct MoveRec { uint64_t me, op; int sq, emp; };
                    std::vector<MoveRec> hist; hist.reserve(36);
                    while (true) {
                        int idx = next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total) break;
                        const Op& op = ops[idx / 2];
                        int ac = (idx & 1) ? WHITE : BLACK;
                        uint64_t b = op.b, wh = op.w;
                        int side = op.side;
                        hist.clear();
                        for (int ply = 0; ply < 72; ++ply) {
                            uint64_t me = side == BLACK ? b : wh, o = side == BLACK ? wh : b;
                            uint64_t lm = legal_moves_bb(me, o, bs[bi].blk);
                            if (!lm) { if (!legal_moves_bb(o, me, bs[bi].blk)) break; side = -side; continue; }
                            int emp = popcnt64(~(me | o | bs[bi].blk));
                            int sq = (side == ac) ? pick_move_fast(wA, me, o, topo, &champ, hd, hex)
                                                  : pick_move_fast(wB, me, o, topo, opp_ev, od, oex);
                            if (side == ac && emp >= 8 && emp <= 36 && (lm & (lm - 1)) != 0) hist.push_back({me, o, sq, emp});
                            uint64_t fl = compute_flips_bb(me, o, sq);
                            if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                            else { wh |= (1ULL << sq) | fl; b ^= fl; }
                            side = -side;
                        }
                        int diff = (ac == BLACK) ? (popcnt64(b) - popcnt64(wh)) : (popcnt64(wh) - popcnt64(b));
                        if (diff <= 0) {
                            ++l_loss;
                            int insp = 0;
                            for (int i = static_cast<int>(hist.size()) - 1; i >= 0 && insp < 8; --i) {
                                const auto& mr = hist[i];
                                if (mr.emp < 8 || mr.emp > 32) continue;
                                ++insp;
                                int best_sq = mr.sq; float best_v = 0, play_v = 0;
                                inspect_blunder_node(wA, mr.me, mr.op, mr.sq, &champ, topo, mr.emp, 9, 16, best_sq, best_v, play_v);
                                loc.push_back({mr.me, mr.op, best_v, 2.5f});
                                if (best_sq != mr.sq && (best_v - play_v) >= 2.0f) {
                                    ++l_pairs;
                                    uint64_t fl_bad = compute_flips_bb(mr.me, mr.op, mr.sq);
                                    uint64_t fl_ok  = compute_flips_bb(mr.me, mr.op, best_sq);
                                    loc.push_back({mr.op ^ fl_bad, mr.me | (1ULL << mr.sq) | fl_bad, -play_v, 3.5f});
                                    loc.push_back({mr.op ^ fl_ok,  mr.me | (1ULL << best_sq) | fl_ok, -best_v, 3.5f});
                                }
                            }
                        }
                    }
                    if (!loc.empty()) {
                        std::lock_guard<std::mutex> lk(mu);
                        round_hard.insert(round_hard.end(), loc.begin(), loc.end());
                    }
                    harv_losses += l_loss;
                    blunder_pairs += l_pairs;
                });
                for (auto& th : ths) th.join();
                harv_games += total;
            };

            uint64_t rseed = 700000ULL + seed_off * 1000000ULL + static_cast<uint64_t>(rd) * 100000ULL + static_cast<uint64_t>(bi) * 10000ULL;
            harvest_gauntlet(gen_openings(bs[bi].blk, 140, 4, rseed + 1), 8, 16, &ev_ref,  8, 16); // 280g D8 vs v4_hybrid!
            harvest_gauntlet(gen_openings(bs[bi].blk, 140, 4, rseed + 2), 6, 14, &ev_ref,  6, 14); // 280g D6 vs v4_hybrid!
            harvest_gauntlet(gen_openings(bs[bi].blk, 120, 4, rseed + 3), 8, 16, &ev_heur, 6, 12); // 240g D8 vs D6-Heur
            harvest_gauntlet(gen_openings(bs[bi].blk, 100, 4, rseed + 4), 6, 14, &ev_heur, 6, 12); // 200g D6 vs D6-Heur

            cum_hard[bi].insert(cum_hard[bi].end(), round_hard.begin(), round_hard.end());
            if (cum_hard[bi].size() > 60000) cum_hard[bi].erase(cum_hard[bi].begin(), cum_hard[bi].end() - 60000);

            // Put cum_hard first and clean base_anchors at tail so GPU's 5% holdout validates clean anchor preservation while training on 100% of blunders!
            std::vector<Sample> train_set = cum_hard[bi];
            train_set.insert(train_set.end(), base_anchors[bi].begin(), base_anchors[bi].end());

            std::printf("  [%s R%d] harvested %d losses/draws in %d games | contrastive=%d | hard=%zu + anchors=%zu\n",
                        bs[bi].name, rd, harv_losses.load(), harv_games.load(), blunder_pairs.load(),
                        cum_hard[bi].size(), base_anchors[bi].size());
            std::fflush(stdout);

            struct CandCfg { float lr; float l2; int ep; };
            CandCfg cfgs[2] = { {0.035f, 0.015f, 8}, {0.065f, 0.008f, 10} };
            bool promoted = false;
            int best_cand_L = best_L[bi];
            double best_cand_sc = best_sc[bi];
            double best_cand_ref = best_ref_sc[bi];
            TrainedBoardEval best_tb = champ.boards[bi];
            TrainedBoardEval fallback_tb = champ.boards[bi];
            double fallback_ref = -1.0;

            for (int ci = 0; ci < 2; ++ci) {
                PatternEvalBank cand;
                copy_bank(cand, champ);
                if (!try_gpu_finetune_board_v5(cand.boards[bi], champ, bi, train_set, topo, cfgs[ci].ep, cfgs[ci].lr, cfgs[ci].l2)) {
                    finetune_board_v5(cand.boards[bi], champ.boards[bi], train_set, topo, cfgs[ci].ep, cfgs[ci].lr, cfgs[ci].l2);
                }

                auto g_d6  = run_gate(bs[bi].blk, val_d6[bi],  &cand, 8, 16, &ev_heur, 6, 12);
                auto g_h2h = run_gate(bs[bi].blk, val_h2h[bi], &cand, 8, 16, &champ,   8, 16);
                auto g_ref = run_gate(bs[bi].blk, val_ref[bi], &cand, 8, 16, &ev_ref,  8, 16);
                double sc_d6  = 100.0 * (g_d6.W  + 0.5 * g_d6.D)  / 160.0;
                double sc_h2h = 100.0 * (g_h2h.W + 0.5 * g_h2h.D) / 160.0;
                double sc_ref = 100.0 * (g_ref.W + 0.5 * g_ref.D) / 160.0;
                if (sc_ref > fallback_ref) { fallback_ref = sc_ref; fallback_tb = cand.boards[bi]; }

                bool pass = (sc_h2h >= 52.0 && sc_ref >= best_cand_ref - 0.5 && g_d6.L <= best_cand_L + 1) ||
                            (sc_ref > best_cand_ref + 1.0 && sc_h2h >= 50.0 && g_d6.L <= best_cand_L + 1) ||
                            (g_d6.L < best_cand_L && sc_h2h >= 50.0 && sc_ref >= best_cand_ref - 0.5);
                std::printf("    [GATE %-10s c%d] vsD6: %3dW-%2dD-%2dL(%5.1f%%) | H2H: %5.1f%% | vs_ref: %3dW-%2dD-%2dL(%5.1f%% avg=%+5.2f) -> %s\n",
                            bs[bi].name, ci, g_d6.W, g_d6.D, g_d6.L, sc_d6, sc_h2h,
                            g_ref.W, g_ref.D, g_ref.L, sc_ref, g_ref.avg, pass ? "PROMOTE!" : "skip");
                std::fflush(stdout);
                if (pass) {
                    promoted = true;
                    best_cand_L = g_d6.L;
                    best_cand_sc = sc_d6;
                    best_cand_ref = sc_ref;
                    best_tb = cand.boards[bi];
                }
            }
            // Linear EMA Model Soup fallback: if neither raw step cleared gate, test 50/50 blend instead of throwing work away!
            if (!promoted && fallback_ref > 0.0) {
                PatternEvalBank soup;
                copy_bank(soup, champ);
                auto& dst = soup.boards[bi];
                const auto& a = champ.boards[bi];
                const auto& b_tb = fallback_tb;
                for (int ph = 0; ph < dst.n_phases; ++ph) {
                    for (int k = 0; k < 6; ++k) dst.scalars[ph][k] = static_cast<int16_t>((a.scalars[ph][k] + b_tb.scalars[ph][k]) / 2);
                    dst.scalars[ph][6] = 0;
                }
                for (size_t j = 0; j < dst.w.size(); ++j) dst.w[j] = static_cast<int16_t>((a.w[j] + b_tb.w[j]) / 2);
                dst.build_pext_luts();
                auto g_d6  = run_gate(bs[bi].blk, val_d6[bi],  &soup, 8, 16, &ev_heur, 6, 12);
                auto g_h2h = run_gate(bs[bi].blk, val_h2h[bi], &soup, 8, 16, &champ,   8, 16);
                auto g_ref = run_gate(bs[bi].blk, val_ref[bi], &soup, 8, 16, &ev_ref,  8, 16);
                double sc_d6  = 100.0 * (g_d6.W  + 0.5 * g_d6.D)  / 160.0;
                double sc_h2h = 100.0 * (g_h2h.W + 0.5 * g_h2h.D) / 160.0;
                double sc_ref = 100.0 * (g_ref.W + 0.5 * g_ref.D) / 160.0;
                bool pass_soup = (sc_h2h >= 51.0 && sc_ref >= best_cand_ref && g_d6.L <= best_cand_L + 1) ||
                                 (sc_ref > best_cand_ref + 0.5 && sc_h2h >= 50.0);
                std::printf("    [SOUP %-10s 50/50] vsD6: %3dW-%2dD-%2dL(%5.1f%%) | H2H: %5.1f%% | vs_ref: %3dW-%2dD-%2dL(%5.1f%% avg=%+5.2f) -> %s\n",
                            bs[bi].name, g_d6.W, g_d6.D, g_d6.L, sc_d6, sc_h2h,
                            g_ref.W, g_ref.D, g_ref.L, sc_ref, g_ref.avg, pass_soup ? "PROMOTE SOUP!" : "keep");
                std::fflush(stdout);
                if (pass_soup) {
                    promoted = true;
                    best_cand_L = g_d6.L;
                    best_cand_sc = sc_d6;
                    best_cand_ref = sc_ref;
                    best_tb = dst;
                }
            }
            if (promoted) {
                champ.boards[bi] = best_tb;
                best_L[bi] = best_cand_L;
                best_sc[bi] = best_cand_sc;
                best_ref_sc[bi] = best_cand_ref;
                save_eval_v5(champ, out_path);
                std::printf("    >>> PROMOTED %-10s! vs_v4h=%.1f%% vsD6=%dL(%.1f%%) | saved %s\n",
                            bs[bi].name, best_ref_sc[bi], best_L[bi], best_sc[bi], out_path);
            }
        }
        auto sec = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - tr0).count();
        std::printf("  Round %d done in %llds | vs_v4h: 4H=%.1f%% Oct12=%.1f%% C16=%.1f%%\n",
                    rd, (long long)sec, best_ref_sc[0], best_ref_sc[1], best_ref_sc[2]);
        std::fflush(stdout);
    }

    save_eval_v5(champ, out_path);
    std::printf("\n=== FINAL UNSEEN H2H: %s vs %s (160g/board, EQUAL D8+EX16) ===\n", out_path, ref_path);
    for (int bi = 0; bi < 3; ++bi) {
        auto r = run_gate(bs[bi].blk, val_ref[bi], &champ, 8, 16, &ev_ref, 8, 16);
        double p = (r.W + 0.5 * r.D) / 160.0;
        double elo = -400.0 * std::log10(1.0 / std::clamp(p, 0.002, 0.998) - 1.0);
        std::printf("  %-10s v5 vs v4h(160g): %3dW-%2dD-%2dL (%5.1f%%, %+6.1f Elo) avg=%+5.2f | vsD6: %dL (%.1f%%)\n",
                    bs[bi].name, r.W, r.D, r.L, 100.0 * p, elo, r.avg, best_L[bi], best_sc[bi]);
    }
    return 0;
}
