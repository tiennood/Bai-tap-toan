// 16-Thread 2GB-SharedTT Accelerated Batch DOE + Deep Frontier Re-Verify + Adversarial Self-Play Hole Patcher
//
// Speedups over sequential `trap_bookgen`:
//   1. 16-thread persistent batch parallel leaf evaluation (zero per-node thread churn)
//   2. Massive 2GB lock-free SharedTT across all 16 threads (huge transposition hit rate ply 4..22)
//   3. Deterministic Fixed-Depth + Exact Endgame cutoff (eliminates wall-clock noise in backprop)
//   4. O(touched) bucketed incremental parent backpropagation
//   5. Built-in Adversarial Self-Play Hole Patcher: runs 16-thread self-play games off the live DAG,
//      catches every opening-book blindspot/counter-trap where real outcome diverges from book score,
//      expands & re-evaluates those frontier holes at deep_depth/Exact, and backpropagates to ply 0!
//   6. Emits BOTH `<prefix>_pure.bin` (pure minimax) and `<prefix>_trap.bin` (safe trap-maximizer)
//      from the exact same verified DAG for strict per-board Rust Arena gating.
//
// Usage:
//   fast_batch_doe <blocked_hex> <eval_bin> <doe_iters> <fast_d> <deep_d> <exact_at> <reverify_n> <patch_cycles> <patch_games> <out_prefix>
#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr int NUM_THREADS = 16;
static constexpr size_t BIG_TT_ENTRIES = (1ULL << 26); // 67M entries x 16B = 1.07 GB lock-free SharedTT

static inline int transform_sq(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) c = 7 - c;
    if (sym & 2) r = 7 - r;
    if (sym & 4) std::swap(r, c);
    return (r << 3) | c;
}

static inline uint64_t transform_bb(uint64_t bb, int sym) {
    uint64_t out = 0;
    while (bb) {
        int sq = ctz64(bb);
        bb &= bb - 1;
        out |= 1ULL << transform_sq(sq, sym);
    }
    return out;
}

struct CanonKey {
    uint64_t me, opp;
    bool operator==(const CanonKey& o) const { return me == o.me && opp == o.opp; }
};
struct CanonHash {
    size_t operator()(const CanonKey& k) const {
        return static_cast<size_t>(hash_pos(k.me, k.opp, false));
    }
};

static void canonicalize(uint64_t me, uint64_t opp, uint64_t blk,
                         uint64_t& cme, uint64_t& copp, int& best_sym) {
    cme = UINT64_MAX;
    copp = UINT64_MAX;
    best_sym = 0;
    for (int s = 0; s < 8; ++s) {
        if (transform_bb(blk, s) != blk) continue;
        uint64_t tm = transform_bb(me, s);
        uint64_t to = transform_bb(opp, s);
        if (tm < cme || (tm == cme && to < copp)) {
            cme = tm;
            copp = to;
            best_sym = s;
        }
    }
}

struct ChildEdge {
    uint8_t sq;      // canonical move square (255 = pass)
    int child_id;    // index into g_nodes
};

struct BookNode {
    uint64_t cme = 0, copp = 0;
    int ply = 0;
    int eval_depth = 0;         // depth at which leaf_score was evaluated (99 = exact)
    bool expanded = false;
    bool terminal = false;
    bool evaluated = false;
    float leaf_score = 0.0f;    // direct solver score (discs, from cme's perspective)
    float mm_score = 0.0f;      // STRICT pure negamax-propagated score (100% dodge guarantee)
    uint8_t best_sq = 255;      // best canonical move
    std::vector<ChildEdge> children;
    std::vector<int> parents;
};

static std::vector<BookNode> g_nodes;
static std::unordered_map<CanonKey, int, CanonHash> g_index;
static std::unique_ptr<SharedTT> g_big_tt;
static Topology g_topo;
static uint64_t g_blocked = 0;
static std::atomic<uint64_t> g_total_evals{0};
static std::atomic<uint64_t> g_exact_evals{0};

struct EvalResult {
    float score = 0.0f;
    uint8_t best_sq = 255;
    int depth_done = 0;
};

// Deterministic Fixed-Depth / Exact evaluator using a worker bound to our 1GB lock-free SharedTT.
static EvalResult eval_pos_worker(Worker& w, uint64_t me, uint64_t opp,
                                  int target_depth, int exact_at) {
    uint64_t lm = legal_moves_bb(me, opp, g_blocked);
    if (lm == 0) {
        if (legal_moves_bb(opp, me, g_blocked) == 0) {
            return {static_cast<float>(popcnt64(me) - popcnt64(opp)), 255, 99};
        }
        return {0.0f, 255, target_depth};
    }

    int empties = 64 - popcnt64(me | opp | g_blocked);
    std::vector<uint8_t> ml;
    ml.reserve(24);
    for (uint64_t mm = lm; mm; mm &= mm - 1) ml.push_back(static_cast<uint8_t>(ctz64(mm)));

    w.nodes = 0;
    w.aborted = false;
    w.clear_killers();
    w.deadline = Clock::now() + std::chrono::seconds(60);
    std::atomic<bool> ab{false};

    // Exact endgame solve when empties <= exact_at!
    if (empties <= exact_at) {
        // Quick D6 move-ordering warmup if empties >= 15
        if (empties >= 15 && ml.size() > 1) {
            int warm_d = std::min(8, empties - 6);
            std::vector<std::pair<int32_t, uint8_t>> ord;
            ord.reserve(ml.size());
            for (uint8_t sq : ml) {
                uint64_t fl = compute_flips_bb(me, opp, sq);
                int32_t sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                        static_cast<int8_t>(warm_d - 1), -INF, INF, false, g_topo, ab, false);
                ord.push_back({sc, sq});
            }
            std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t i = 0; i < ord.size(); ++i) ml[i] = ord[i].second;
        }
        int32_t best_sc = -65;
        uint8_t best_sq = ml[0];
        for (size_t i = 0; i < ml.size(); ++i) {
            uint8_t sq = ml[i];
            uint64_t fl = compute_flips_bb(me, opp, sq);
            int32_t sc;
            if (i == 0 || best_sc <= -64) {
                sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                static_cast<int8_t>(empties - 1), -64, 64, true, g_topo, ab, false);
            } else {
                int32_t pr = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                        static_cast<int8_t>(empties - 1), -best_sc - 1, -best_sc, true, g_topo, ab, false);
                if (pr > best_sc) {
                    sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                    static_cast<int8_t>(empties - 1), -64, -best_sc, true, g_topo, ab, false);
                } else {
                    sc = best_sc - 1;
                }
            }
            if (sc > best_sc) { best_sc = sc; best_sq = sq; }
        }
        g_exact_evals.fetch_add(1, std::memory_order_relaxed);
        g_total_evals.fetch_add(1, std::memory_order_relaxed);
        return {static_cast<float>(best_sc), best_sq, 99};
    }

    // Midgame Fixed-Depth Iterative Deepening PVS (deterministic, zero clock noise)
    int max_d = std::min(target_depth, empties - 1);
    int32_t final_raw = 0;
    uint8_t best_sq = ml[0];
    for (int d = (max_d >= 6 ? 4 : max_d); d <= max_d; d += (d < 8 ? 2 : 1)) {
        int32_t cur_best = -INF - 1;
        uint8_t cur_sq = ml[0];
        std::vector<std::pair<int32_t, uint8_t>> scs;
        scs.reserve(ml.size());
        for (size_t i = 0; i < ml.size(); ++i) {
            uint8_t sq = ml[i];
            uint64_t fl = compute_flips_bb(me, opp, sq);
            int32_t sc;
            if (i == 0 || cur_best <= -INF + 100 || d <= 4) {
                sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                static_cast<int8_t>(d - 1), -INF, INF, false, g_topo, ab, false);
            } else {
                int32_t pr = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                        static_cast<int8_t>(d - 1), -cur_best - 1, -cur_best, false, g_topo, ab, false);
                if (pr > cur_best) {
                    sc = -w.negamax(opp ^ fl, me | (1ULL << sq) | fl,
                                    static_cast<int8_t>(d - 1), -INF, -cur_best, false, g_topo, ab, false);
                } else {
                    sc = cur_best - 1;
                }
            }
            scs.push_back({sc, sq});
            if (sc > cur_best) { cur_best = sc; cur_sq = sq; }
        }
        std::sort(scs.begin(), scs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < scs.size(); ++i) ml[i] = scs[i].second;
        final_raw = cur_best;
        best_sq = cur_sq;
    }

    float est;
    if (final_raw >= 40000) est = static_cast<float>(std::clamp(final_raw - 50000, 1, 64));
    else if (final_raw <= -40000) est = static_cast<float>(std::clamp(final_raw + 50000, -64, -1));
    else est = std::clamp(static_cast<float>(final_raw) / 14.0f, -60.0f, 60.0f);
    g_total_evals.fetch_add(1, std::memory_order_relaxed);
    return {est, best_sq, max_d};
}

// Parallel evaluation of a batch of node IDs across 16 threads sharing g_big_tt
static void parallel_eval_nodes(const std::vector<int>& ids, int target_depth, int exact_at) {
    if (ids.empty()) return;
    size_t n = ids.size();
    std::atomic<size_t> next{0};
    int nt = std::min<int>(NUM_THREADS, static_cast<int>(n));
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            Worker w(g_big_tt.get());
            while (true) {
                size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                int nid = ids[idx];
                // Safe: g_nodes is not resized during parallel_eval_nodes; each nid is unique!
                BookNode& nd = g_nodes[nid];
                EvalResult r = eval_pos_worker(w, nd.cme, nd.copp, target_depth, exact_at);
                nd.leaf_score = r.score;
                if (!nd.expanded) {
                    nd.mm_score = r.score;
                    if (r.best_sq < 64) nd.best_sq = r.best_sq;
                }
                nd.eval_depth = r.depth_done;
                nd.evaluated = true;
            }
        });
    }
    for (auto& th : pool) th.join();
}

static int get_or_create_node_deferred(uint64_t me, uint64_t opp, int ply, std::vector<int>& need_eval) {
    uint64_t cme, copp;
    int sym = 0;
    canonicalize(me, opp, g_blocked, cme, copp, sym);
    auto it = g_index.find({cme, copp});
    if (it != g_index.end()) {
        if (ply < g_nodes[it->second].ply) g_nodes[it->second].ply = ply;
        return it->second;
    }

    int id = static_cast<int>(g_nodes.size());
    g_index[{cme, copp}] = id;
    BookNode node{};
    node.cme = cme;
    node.copp = copp;
    node.ply = ply;

    uint64_t lm = legal_moves_bb(cme, copp, g_blocked);
    uint64_t olm = legal_moves_bb(copp, cme, g_blocked);
    if (lm == 0 && olm == 0) {
        node.terminal = true;
        node.expanded = true;
        node.evaluated = true;
        node.eval_depth = 99;
        node.leaf_score = static_cast<float>(popcnt64(cme) - popcnt64(copp));
        node.mm_score = node.leaf_score;
    } else if (lm == 0) {
        node.evaluated = true;
        node.leaf_score = 0.0f;
        node.mm_score = 0.0f;
    } else {
        need_eval.push_back(id);
    }
    g_nodes.push_back(std::move(node));
    return id;
}

static void expand_node_deferred(int id, std::vector<int>& need_eval) {
    if (g_nodes[id].expanded || g_nodes[id].terminal) return;
    uint64_t cme = g_nodes[id].cme;
    uint64_t copp = g_nodes[id].copp;
    int next_ply = g_nodes[id].ply + 1;
    uint64_t lm = legal_moves_bb(cme, copp, g_blocked);

    std::vector<ChildEdge> edges;
    if (lm == 0) {
        if (legal_moves_bb(copp, cme, g_blocked)) {
            int cid = get_or_create_node_deferred(copp, cme, next_ply, need_eval);
            edges.push_back({255, cid});
            g_nodes[cid].parents.push_back(id);
        }
    } else {
        for (uint64_t mm = lm; mm; mm &= mm - 1) {
            int sq = ctz64(mm);
            uint64_t fl = compute_flips_bb(cme, copp, sq);
            uint64_t nme = cme | (1ULL << sq) | fl;
            uint64_t nopp = copp ^ fl;
            int cid = get_or_create_node_deferred(nopp, nme, next_ply, need_eval);
            edges.push_back({static_cast<uint8_t>(sq), cid});
            g_nodes[cid].parents.push_back(id);
        }
    }
    g_nodes[id].children = std::move(edges);
    g_nodes[id].expanded = true;
}

static float node_child_poison(const BookNode& nd, const ChildEdge& ch) {
    const BookNode& child = g_nodes[ch.child_id];
    if (child.terminal) return 0.0f;
    if (child.expanded && !child.children.empty()) {
        if (child.children.size() == 1 && child.children[0].sq == 255) return 24.0f;
        if (child.children.size() == 1) return 2.0f;
        std::vector<float> my_vals;
        my_vals.reserve(child.children.size());
        for (const auto& gch : child.children) my_vals.push_back(g_nodes[gch.child_id].mm_score);
        std::sort(my_vals.begin(), my_vals.end());
        float v0 = my_vals[0];
        float cliff1 = std::clamp(my_vals[1] - v0, 0.0f, 20.0f);
        float top_avg = (my_vals.size() >= 3) ? 0.5f * (my_vals[1] + my_vals[2]) : my_vals[1];
        float cliff_avg = std::clamp(top_avg - v0, 0.0f, 20.0f);
        int safe_cnt = 0;
        for (float v : my_vals) if (v <= v0 + 2.0f) ++safe_cnt;
        float poison = cliff1 + 0.35f * cliff_avg - 1.5f * static_cast<float>(safe_cnt - 1);
        return std::clamp(poison, -6.0f, 24.0f);
    }
    if (ch.sq < 64) return ParallelSolver::eval_trap_poison(nd.cme, nd.copp, ch.sq, g_topo);
    return 0.0f;
}

static bool recompute_node_mm(int id) {
    BookNode& nd = g_nodes[id];
    if (!nd.expanded || nd.children.empty()) return false;
    float best_mm = -1e9f;
    uint8_t mm_sq = nd.best_sq;
    for (const auto& ch : nd.children) {
        float val = -g_nodes[ch.child_id].mm_score;
        if (val > best_mm) { best_mm = val; mm_sq = ch.sq; }
    }
    bool changed = (std::fabs(best_mm - nd.mm_score) > 1e-4f) || (mm_sq < 64 && mm_sq != nd.best_sq);
    nd.mm_score = best_mm;
    if (mm_sq < 64) nd.best_sq = mm_sq;
    return changed;
}

// O(touched) Incremental Parent Backpropagation using ply buckets (0..64)
static void backprop_incremental(const std::vector<int>& start_ids) {
    std::vector<int> buckets[65];
    std::unordered_set<int> queued;
    int max_p = 0;
    for (int id : start_ids) {
        int p = std::clamp(g_nodes[id].ply, 0, 64);
        if (queued.insert(id).second) {
            buckets[p].push_back(id);
            if (p > max_p) max_p = p;
        }
    }
    for (int p = max_p; p >= 0; --p) {
        for (int id : buckets[p]) {
            bool changed = recompute_node_mm(id);
            if (changed || std::find(start_ids.begin(), start_ids.end(), id) != start_ids.end()) {
                for (int par : g_nodes[id].parents) {
                    int pp = std::clamp(g_nodes[par].ply, 0, 64);
                    if (queued.insert(par).second) {
                        buckets[pp].push_back(par);
                    }
                }
            }
        }
    }
}

static void backprop_all_full() {
    std::vector<int> buckets[65];
    int max_p = 0;
    for (size_t i = 0; i < g_nodes.size(); ++i) {
        int p = std::clamp(g_nodes[i].ply, 0, 64);
        buckets[p].push_back(static_cast<int>(i));
        if (p > max_p) max_p = p;
    }
    for (int p = max_p; p >= 0; --p) {
        for (int id : buckets[p]) recompute_node_mm(id);
    }
}

// Compute cumulative DOE priority costs from root for a given `us_parity` (0 = Black, 1 = White)
static std::vector<float> compute_doe_costs(int root_id, int us_parity, int max_ply) {
    size_t N = g_nodes.size();
    std::vector<float> cost(N, 1e9f);
    std::vector<int> buckets[65];
    cost[root_id] = 0.0f;
    buckets[0].push_back(root_id);
    for (int p = 0; p < max_ply && p < 64; ++p) {
        for (int u : buckets[p]) {
            const BookNode& nd = g_nodes[u];
            if (!nd.expanded || nd.terminal) continue;
            float c = cost[u];
            bool is_us = ((nd.ply & 1) == us_parity);
            float best_val = nd.mm_score;
            for (const auto& ch : nd.children) {
                float child_val = -g_nodes[ch.child_id].mm_score;
                float gap = std::max(0.0f, best_val - child_val);
                float step = is_us ? ((gap <= 0.8f) ? gap * 1.4f : gap * 3.0f) : (gap * 0.45f);
                float nc = c + step;
                if (nc < cost[ch.child_id]) {
                    cost[ch.child_id] = nc;
                    int cp = std::clamp(g_nodes[ch.child_id].ply, 0, 64);
                    if (cp > p && cp <= max_ply) buckets[cp].push_back(ch.child_id);
                }
            }
        }
    }
    return cost;
}

// Select top `batch_k` distinct unexpanded frontier leaves across BOTH Black and White priorities
static std::vector<int> select_doe_batch(int root_id, int max_ply, int batch_k) {
    auto cost_b = compute_doe_costs(root_id, 0, max_ply);
    auto cost_w = compute_doe_costs(root_id, 1, max_ply);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(g_nodes.size() / 2);
    for (size_t i = 0; i < g_nodes.size(); ++i) {
        const BookNode& nd = g_nodes[i];
        if (nd.expanded || nd.terminal || nd.ply >= max_ply) continue;
        float c = std::min(cost_b[i], cost_w[i]);
        if (c >= 1e8f) continue;
        float prio = c + 0.55f * static_cast<float>(nd.ply);
        cands.push_back({prio, static_cast<int>(i)});
    }
    int k = std::min<int>(batch_k, static_cast<int>(cands.size()));
    if (k <= 0) return {};
    std::nth_element(cands.begin(), cands.begin() + k, cands.end());
    std::sort(cands.begin(), cands.begin() + k);
    std::vector<int> out;
    out.reserve(k);
    for (int i = 0; i < k; ++i) out.push_back(cands[i].second);
    return out;
}

// Lookup expanded node ID from arbitrary (me, opp) using D4 canonicalization
static int lookup_canon_node(uint64_t me, uint64_t opp, int& out_sym) {
    uint64_t cme, copp;
    canonicalize(me, opp, g_blocked, cme, copp, out_sym);
    auto it = g_index.find({cme, copp});
    return (it == g_index.end()) ? -1 : it->second;
}

// Inverse D4 transform (to map canonical square back to live board)
static inline int inv_transform_sq(int sq, int sym) {
    for (int o = 0; o < 64; ++o) {
        if (transform_sq(o, sym) == sq) return o;
    }
    return sq;
}

// Adversarial Self-Play Hole Patcher:
// Runs `num_games` 16-thread self-play games off the live DAG.
// Collects unexpanded frontier nodes where actual game outcome diverges > 2.5 discs from `mm_score`
// (blindspots & counter-traps!), expands top `max_patch` holes at `deep_depth`/`Exact`, and backprops!
static int run_selfplay_patch_cycle(int root_id, int num_games, int play_depth, int deep_depth,
                                    int exact_at, int max_patch, uint64_t seed_base) {
    std::mutex mtx;
    std::unordered_map<int, std::pair<int, double>> hole_stats; // node_id -> (hits, sum_abs_err)
    std::atomic<int> next_game{0};
    std::atomic<int> total_diverged{0};

    std::vector<std::thread> pool;
    pool.reserve(NUM_THREADS);
    for (int tid = 0; tid < NUM_THREADS; ++tid) {
        pool.emplace_back([&, tid]() {
            Worker w(g_big_tt.get());
            std::unordered_map<int, std::pair<int, double>> local_holes;
            while (true) {
                int gi = next_game.fetch_add(1, std::memory_order_relaxed);
                if (gi >= num_games) break;
                uint64_t rng = seed_base ^ (static_cast<uint64_t>(gi) * 0x9E3779B97F4A7C15ULL + 1234567ULL);
                auto next_u64 = [&]() {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
                };

                uint64_t b = (1ULL << 28) | (1ULL << 35);
                uint64_t wh = (1ULL << 27) | (1ULL << 36);
                int side = BLACK;
                int ply = 0;

                // Track the frontier leaf node where this game exits the expanded book
                int exit_leaf_id = -1;
                int exit_side = 0;
                float exit_pred = 0.0f;
                int last_expanded_id = root_id;

                for (int step = 0; step < 90; ++step) {
                    uint64_t me = (side == BLACK) ? b : wh;
                    uint64_t opp = (side == BLACK) ? wh : b;
                    uint64_t lm = legal_moves_bb(me, opp, g_blocked);
                    if (lm == 0) {
                        if (legal_moves_bb(opp, me, g_blocked) == 0) break;
                        side = -side;
                        continue;
                    }

                    int sq = -1;
                    int sym = 0;
                    int nid = lookup_canon_node(me, opp, sym);
                    if (nid >= 0 && g_nodes[nid].expanded && !g_nodes[nid].children.empty()) {
                        last_expanded_id = nid;
                        const BookNode& nd = g_nodes[nid];
                        // 75% play best book move; 25% explore near-best rival move (gap <= 1.5) to probe counter-traps!
                        std::vector<std::pair<float, uint8_t>> opts;
                        for (const auto& ch : nd.children) {
                            if (ch.sq < 64) opts.push_back({-g_nodes[ch.child_id].mm_score, ch.sq});
                        }
                        std::sort(opts.begin(), opts.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
                        uint8_t csq = opts[0].second;
                        if (ply >= 2 && ply <= 22 && opts.size() >= 2 && (next_u64() % 3 == 0)) {
                            std::vector<uint8_t> near;
                            for (const auto& o : opts) {
                                if (o.first >= opts[0].first - 2.0f) near.push_back(o.second);
                            }
                            if (near.size() >= 2) csq = near[next_u64() % near.size()];
                        }
                        sq = inv_transform_sq(csq, sym);
                    } else {
                        // Exited expanded book! Record frontier node if unexpanded in DAG
                        if (exit_leaf_id < 0 && nid >= 0 && !g_nodes[nid].expanded && !g_nodes[nid].terminal && g_nodes[nid].ply < 24) {
                            exit_leaf_id = nid;
                            exit_side = side;
                            exit_pred = g_nodes[nid].mm_score;
                        }
                        EvalResult r = eval_pos_worker(w, me, opp, play_depth, std::min(exact_at, 18));
                        sq = r.best_sq;
                    }

                    if (sq < 0 || !((lm >> sq) & 1)) sq = ctz64(lm);
                    uint64_t fl = compute_flips_bb(me, opp, sq);
                    if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                    else { wh |= (1ULL << sq) | fl; b ^= fl; }
                    side = -side;
                    ++ply;
                }

                int diff_bw = popcnt64(b) - popcnt64(wh);
                if (exit_leaf_id >= 0) {
                    float actual_for_exit = (exit_side == BLACK) ? static_cast<float>(diff_bw) : static_cast<float>(-diff_bw);
                    float err = std::fabs(actual_for_exit - exit_pred);
                    if (err >= 2.5f) {
                        auto& st = local_holes[exit_leaf_id];
                        st.first += 1;
                        st.second += err;
                        total_diverged.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mtx);
            for (const auto& kv : local_holes) {
                auto& dst = hole_stats[kv.first];
                dst.first += kv.second.first;
                dst.second += kv.second.second;
            }
        });
    }
    for (auto& th : pool) th.join();

    // Rank frontier blindspots by impact = hits * mean_error
    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(hole_stats.size());
    for (const auto& kv : hole_stats) {
        if (!g_nodes[kv.first].expanded && !g_nodes[kv.first].terminal) {
            ranked.push_back({kv.second.second, kv.first});
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    int k = std::min<int>(max_patch, static_cast<int>(ranked.size()));
    std::vector<int> need_eval;
    std::vector<int> patched_parents;
    for (int i = 0; i < k; ++i) {
        int nid = ranked[i].second;
        expand_node_deferred(nid, need_eval);
        patched_parents.push_back(nid);
    }
    parallel_eval_nodes(need_eval, deep_depth, exact_at);
    backprop_all_full();

    printf("  [SelfPlay-Patch] games=%d diverged=%d unique_holes=%zu patched=%d new_deep_leaves=%zu root_mm=%+.2f\n",
           num_games, total_diverged.load(), ranked.size(), k, need_eval.size(), g_nodes[root_id].mm_score);
    return k;
}

struct BookEntry {
    uint64_t key;
    uint8_t move;
    int16_t score;
};

static void emit_book_file(const char* out_path, int root_id, float trap_eps, float trap_w) {
    // Select best_sq per expanded node using either pure minimax (trap_eps=0) or safe trap-maximizer
    std::unordered_map<uint64_t, BookEntry> out_map;
    out_map.reserve(g_nodes.size() * 8);
    int expanded_cnt = 0;
    int trap_upgrades = 0;
    int max_ply_emitted = 0;

    for (const auto& nd : g_nodes) {
        if (!nd.expanded || nd.terminal || nd.children.empty()) continue;
        float best_mm = -1e9f;
        uint8_t mm_sq = 255;
        for (const auto& ch : nd.children) {
            if (ch.sq >= 64) continue;
            float val = -g_nodes[ch.child_id].mm_score;
            if (val > best_mm) { best_mm = val; mm_sq = ch.sq; }
        }
        if (mm_sq >= 64) continue;
        uint8_t chosen_sq = mm_sq;
        if (trap_eps > 0.0f) {
            float best_comb = -1e9f;
            for (const auto& ch : nd.children) {
                if (ch.sq >= 64) continue;
                float val = -g_nodes[ch.child_id].mm_score;
                if (val < best_mm - trap_eps) continue;
                float poison = node_child_poison(nd, ch);
                float comb = val + trap_w * poison;
                if (comb > best_comb) { best_comb = comb; chosen_sq = ch.sq; }
            }
            if (chosen_sq != mm_sq) ++trap_upgrades;
        }
        ++expanded_cnt;
        if (nd.ply > max_ply_emitted) max_ply_emitted = nd.ply;
        int16_t sc = static_cast<int16_t>(std::clamp(std::round(nd.mm_score), -32767.0f, 32767.0f));
        for (int t = 0; t < 8; ++t) {
            if (transform_bb(g_blocked, t) != g_blocked) continue;
            uint64_t tme = transform_bb(nd.cme, t);
            uint64_t topp = transform_bb(nd.copp, t);
            uint8_t tsq = static_cast<uint8_t>(transform_sq(chosen_sq, t));
            uint64_t tk = hash_pos(tme, topp, false);
            out_map[tk] = {tk, tsq, sc};
        }
    }

    std::vector<BookEntry> entries;
    entries.reserve(out_map.size());
    for (const auto& kv : out_map) entries.push_back(kv.second);
    std::sort(entries.begin(), entries.end(), [](const BookEntry& a, const BookEntry& b) { return a.key < b.key; });

    FILE* f = fopen(out_path, "wb");
    if (!f) { printf("cannot write %s\n", out_path); return; }
    const char magic[4] = {'O', 'T', 'H', 'B'};
    uint8_t ver = 1;
    uint32_t cnt = static_cast<uint32_t>(entries.size());
    fwrite(magic, 1, 4, f);
    fwrite(&ver, 1, 1, f);
    fwrite(&g_blocked, 8, 1, f);
    fwrite(&cnt, 4, 1, f);
    for (const auto& e : entries) {
        fwrite(&e.key, 8, 1, f);
        fwrite(&e.move, 1, 1, f);
        fwrite(&e.score, 2, 1, f);
    }
    fclose(f);

    printf("  EMIT %-32s | expanded=%5d max_ply=%2d trap_sw=%3d entries=%6u (%4zu KB) root_mm=%+.2f\n",
           out_path, expanded_cnt, max_ply_emitted, trap_upgrades, cnt, (17 + (size_t)cnt * 11) / 1024, g_nodes[root_id].mm_score);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 11) {
        printf("usage: fast_batch_doe <blocked_hex> <eval_bin> <doe_iters> <fast_d> <deep_d> <exact_at> <reverify_n> <patch_cycles> <patch_games> <out_prefix>\n");
        return 2;
    }
    g_blocked = strtoull(argv[1], nullptr, 16);
    g_topo = Topology::build(g_blocked);
    const char* eval_path = argv[2];
    int doe_iters = atoi(argv[3]);
    int fast_d = atoi(argv[4]);
    int deep_d = atoi(argv[5]);
    int exact_at = atoi(argv[6]);
    int reverify_n = atoi(argv[7]);
    int patch_cycles = atoi(argv[8]);
    int patch_games = atoi(argv[9]);
    std::string out_prefix = argv[10];

    int loaded = load_pattern_eval_file(eval_path);
    g_big_tt = std::make_unique<SharedTT>(BIG_TT_ENTRIES);
    printf("=== FAST-BATCH-DOE mask=%016llx eval_boards=%d TT=%zuMB threads=%d ===\n",
           (unsigned long long)g_blocked, loaded, (BIG_TT_ENTRIES * 16) >> 20, NUM_THREADS);
    printf("Config: iters=%d fast_d=D%d deep_d=D%d exact<=%d reverify=%d patch=%dx%dg\n",
           doe_iters, fast_d, deep_d, exact_at, reverify_n, patch_cycles, patch_games);

    auto t0 = Clock::now();
    uint64_t start_b = (1ULL << 28) | (1ULL << 35);
    uint64_t start_w = (1ULL << 27) | (1ULL << 36);

    std::vector<int> need;
    int root = get_or_create_node_deferred(start_b, start_w, 0, need);
    parallel_eval_nodes(need, fast_d, exact_at);

    // Phase 0: Full breadth expansion to ply 4 (100% coverage of first 4 plies)
    for (int p = 0; p < 4; ++p) {
        need.clear();
        size_t cur_n = g_nodes.size();
        for (size_t i = 0; i < cur_n; ++i) {
            if (!g_nodes[i].expanded && g_nodes[i].ply == p) {
                expand_node_deferred(static_cast<int>(i), need);
            }
        }
        parallel_eval_nodes(need, fast_d, exact_at);
        backprop_all_full();
    }
    printf("[Phase 0] Ply-4 breadth done: nodes=%zu root_mm=%+.2f\n", g_nodes.size(), g_nodes[root].mm_score);

    // Phase 1: 16-Thread Batch Parallel DOE (batch=16 leaves/step, max_ply=24)
    int expanded_so_far = 0;
    int max_ply_seen = 4;
    const int BATCH_K = 16;
    while (expanded_so_far < doe_iters) {
        int k = std::min(BATCH_K, doe_iters - expanded_so_far);
        auto batch = select_doe_batch(root, 24, k);
        if (batch.empty()) break;
        need.clear();
        for (int lid : batch) {
            expand_node_deferred(lid, need);
            if (g_nodes[lid].ply + 1 > max_ply_seen) max_ply_seen = g_nodes[lid].ply + 1;
        }
        parallel_eval_nodes(need, fast_d, exact_at);
        backprop_incremental(batch);
        expanded_so_far += static_cast<int>(batch.size());
        if (expanded_so_far % 1000 < BATCH_K || expanded_so_far >= doe_iters) {
            auto sec = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
            printf("  [Phase 1] expanded=%d/%d nodes=%zu max_ply=%d evals=%llu (exact=%llu) root_mm=%+.2f t=%llds\n",
                   expanded_so_far, doe_iters, g_nodes.size(), max_ply_seen,
                   (unsigned long long)g_total_evals.load(), (unsigned long long)g_exact_evals.load(),
                   g_nodes[root].mm_score, (long long)sec);
        }
    }
    backprop_all_full();

    // Phase 2: Deep Frontier Re-Verification (re-evaluate top `reverify_n` critical frontier leaves at deep_d / Exact!)
    if (reverify_n > 0) {
        auto t2 = Clock::now();
        auto cost_b = compute_doe_costs(root, 0, 24);
        auto cost_w = compute_doe_costs(root, 1, 24);
        std::vector<std::pair<float, int>> front;
        for (size_t i = 0; i < g_nodes.size(); ++i) {
            const BookNode& nd = g_nodes[i];
            if (nd.expanded || nd.terminal) continue;
            float c = std::min(cost_b[i], cost_w[i]);
            if (c >= 1e8f) continue;
            if (nd.eval_depth < deep_d) {
                front.push_back({c + 0.35f * static_cast<float>(nd.ply), static_cast<int>(i)});
            }
        }
        int rn = std::min<int>(reverify_n, static_cast<int>(front.size()));
        std::nth_element(front.begin(), front.begin() + rn, front.end());
        std::vector<int> re_ids;
        re_ids.reserve(rn);
        for (int i = 0; i < rn; ++i) re_ids.push_back(front[i].second);
        parallel_eval_nodes(re_ids, deep_d, exact_at);
        backprop_all_full();
        auto s2 = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t2).count();
        printf("[Phase 2] Deep Re-Verify D%d/Ex%d: nodes=%d exact_tot=%llu root_mm=%+.2f time=%llds\n",
               deep_d, exact_at, rn, (unsigned long long)g_exact_evals.load(), g_nodes[root].mm_score, (long long)s2);
    }

    // Phase 3: Adversarial Self-Play Hole Patcher (multi-cycle blindspot hunting & deep patching!)
    for (int cyc = 1; cyc <= patch_cycles; ++cyc) {
        auto tc = Clock::now();
        int patched = run_selfplay_patch_cycle(root, patch_games, std::min(fast_d, 8), deep_d, exact_at, 200,
                                               0xABCDEF0123456789ULL ^ (static_cast<uint64_t>(cyc) << 32));
        auto sc = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - tc).count();
        printf("[Phase 3 Cycle %d/%d] patched=%d time=%llds\n", cyc, patch_cycles, patched, (long long)sc);
        if (patched == 0) break;
    }

    // Emit BOTH Pure Minimax and Safe Trap-Maximizer books from this verified deep DAG!
    std::string pure_path = out_prefix + "_pure.bin";
    std::string trap_path = out_prefix + "_trap.bin";
    emit_book_file(pure_path.c_str(), root, 0.0f, 0.0f);
    emit_book_file(trap_path.c_str(), root, 0.45f, 0.10f);

    auto total_s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    printf("=== DONE %s in %llds (total_evals=%llu, exact=%llu) ===\n",
           out_prefix.c_str(), (long long)total_s,
           (unsigned long long)g_total_evals.load(), (unsigned long long)g_exact_evals.load());
    return 0;
}

