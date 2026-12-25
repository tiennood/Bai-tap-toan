// Automated Principal-Line Book-Blunder Hunter & Exact Playoff Surgical Patcher
//
// Catches hidden interior opening-book mistakes (like Match #6 #05 b6 -> f3) BEFORE live matches:
//   Stage 1 (Hot-Node Profiler): 300 16-thread games from ply 0 against strong varied opponents;
//           ranks interior book nodes (ply 1..16) visited in lost/drawn/close games by impact.
//   Stage 2 (Deep Refutation Probe): evaluates ALL legal moves at Top-K hot nodes at `probe_d` (D14/D15)
//           using 1GB lock-free SharedTT; flags suspects where best_alt - book_sq >= +1.5 discs.
//   Stage 3 (Multi-Defense Exact Playoff): plays out both `book_sq` and top-2 `alt` candidates
//           against Black/White's TOP-3 strongest opponent replies to `Exact <= exact_at`!
//           Accepts a surgical patch ONLY if `alt` beats `book_sq` across real Exact playoffs (>= +3.0 avg & no catastrophic reply).
//   Stage 4 (Surgical Emit): merges ONLY verified patches (all 8 D4 symmetries) into `<out_book>`.
//
// Usage: book_blunder_hunter <blocked_hex> <eval_bin> <in_book> <out_book> <probe_d> <exact_at> <top_k>
#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr int NT = 16;

static inline int tsq(int sq, int s) {
    int r = sq >> 3, c = sq & 7;
    if (s & 1) c = 7 - c;
    if (s & 2) r = 7 - r;
    if (s & 4) std::swap(r, c);
    return (r << 3) | c;
}
static inline uint64_t tbb(uint64_t bb, int s) {
    uint64_t o = 0; while (bb) { int q = ctz64(bb); bb &= bb - 1; o |= 1ULL << tsq(q, s); } return o;
}

static uint64_t g_blk = 0;
static Topology g_topo;
static OpeningBook g_book;
static std::unique_ptr<SharedTT> g_tt;

struct CKey { uint64_t m, o; bool operator==(const CKey& x) const { return m == x.m && o == x.o; } };
struct CHash { size_t operator()(const CKey& k) const { return (size_t)hash_pos(k.m, k.o, false); } };

static void canon(uint64_t m, uint64_t o, uint64_t& cm, uint64_t& co) {
    cm = UINT64_MAX; co = UINT64_MAX;
    for (int s = 0; s < 8; ++s) {
        if (tbb(g_blk, s) != g_blk) continue;
        uint64_t tm = tbb(m, s), to = tbb(o, s);
        if (tm < cm || (tm == cm && to < co)) { cm = tm; co = to; }
    }
}

static float raw_to_disc(int32_t raw) {
    if (raw >= 40000) return (float)std::clamp(raw - 50000, 1, 64);
    if (raw <= -40000) return (float)std::clamp(raw + 50000, -64, -1);
    return std::clamp((float)raw / 14.0f, -60.0f, 60.0f);
}

// Fast PVS solver for self-play / exact playoff
static int solve_move(Worker& w, uint64_t me, uint64_t opp, int d_mid, int ex_at, float* out_sc = nullptr) {
    uint64_t lm = legal_moves_bb(me, opp, g_blk);
    if (!lm) return -1;
    if (popcnt64(lm) == 1) return ctz64(lm);
    int emp = 64 - popcnt64(me | opp | g_blk);
    std::vector<uint8_t> ml;
    for (uint64_t m = lm; m; m &= m - 1) ml.push_back(ctz64(m));
    w.aborted = false; w.clear_killers();
    w.deadline = Clock::now() + std::chrono::seconds(45);
    std::atomic<bool> ab{false};

    bool ex = (emp <= ex_at);
    int max_d = ex ? emp : std::min(d_mid, emp - 1);
    if (emp >= 13 && ml.size() > 1) {
        std::vector<std::pair<int32_t, uint8_t>> ord;
        for (uint8_t q : ml) {
            uint64_t fl = compute_flips_bb(me, opp, q);
            int32_t s = -w.negamax(opp ^ fl, me | (1ULL << q) | fl, 5, -INF, INF, false, g_topo, ab, false);
            ord.push_back({s, q});
        }
        std::sort(ord.begin(), ord.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < ord.size(); ++i) ml[i] = ord[i].second;
    }
    int32_t best = ex ? -65 : (-INF - 1);
    int bsq = ml[0];
    for (size_t i = 0; i < ml.size(); ++i) {
        uint8_t q = ml[i]; uint64_t fl = compute_flips_bb(me, opp, q);
        int32_t sc;
        if (i == 0 || best <= (ex ? -64 : -INF + 100)) {
            sc = -w.negamax(opp ^ fl, me | (1ULL << q) | fl, (int8_t)(max_d - 1), ex ? -64 : -INF, ex ? 64 : INF, ex, g_topo, ab, !ex);
        } else {
            int32_t pr = -w.negamax(opp ^ fl, me | (1ULL << q) | fl, (int8_t)(max_d - 1), -best - 1, -best, ex, g_topo, ab, !ex);
            if (pr > best) sc = -w.negamax(opp ^ fl, me | (1ULL << q) | fl, (int8_t)(max_d - 1), ex ? -64 : -INF, -best, ex, g_topo, ab, !ex);
            else sc = best - 1;
        }
        if (w.aborted) break;
        if (sc > best) { best = sc; bsq = q; }
    }
    if (out_sc) *out_sc = ex ? (float)best : raw_to_disc(best);
    return bsq;
}

// Play out a position (side to move = `me`) to exact endgame (`d_mid` + `ex_at`) and return final disc diff from `me`'s POV
static int playout_to_exact(Worker& w, uint64_t me, uint64_t opp, int d_mid, int ex_at) {
    bool is_me = true;
    for (int step = 0; step < 80; ++step) {
        uint64_t lm = legal_moves_bb(me, opp, g_blk);
        if (!lm) {
            if (!legal_moves_bb(opp, me, g_blk)) break;
            std::swap(me, opp); is_me = !is_me; continue;
        }
        int sq = solve_move(w, me, opp, d_mid, ex_at);
        if (sq < 0) sq = ctz64(lm);
        uint64_t fl = compute_flips_bb(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        me = nopp; opp = nme; is_me = !is_me;
    }
    int diff = popcnt64(me) - popcnt64(opp);
    return is_me ? diff : -diff;
}

// Multi-defense Exact Playoff: tests candidate move `sq` against Opponent's TOP-3 strongest D10 replies,
// playing each reply out at D11 + Exact <= exact_at! Returns (min_score, avg_score) from our POV.
static std::pair<float, float> multi_defense_playoff(uint64_t me, uint64_t opp, uint8_t sq, int exact_at) {
    uint64_t fl = compute_flips_bb(me, opp, sq);
    uint64_t nme = me | (1ULL << sq) | fl;
    uint64_t nopp = opp ^ fl;
    uint64_t olm = legal_moves_bb(nopp, nme, g_blk);
    if (!olm) {
        Worker w(g_tt.get());
        int sc = playout_to_exact(w, nme, nopp, 11, exact_at);
        return {(float)sc, (float)sc};
    }

    // Rank opponent replies at D9 to pick their TOP-3 strongest refutations!
    std::vector<uint8_t> oml;
    for (uint64_t m = olm; m; m &= m - 1) oml.push_back(ctz64(m));
    std::vector<std::pair<int32_t, uint8_t>> orank(oml.size());
    {
        std::atomic<size_t> nx{0};
        int nt = std::min<int>(NT, (int)oml.size());
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                Worker w(g_tt.get());
                w.deadline = Clock::now() + std::chrono::seconds(20);
                std::atomic<bool> ab{false};
                while (true) {
                    size_t i = nx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= oml.size()) break;
                    uint8_t osq = oml[i];
                    uint64_t ofl = compute_flips_bb(nopp, nme, osq);
                    int32_t s = -w.negamax(nme ^ ofl, nopp | (1ULL << osq) | ofl, 8, -INF, INF, false, g_topo, ab, false);
                    orank[i] = {s, osq};
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    std::sort(orank.begin(), orank.end(), [](auto& a, auto& b) { return a.first > b.first; });
    int k = std::min<int>(3, (int)orank.size());

    // Play out all TOP-3 opponent defenses in parallel to D11 + Exact <= exact_at!
    std::vector<int> scores(k, 0);
    std::vector<std::thread> pool;
    for (int i = 0; i < k; ++i) {
        pool.emplace_back([&, i]() {
            Worker w(g_tt.get());
            uint8_t osq = orank[i].second;
            uint64_t ofl = compute_flips_bb(nopp, nme, osq);
            uint64_t me2 = nme ^ ofl;
            uint64_t opp2 = nopp | (1ULL << osq) | ofl;
            scores[i] = playout_to_exact(w, me2, opp2, 11, exact_at);
        });
    }
    for (auto& th : pool) th.join();

    int mn = 999, sum = 0;
    for (int s : scores) { if (s < mn) mn = s; sum += s; }
    return {(float)mn, (float)sum / (float)k};
}

struct HotStat {
    uint64_t cm, co;
    int ply;
    int visits = 0;
    int bad_games = 0;
    double pain = 0.0;
};

struct BookEntry { uint64_t key; uint8_t move; int16_t score; };

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 8) {
        printf("usage: book_blunder_hunter <blocked_hex> <eval_bin> <in_book> <out_book> <probe_d> <exact_at> <top_k>\n");
        return 2;
    }
    g_blk = strtoull(argv[1], nullptr, 16);
    const char* eval_path = argv[2];
    const char* in_book = argv[3];
    const char* out_book = argv[4];
    int probe_d = atoi(argv[5]);
    int exact_at = atoi(argv[6]);
    int top_k = atoi(argv[7]);

    load_pattern_eval_file(eval_path);
    g_topo = Topology::build(g_blk);
    if (!g_book.load(in_book)) { printf("Cannot load %s\n", in_book); return 1; }
    g_tt = std::make_unique<SharedTT>(1ULL << 24); // 1 GB 4-way lock-free SharedTT (16.7M buckets x 64B)

    auto t0 = Clock::now();
    printf("\n================ BOOK-BLUNDER HUNTER mask=%016llx (%zu entries) ================\n",
           (unsigned long long)g_blk, g_book.keys.size());
    printf("Config: probe=D%d playoff_exact<=%d top_k=%d threads=%d\n", probe_d, exact_at, top_k, NT);

    // STAGE 1: Hot-Node Profiler (320 16-thread games from ply 0 against strong D8/EX18 opponent with varied openings!)
    const int N_GAMES = 320;
    std::mutex mtx;
    std::unordered_map<CKey, HotStat, CHash> hot_map;
    std::atomic<int> next_g{0};
    std::atomic<int> hero_w{0}, hero_d{0}, hero_l{0};

    {
        std::vector<std::thread> pool;
        for (int tid = 0; tid < NT; ++tid) {
            pool.emplace_back([&]() {
                Worker w(g_tt.get());
                std::unordered_map<CKey, HotStat, CHash> lmap;
                while (true) {
                    int gi = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (gi >= N_GAMES) break;
                    uint64_t rng = 0x20261223CAFE0001ULL ^ (uint64_t(gi) * 0x9E3779B97F4A7C15ULL);
                    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };

                    int hero_side = (gi & 1) ? WHITE : BLACK;
                    uint64_t b = (1ULL << 28) | (1ULL << 35), wh = (1ULL << 27) | (1ULL << 36);
                    int side = BLACK;
                    std::vector<std::tuple<uint64_t, uint64_t, int>> visited;

                    for (int ply = 0; ply < 80; ++ply) {
                        uint64_t me = (side == BLACK) ? b : wh, opp = (side == BLACK) ? wh : b;
                        uint64_t lm = legal_moves_bb(me, opp, g_blk);
                        if (!lm) { if (!legal_moves_bb(opp, me, g_blk)) break; side = -side; continue; }

                        int sq = -1;
                        if (side == hero_side) {
                            int32_t bs = 0;
                            uint8_t bq = g_book.probe(me, opp, g_blk, bs);
                            if (bq < 64 && ((lm >> bq) & 1)) {
                                sq = bq;
                                if (ply >= 1 && ply <= 16) {
                                    uint64_t cm, co; canon(me, opp, cm, co);
                                    visited.push_back({cm, co, ply});
                                }
                            } else {
                                sq = solve_move(w, me, opp, 8, 16);
                            }
                        } else {
                            // Opponent: strong D8/EX16 + 35% chance in ply 1..12 to pick top-2 rival line (probes book depth!)
                            if (ply >= 1 && ply <= 12 && (nxt() % 100 < 35)) {
                                std::vector<std::pair<int32_t, uint8_t>> opts;
                                std::atomic<bool> ab{false};
                                w.deadline = Clock::now() + std::chrono::seconds(10);
                                for (uint64_t m = lm; m; m &= m - 1) {
                                    uint8_t q = ctz64(m); uint64_t fl = compute_flips_bb(me, opp, q);
                                    int32_t s = -w.negamax(opp ^ fl, me | (1ULL << q) | fl, 5, -INF, INF, false, g_topo, ab, false);
                                    opts.push_back({s, q});
                                }
                                std::sort(opts.begin(), opts.end(), [](auto& x, auto& y) { return x.first > y.first; });
                                int take = std::min<int>(3, (int)opts.size());
                                sq = opts[nxt() % take].second;
                            } else {
                                // Also let opponent use the book 50% of the time (simulates strong book-vs-book master!)
                                int32_t bs = 0;
                                uint8_t bq = (gi % 2 == 0) ? g_book.probe(me, opp, g_blk, bs) : 255;
                                if (bq < 64 && ((lm >> bq) & 1)) sq = bq;
                                else sq = solve_move(w, me, opp, 8, 16);
                            }
                        }
                        if (sq < 0 || !((lm >> sq) & 1)) sq = ctz64(lm);
                        uint64_t fl = compute_flips_bb(me, opp, sq);
                        if (side == BLACK) { b |= (1ULL << sq) | fl; wh ^= fl; }
                        else { wh |= (1ULL << sq) | fl; b ^= fl; }
                        side = -side;
                    }
                    int diff_bw = popcnt64(b) - popcnt64(wh);
                    int hero_diff = (hero_side == BLACK) ? diff_bw : -diff_bw;
                    if (hero_diff > 0) ++hero_w; else if (hero_diff < 0) ++hero_l; else ++hero_d;

                    // Weight nodes heavily when hero lost, drew, or barely won (<= +4)
                    double weight = (hero_diff < 0) ? (10.0 + std::min(20.0, (double)-hero_diff))
                                  : (hero_diff == 0 ? 5.0 : (hero_diff <= 4 ? 2.0 : 0.25));
                    for (auto& [cm, co, ply] : visited) {
                        auto& st = lmap[{cm, co}];
                        st.cm = cm; st.co = co; st.ply = ply;
                        st.visits += 1;
                        if (hero_diff <= 0) st.bad_games += 1;
                        st.pain += weight;
                    }
                }
                std::lock_guard<std::mutex> lk(mtx);
                for (auto& kv : lmap) {
                    auto& dst = hot_map[kv.first];
                    dst.cm = kv.second.cm; dst.co = kv.second.co; dst.ply = kv.second.ply;
                    dst.visits += kv.second.visits;
                    dst.bad_games += kv.second.bad_games;
                    dst.pain += kv.second.pain;
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    std::vector<HotStat> hot;
    hot.reserve(hot_map.size());
    for (auto& kv : hot_map) {
        if (kv.second.ply >= 3 && kv.second.visits >= 2) hot.push_back(kv.second);
    }
    std::sort(hot.begin(), hot.end(), [](auto& a, auto& b) { return a.pain > b.pain; });
    int n_probe = std::min<int>(top_k, (int)hot.size());
    auto s1 = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    printf("[Stage 1] Profiled %d games (%dW %dD %dL) -> %zu hot interior nodes, probing top %d (%llds)\n",
           N_GAMES, hero_w.load(), hero_d.load(), hero_l.load(), hot.size(), n_probe, (long long)s1);

    // STAGE 2: Deep D14/D15 Refutation Probe on Top-K hot interior book nodes
    struct Suspect {
        HotStat hs;
        uint8_t book_sq;
        float book_d14;
        uint8_t alt1_sq;
        float alt1_d14;
        uint8_t alt2_sq;
        float alt2_d14;
    };
    std::vector<Suspect> suspects;
    auto t2 = Clock::now();

    for (int hi = 0; hi < n_probe; ++hi) {
        const auto& hs = hot[hi];
        int32_t old_sc = 0;
        uint8_t bq = g_book.probe(hs.cm, hs.co, g_blk, old_sc);
        if (bq >= 64) continue;
        uint64_t lm = legal_moves_bb(hs.cm, hs.co, g_blk);
        std::vector<uint8_t> ml;
        for (uint64_t m = lm; m; m &= m - 1) ml.push_back(ctz64(m));
        if (ml.size() < 2) continue;

        int emp = 64 - popcnt64(hs.cm | hs.co | g_blk);
        bool ex = (emp <= exact_at);
        int d = ex ? emp : std::min(probe_d, emp - 1);

        std::vector<std::pair<float, uint8_t>> evals(ml.size());
        std::atomic<size_t> nx{0};
        std::atomic<bool> ab{false};
        int nt = std::min<int>(NT, (int)ml.size());
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                Worker w(g_tt.get());
                w.deadline = Clock::now() + std::chrono::seconds(20);
                while (true) {
                    size_t i = nx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= ml.size()) break;
                    uint8_t q = ml[i]; uint64_t fl = compute_flips_bb(hs.cm, hs.co, q);
                    int32_t sc = -w.negamax(hs.co ^ fl, hs.cm | (1ULL << q) | fl, (int8_t)(d - 1),
                                            ex ? -64 : -INF, ex ? 64 : INF, ex, g_topo, ab, !ex);
                    float fsc = w.aborted ? -999.0f : (ex ? (float)sc : raw_to_disc(sc));
                    evals[i] = {fsc, q};
                }
            });
        }
        for (auto& th : pool) th.join();
        std::sort(evals.begin(), evals.end(), [](auto& a, auto& b) { return a.first > b.first; });

        float bq_sc = -999.0f;
        for (auto& e : evals) if (e.second == bq) bq_sc = e.first;
        if (bq_sc < -500.0f || evals[0].first < -500.0f) continue;

        if (evals[0].second != bq && (evals[0].first - bq_sc) >= 1.5f) {
            uint8_t a2 = 255; float a2s = -999.0f;
            for (auto& e : evals) {
                if (e.second != bq && e.second != evals[0].second) { a2 = e.second; a2s = e.first; break; }
            }
            suspects.push_back({hs, bq, bq_sc, evals[0].second, evals[0].first, a2, a2s});
            printf("  [Suspect #%2zu] ply=%2d emp=%2d visits=%3d bad=%2d | book=%s(%+.1f) vs alt=%s(%+.1f, %+.1f)\n",
                   suspects.size(), hs.ply, emp, hs.visits, hs.bad_games,
                   sq_to_coord(bq).c_str(), bq_sc,
                   sq_to_coord(evals[0].second).c_str(), evals[0].first, evals[0].first - bq_sc);
        }
    }
    auto s2 = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t2).count();
    printf("[Stage 2] Found %zu D%d refutation suspects in %llds\n", suspects.size(), probe_d, (long long)s2);

    // STAGE 3: Multi-Defense Exact Playoff Verification!
    std::unordered_map<uint64_t, BookEntry> merged;
    merged.reserve(g_book.keys.size());
    for (size_t i = 0; i < g_book.keys.size(); ++i) {
        merged[g_book.keys[i]] = {g_book.keys[i], g_book.moves[i], g_book.scores[i]};
    }

    int accepted = 0;
    auto t3 = Clock::now();
    for (size_t si = 0; si < suspects.size(); ++si) {
        const auto& sp = suspects[si];
        auto [old_min, old_avg] = multi_defense_playoff(sp.hs.cm, sp.hs.co, sp.book_sq, exact_at);
        auto [a1_min, a1_avg] = multi_defense_playoff(sp.hs.cm, sp.hs.co, sp.alt1_sq, exact_at);

        uint8_t best_sq = sp.alt1_sq;
        float best_min = a1_min, best_avg = a1_avg, best_d14 = sp.alt1_d14;
        if (sp.alt2_sq < 64 && (sp.alt1_d14 - sp.alt2_d14) <= 1.2f) {
            auto [a2_min, a2_avg] = multi_defense_playoff(sp.hs.cm, sp.hs.co, sp.alt2_sq, exact_at);
            if (a2_avg > best_avg + 1.0f && a2_min >= best_min - 2.0f) {
                best_sq = sp.alt2_sq; best_min = a2_min; best_avg = a2_avg; best_d14 = sp.alt2_d14;
            }
        }

        // Strict acceptance bar: beats old book move by >= +3.0 avg across top-3 opponent defenses AND worst-case >= old_min!
        bool pass = (best_avg >= old_avg + 3.0f) && (best_min >= old_min);
        printf("  [Playoff #%2zu] ply=%2d | OLD %s (min=%+5.1f avg=%+5.1f) vs NEW %s (min=%+5.1f avg=%+5.1f) -> %s\n",
               si + 1, sp.hs.ply,
               sq_to_coord(sp.book_sq).c_str(), old_min, old_avg,
               sq_to_coord(best_sq).c_str(), best_min, best_avg,
               pass ? "ACCEPT PATCH!" : "REJECT");

        if (pass) {
            ++accepted;
            int16_t sc = (int16_t)std::clamp(std::round(best_d14), -32767.0f, 32767.0f);
            for (int s = 0; s < 8; ++s) {
                if (tbb(g_blk, s) != g_blk) continue;
                uint64_t tm = tbb(sp.hs.cm, s), to = tbb(sp.hs.co, s);
                uint8_t tq = (uint8_t)tsq(best_sq, s);
                uint64_t k = hash_book(tm, to);
                merged[k] = {k, tq, sc};
            }
        }
    }
    auto s3 = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t3).count();

    std::vector<BookEntry> entries; entries.reserve(merged.size());
    for (auto& kv : merged) entries.push_back(kv.second);
    std::sort(entries.begin(), entries.end(), [](auto& a, auto& b) { return a.key < b.key; });
    FILE* f = fopen(out_book, "wb");
    const char magic[4] = {'O','T','H','B'}; uint8_t ver = 1; uint32_t cnt = (uint32_t)entries.size();
    fwrite(magic, 1, 4, f); fwrite(&ver, 1, 1, f); fwrite(&g_blk, 8, 1, f); fwrite(&cnt, 4, 1, f);
    for (auto& e : entries) { fwrite(&e.key, 8, 1, f); fwrite(&e.move, 1, 1, f); fwrite(&e.score, 2, 1, f); }
    fclose(f);

    auto tot = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    printf("[DONE] %s: accepted=%d/%zu surgical patches (playoff=%llds, total=%llds)\n",
           out_book, accepted, suspects.size(), (long long)s3, (long long)tot);
    return 0;
}

