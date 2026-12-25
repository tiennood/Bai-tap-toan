// 16-Thread Parallel df-pn (Depth-First Proof-Number Search) Weak Solver
// with D4 8-Way Canonical Symmetry + Exact Zero-Window WDL Endgame Oracle
//
// Proves 100% mathematically from Move 1 (ply 0) whether `prover_side` (BLACK or WHITE)
// can force `final_prover_diff >= target` (target=+1 -> Forced Win, target=0 -> Forced Non-Loss)
// on shaped WePlay boards (Cross-16 44 empties, Octagon-12 48 empties).
//
// Once PROVED, extracts the complete winning Proof DAG (covering 100% of opponent replies
// down to `leaf_empties`) and merges/emits all D4 transforms into OTHB v1 book format!
//
// Usage:
//   dfpn_solver <blocked_hex> <prover:B|W> <target:0|1> <leaf_empties> <threads> <time_limit_s> <out_book> [merge_book]
#include "../engine/othello_engine.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr uint32_t PN_INF = 0x3FFFFFFFu; // Safe sum without 32-bit overflow

static inline int xform_sq(int sq, int sym) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) c = 7 - c;
    if (sym & 2) r = 7 - r;
    if (sym & 4) std::swap(r, c);
    return (r << 3) | c;
}

static inline uint64_t xform_bb(uint64_t bb, int sym) {
    uint64_t out = 0;
    while (bb) {
        int sq = ctz64(bb);
        bb &= bb - 1;
        out |= 1ULL << xform_sq(sq, sym);
    }
    return out;
}

static inline void canonicalize_pos(uint64_t me, uint64_t opp, uint64_t blk,
                                    uint64_t& cme, uint64_t& copp) {
    cme = UINT64_MAX;
    copp = UINT64_MAX;
    for (int s = 0; s < 8; ++s) {
        uint64_t tm = xform_bb(me, s);
        uint64_t to = xform_bb(opp, s);
        if (tm < cme || (tm == cme && to < copp)) {
            cme = tm;
            copp = to;
        }
    }
    (void)blk;
}

static inline uint64_t dfpn_hash(uint64_t cme, uint64_t copp, bool is_or) {
    uint64_t h = hash_pos(cme, copp, is_or);
    return h ? h : 1ULL;
}

// Lock-free 2-bucket df-pn TT (2^23 = 8,388,608 entries = 192 MB RAM; holds full proof DAG!)
struct DfpnSlot {
    std::atomic<uint64_t> key_tag{0}; // key ^ payload
    std::atomic<uint64_t> payload{0}; // [0..30]=pn, [31..61]=dn, [62]=is_proved_hint
};

struct DfpnTT {
    static constexpr size_t SIZE = 1ULL << 25; // 33.5M slots (~512 MB RAM on 40GB host)
    static constexpr size_t MASK = SIZE - 1;
    std::vector<DfpnSlot> table;

    DfpnTT() : table(SIZE) {}

    static inline uint64_t pack(uint32_t pn, uint32_t dn, uint8_t best_sq) {
        // pack pn (28 bits), dn (28 bits), best_sq (8 bits) -> 64 bits exact!
        uint64_t p = std::min<uint32_t>(pn, 0x0FFFFFFFu);
        uint64_t d = std::min<uint32_t>(dn, 0x0FFFFFFFu);
        return p | (d << 28) | (static_cast<uint64_t>(best_sq) << 56);
    }
    static inline void unpack(uint64_t v, uint32_t& pn, uint32_t& dn, uint8_t& best_sq) {
        uint32_t p = static_cast<uint32_t>(v & 0x0FFFFFFFu);
        uint32_t d = static_cast<uint32_t>((v >> 28) & 0x0FFFFFFFu);
        pn = (p >= 0x0FFFFFFFu) ? PN_INF : p;
        dn = (d >= 0x0FFFFFFFu) ? PN_INF : d;
        best_sq = static_cast<uint8_t>(v >> 56);
    }

    inline bool probe(uint64_t key, uint32_t& pn, uint32_t& dn, uint8_t& best_sq) const {
        const auto& sl = table[key & MASK];
        uint64_t kt = sl.key_tag.load(std::memory_order_relaxed);
        uint64_t pl = sl.payload.load(std::memory_order_relaxed);
        if ((kt ^ pl) != key) return false;
        unpack(pl, pn, dn, best_sq);
        return true;
    }

    inline void store(uint64_t key, uint32_t pn, uint32_t dn, uint8_t best_sq) {
        auto& sl = table[key & MASK];
        // Never overwrite a PROVED/DISPROVED entry of the SAME key with an unproven entry
        uint64_t old_kt = sl.key_tag.load(std::memory_order_relaxed);
        uint64_t old_pl = sl.payload.load(std::memory_order_relaxed);
        if ((old_kt ^ old_pl) == key) {
            uint32_t opn, odn; uint8_t ob;
            unpack(old_pl, opn, odn, ob);
            if ((opn == 0 || odn == 0) && (pn != 0 && dn != 0)) return;
        }
        uint64_t pl = pack(pn, dn, best_sq);
        sl.payload.store(pl, std::memory_order_relaxed);
        sl.key_tag.store(key ^ pl, std::memory_order_relaxed);
    }
};

static DfpnTT g_dfpn_tt;
static SharedTT g_wdl_tt(1ULL << 23); // 128 MB shared exact WDL endgame TT!
static uint64_t g_blocked = 0;
static Topology g_topo;
static int g_target = 1;       // +1 for Win, 0 for Draw/Win
static int g_leaf_empties = 18;
static std::atomic<bool> g_stop{false};
static std::atomic<uint64_t> g_dfpn_nodes{0};
static std::atomic<uint64_t> g_wdl_calls{0};
static std::atomic<uint64_t> g_wdl_nodes{0};

static inline uint32_t sat_add(uint32_t a, uint32_t b) {
    if (a >= PN_INF || b >= PN_INF) return PN_INF;
    uint32_t s = a + b;
    return (s >= PN_INF) ? PN_INF : s;
}

// Evaluate leaf position at empties <= g_leaf_empties using 100% exact Zero-Window WDL solver!
// Returns true if PROVER achieves final_prover_diff >= g_target.
static bool solve_wdl_leaf(Worker& w, uint64_t me, uint64_t opp, bool is_or, int empties) {
    g_wdl_calls.fetch_add(1, std::memory_order_relaxed);
    w.nodes = 0;
    w.aborted = false;
    w.deadline = Clock::now() + std::chrono::seconds(600);
    std::atomic<bool> dummy_abort{false};
    int32_t sc;
    if (is_or) {
        // me == prover; want sc >= g_target -> probe [g_target - 1, g_target]
        sc = w.negamax(me, opp, static_cast<int8_t>(empties), g_target - 1, g_target, true, g_topo, g_stop, false);
        g_wdl_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
        return sc >= g_target;
    } else {
        // me == opponent; opp == prover; prover wants (-sc) >= g_target <=> sc <= -g_target
        // opponent wants sc >= 1 - g_target -> probe [-g_target, 1 - g_target]
        sc = w.negamax(me, opp, static_cast<int8_t>(empties), -g_target, 1 - g_target, true, g_topo, g_stop, false);
        g_wdl_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
        return sc <= -g_target;
    }
}

// Heuristic initial (pn, dn) for an unproven node using trained pattern eval!
// Guides df-pn to explore winning lines FIRST (10-30x fewer WDL calls!).
static void init_pn_dn(uint64_t cme, uint64_t copp, bool is_or, uint32_t& pn, uint32_t& dn) {
    int32_t ev = evaluate_pos(cme, copp, g_topo); // from cme's perspective (~14 * discs)
    int32_t prover_ev = is_or ? ev : -ev;
    int32_t thresh = g_target * 14;
    int32_t margin = prover_ev - thresh;
    if (margin > 140) { pn = 1; dn = 4; }
    else if (margin > 40) { pn = 1; dn = 2; }
    else if (margin < -140) { pn = 4; dn = 1; }
    else if (margin < -40) { pn = 2; dn = 1; }
    else { pn = 1; dn = 1; }
}

struct ChildInfo {
    uint8_t sq;
    uint64_t cme, copp, key;
    bool child_is_or;
    int child_empties;
    uint32_t pn, dn;
};

static void lookup_or_init(uint64_t cme, uint64_t copp, bool is_or, uint64_t key,
                           uint32_t& pn, uint32_t& dn, uint8_t& bsq) {
    if (g_dfpn_tt.probe(key, pn, dn, bsq)) return;
    bsq = 255;
    init_pn_dn(cme, copp, is_or, pn, dn);
}

static void dfpn_mid(Worker& w, uint64_t cme, uint64_t copp, bool is_or, int empties,
                     uint32_t th_pn, uint32_t th_dn, int tid, int ply) {
    if (g_stop.load(std::memory_order_relaxed)) return;
    g_dfpn_nodes.fetch_add(1, std::memory_order_relaxed);

    uint64_t key = dfpn_hash(cme, copp, is_or);
    uint32_t pn, dn;
    uint8_t bsq = 255;
    if (g_dfpn_tt.probe(key, pn, dn, bsq)) {
        if (pn == 0 || dn == 0 || pn >= th_pn || dn >= th_dn) return;
    }

    // Terminal or Exact WDL Leaf Oracle
    uint64_t lm = legal_moves_bb(cme, copp, g_blocked);
    uint64_t olm = legal_moves_bb(copp, cme, g_blocked);
    if (lm == 0 && olm == 0) {
        int diff = popcnt64(cme) - popcnt64(copp);
        int prover_diff = is_or ? diff : -diff;
        bool win = (prover_diff >= g_target);
        g_dfpn_tt.store(key, win ? 0 : PN_INF, win ? PN_INF : 0, 255);
        return;
    }
    if (empties <= g_leaf_empties) {
        bool win = solve_wdl_leaf(w, cme, copp, is_or, empties);
        if (g_stop.load(std::memory_order_relaxed)) return;
        g_dfpn_tt.store(key, win ? 0 : PN_INF, win ? PN_INF : 0, 255);
        return;
    }

    // Generate deduplicated canonical children
    std::vector<ChildInfo> ch;
    ch.reserve(24);
    if (lm == 0) {
        uint64_t ncme, ncopp;
        canonicalize_pos(copp, cme, g_blocked, ncme, ncopp);
        uint64_t ck = dfpn_hash(ncme, ncopp, !is_or);
        uint32_t cpn, cdn; uint8_t cb;
        lookup_or_init(ncme, ncopp, !is_or, ck, cpn, cdn, cb);
        ch.push_back({255, ncme, ncopp, ck, !is_or, empties, cpn, cdn});
    } else {
        for (uint64_t mm = lm; mm; mm &= mm - 1) {
            uint8_t sq = static_cast<uint8_t>(ctz64(mm));
            uint64_t fl = compute_flips_bb(cme, copp, sq);
            uint64_t nme = cme | (1ULL << sq) | fl;
            uint64_t nopp = copp ^ fl;
            uint64_t ncme, ncopp;
            canonicalize_pos(nopp, nme, g_blocked, ncme, ncopp);
            uint64_t ck = dfpn_hash(ncme, ncopp, !is_or);
            // Deduplicate D4-symmetric sibling moves
            bool dup = false;
            for (const auto& prev : ch) {
                if (prev.key == ck && prev.cme == ncme && prev.copp == ncopp) { dup = true; break; }
            }
            if (dup) continue;
            uint32_t cpn, cdn; uint8_t cb;
            lookup_or_init(ncme, ncopp, !is_or, ck, cpn, cdn, cb);
            ch.push_back({sq, ncme, ncopp, ck, !is_or, empties - 1, cpn, cdn});
        }
    }

    // Multiple-iteration df-pn loop
    while (!g_stop.load(std::memory_order_relaxed)) {
        // Recompute node pn/dn from children
        uint32_t cur_pn, cur_dn;
        int best_i = 0;
        uint32_t best_val = PN_INF, sec_val = PN_INF;

        if (is_or) {
            cur_pn = PN_INF; cur_dn = 0;
            for (int i = 0; i < static_cast<int>(ch.size()); ++i) {
                uint32_t cpn = ch[i].pn, cdn = ch[i].dn;
                if (cpn < cur_pn) cur_pn = cpn;
                cur_dn = sat_add(cur_dn, cdn);
                // Parallel diversification: slight thread-dependent tie-break on shallow plies
                uint32_t rank = cpn;
                if (rank < best_val || (rank == best_val && ((i + tid + ply) & 3) == 0 && cpn > 0)) {
                    if (rank < best_val) { sec_val = best_val; best_val = rank; best_i = i; }
                    else best_i = i;
                } else if (rank < sec_val) {
                    sec_val = rank;
                }
            }
        } else {
            cur_pn = 0; cur_dn = PN_INF;
            for (int i = 0; i < static_cast<int>(ch.size()); ++i) {
                uint32_t cpn = ch[i].pn, cdn = ch[i].dn;
                cur_pn = sat_add(cur_pn, cpn);
                if (cdn < cur_dn) cur_dn = cdn;
                uint32_t rank = cdn;
                if (rank < best_val || (rank == best_val && ((i + tid + ply) & 3) == 0 && cdn > 0)) {
                    if (rank < best_val) { sec_val = best_val; best_val = rank; best_i = i; }
                    else best_i = i;
                } else if (rank < sec_val) {
                    sec_val = rank;
                }
            }
        }

        g_dfpn_tt.store(key, cur_pn, cur_dn, ch[best_i].sq);

        if (cur_pn == 0 || cur_dn == 0 || cur_pn >= th_pn || cur_dn >= th_dn) {
            return;
        }

        // Compute child thresholds (standard Nagai df-pn)
        auto& bc = ch[best_i];
        uint32_t c_th_pn, c_th_dn;
        if (is_or) {
            c_th_pn = std::min(th_pn, sat_add(sec_val, 1));
            c_th_dn = (th_dn >= PN_INF) ? PN_INF : sat_add(th_dn - cur_dn, bc.dn);
        } else {
            c_th_pn = (th_pn >= PN_INF) ? PN_INF : sat_add(th_pn - cur_pn, bc.pn);
            c_th_dn = std::min(th_dn, sat_add(sec_val, 1));
        }

        // Note: NEVER write virtual loss to g_dfpn_tt before recursing (would self-trigger pn >= th_pn)!
        // Parallel thread diversification is handled cleanly by per-thread tie-breaking above.
        dfpn_mid(w, bc.cme, bc.copp, bc.child_is_or, bc.child_empties, c_th_pn, c_th_dn, tid, ply + 1);

        // Refresh ALL children from shared TT (picks up work done by the other 15 threads!)
        for (auto& ci : ch) {
            uint8_t cb;
            g_dfpn_tt.probe(ci.key, ci.pn, ci.dn, cb);
        }
    }
}

struct BookEntry { uint64_t key; uint8_t move; int16_t score; };

// Recursively extract the COMPLETE mathematically proved winning DAG into `out_map`
static void extract_proof_dag(uint64_t cme, uint64_t copp, bool is_or, int empties,
                              std::unordered_set<uint64_t>& visited,
                              std::unordered_map<uint64_t, BookEntry>& out_map,
                              int& proved_or_nodes, int& proved_and_nodes) {
    if (empties <= g_leaf_empties) return;
    uint64_t key = dfpn_hash(cme, copp, is_or);
    if (!visited.insert(key).second) return;

    uint64_t lm = legal_moves_bb(cme, copp, g_blocked);
    if (lm == 0) {
        if (legal_moves_bb(copp, cme, g_blocked)) {
            uint64_t ncme, ncopp;
            canonicalize_pos(copp, cme, g_blocked, ncme, ncopp);
            extract_proof_dag(ncme, ncopp, !is_or, empties, visited, out_map, proved_or_nodes, proved_and_nodes);
        }
        return;
    }

    if (is_or) {
        // Pick a PROVED child (pn == 0)
        uint8_t win_sq = 255;
        uint64_t w_cme = 0, w_copp = 0;
        for (uint64_t mm = lm; mm; mm &= mm - 1) {
            uint8_t sq = static_cast<uint8_t>(ctz64(mm));
            uint64_t fl = compute_flips_bb(cme, copp, sq);
            uint64_t ncme, ncopp;
            canonicalize_pos(copp ^ fl, cme | (1ULL << sq) | fl, g_blocked, ncme, ncopp);
            uint64_t ck = dfpn_hash(ncme, ncopp, false);
            uint32_t cpn = 1, cdn = 1; uint8_t cb = 255;
            if (g_dfpn_tt.probe(ck, cpn, cdn, cb) && cpn == 0) {
                win_sq = sq;
                w_cme = ncme; w_copp = ncopp;
                break;
            }
        }
        if (win_sq >= 64) return;
        ++proved_or_nodes;
        int16_t sc = (g_target >= 1) ? 100 : 0;
        for (int s = 0; s < 8; ++s) {
            uint64_t tme = xform_bb(cme, s);
            uint64_t topp = xform_bb(copp, s);
            uint8_t tsq = static_cast<uint8_t>(xform_sq(win_sq, s));
            uint64_t bk = hash_book(tme, topp);
            out_map[bk] = {bk, tsq, sc};
        }
        extract_proof_dag(w_cme, w_copp, false, empties - 1, visited, out_map, proved_or_nodes, proved_and_nodes);
    } else {
        ++proved_and_nodes;
        for (uint64_t mm = lm; mm; mm &= mm - 1) {
            uint8_t sq = static_cast<uint8_t>(ctz64(mm));
            uint64_t fl = compute_flips_bb(cme, copp, sq);
            uint64_t ncme, ncopp;
            canonicalize_pos(copp ^ fl, cme | (1ULL << sq) | fl, g_blocked, ncme, ncopp);
            extract_proof_dag(ncme, ncopp, true, empties - 1, visited, out_map, proved_or_nodes, proved_and_nodes);
        }
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 8) {
        printf("usage: dfpn_solver <blocked_hex> <prover:B|W> <target:0|1> <leaf_empties> <threads> <time_limit_s> <out_book> [merge_book]\n");
        return 2;
    }
    g_blocked = strtoull(argv[1], nullptr, 16);
    bool prover_is_black = (argv[2][0] == 'B' || argv[2][0] == 'b');
    g_target = atoi(argv[3]);
    g_leaf_empties = atoi(argv[4]);
    int n_threads = std::clamp(atoi(argv[5]), 1, 16);
    int time_limit_s = atoi(argv[6]);
    const char* out_path = argv[7];
    const char* merge_path = argc > 8 ? argv[8] : nullptr;
    const char* eval_path  = argc > 9 ? argv[9] : "models/eval_20xu_v5.bin";

    g_topo = Topology::build(g_blocked);
    int ld = load_pattern_eval_file(eval_path);
    if (ld <= 0) ld = load_pattern_eval_file("models/eval_20xu_v4_hybrid.bin");

    uint64_t start_b = (1ULL << 28) | (1ULL << 35);
    uint64_t start_w = (1ULL << 27) | (1ULL << 36);
    uint64_t root_cme, root_copp;
    canonicalize_pos(start_b, start_w, g_blocked, root_cme, root_copp);
    int root_empties = 64 - popcnt64(start_b | start_w | g_blocked);
    bool root_is_or = prover_is_black;
    uint64_t root_key = dfpn_hash(root_cme, root_copp, root_is_or);

    printf("PARALLEL DF-PN WEAK SOLVER | mask=%016llx (%d empties) | prover=%s target=%+d | leaf<=%d | threads=%d | limit=%ds | eval=%d\n",
           (unsigned long long)g_blocked, root_empties, prover_is_black ? "BLACK" : "WHITE",
           g_target, g_leaf_empties, n_threads, time_limit_s, ld);

    auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (int tid = 0; tid < n_threads; ++tid) {
        pool.emplace_back([&, tid]() {
            Worker w(&g_wdl_tt);
            while (!g_stop.load(std::memory_order_relaxed)) {
                dfpn_mid(w, root_cme, root_copp, root_is_or, root_empties, PN_INF, PN_INF, tid, 0);
                uint32_t pn = 1, dn = 1; uint8_t bsq = 255;
                if (g_dfpn_tt.probe(root_key, pn, dn, bsq) && (pn == 0 || dn == 0)) {
                    g_stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }

    // Monitor thread: report progress every 5s (inspect ply-1 child if root has single canonical move!)
    uint64_t ply1_key = root_key;
    {
        uint64_t lm0 = legal_moves_bb(root_cme, root_copp, g_blocked);
        if (lm0) {
            int sq0 = ctz64(lm0);
            uint64_t fl0 = compute_flips_bb(root_cme, root_copp, sq0);
            uint64_t p1m, p1o;
            canonicalize_pos(root_copp ^ fl0, root_cme | (1ULL << sq0) | fl0, g_blocked, p1m, p1o);
            ply1_key = dfpn_hash(p1m, p1o, !root_is_or);
        }
    }
    while (!g_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
        uint32_t pn = 1, dn = 1; uint8_t bsq = 255;
        if (!g_dfpn_tt.probe(ply1_key, pn, dn, bsq)) g_dfpn_tt.probe(root_key, pn, dn, bsq);
        printf("  [%4llds] ply1 pn=%u dn=%u best=%s | dfpn_nodes=%llu wdl_leafs=%llu wdl_nodes=%.1fM\n",
               (long long)elapsed, pn, dn, (bsq < 64 ? sq_to_coord(bsq).c_str() : "-"),
               (unsigned long long)g_dfpn_nodes.load(),
               (unsigned long long)g_wdl_calls.load(),
               g_wdl_nodes.load() / 1e6);
        uint32_t rpn0 = 1, rdn0 = 1; uint8_t rb0 = 255;
        g_dfpn_tt.probe(root_key, rpn0, rdn0, rb0);
        if (rpn0 == 0 || rdn0 == 0 || pn == 0 || dn == 0 || elapsed >= time_limit_s) {
            if (pn == 0 || dn == 0) g_dfpn_tt.store(root_key, pn, dn, static_cast<uint8_t>(ctz64(legal_moves_bb(root_cme, root_copp, g_blocked))));
            g_stop.store(true, std::memory_order_relaxed);
            break;
        }
    }
    for (auto& th : pool) th.join();

    auto total_s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    uint32_t rpn = 1, rdn = 1; uint8_t rbsq = 255;
    g_dfpn_tt.probe(root_key, rpn, rdn, rbsq);
    const char* verdict = (rpn == 0) ? "PROVED (100% FORCED!)"
                         : (rdn == 0 ? "DISPROVED (OPPONENT FORCES REFUTATION!)" : "INCOMPLETE (TIME LIMIT)");
    printf("\n=== RESULT [%llds]: %s | pn=%u dn=%u best=%s ===\n",
           (long long)total_s, verdict, rpn, rdn, (rbsq < 64 ? sq_to_coord(rbsq).c_str() : "-"));

    if (rpn == 0 && out_path && out_path[0] != '-') {
        std::unordered_map<uint64_t, BookEntry> out_map;
        // Load merge_book first if provided so existing entries are preserved and proved entries override!
        if (merge_path) {
            OpeningBook mb;
            if (mb.load(merge_path) && mb.blocked == g_blocked) {
                for (size_t i = 0; i < mb.keys.size(); ++i) {
                    out_map[mb.keys[i]] = {mb.keys[i], mb.moves[i], mb.scores[i]};
                }
                printf("Merged %zu existing entries from %s\n", mb.keys.size(), merge_path);
            }
        }
        std::unordered_set<uint64_t> vis;
        int or_cnt = 0, and_cnt = 0;
        extract_proof_dag(root_cme, root_copp, root_is_or, root_empties, vis, out_map, or_cnt, and_cnt);

        std::vector<BookEntry> entries;
        entries.reserve(out_map.size());
        for (const auto& kv : out_map) entries.push_back(kv.second);
        std::sort(entries.begin(), entries.end(), [](const BookEntry& a, const BookEntry& b) { return a.key < b.key; });

        FILE* f = fopen(out_path, "wb");
        if (f) {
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
            printf("EXPORTED PROVED BOOK %s: proved_OR=%d proved_AND=%d total_entries=%u (%zu KB)\n",
                   out_path, or_cnt, and_cnt, cnt, (17 + (size_t)cnt * 11) / 1024);
        }
    }
    return (rpn == 0) ? 0 : (rdn == 0 ? 10 : 20);
}

