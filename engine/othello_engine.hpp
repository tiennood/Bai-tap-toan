#pragma once
// =============================================================================
// Bai Tap Toan — Pure C++17 Bitboard Othello / Generalized Reversi Engine
// =============================================================================
// Standalone, zero-dependency algorithm header (no Android/JNI/Vision/UI).
// Supports:
//   - 64-bit SIMD Bitboards (AVX2 legal moves, 4-Axis Carry-Propagate/LZCNT flips, NEON/scalar)
//   - Arbitrary blocked-cell topologies (8x8, 4-Hole, Octagon-12, Cross-16, custom)
//   - 4-Way 64B Cache-Line Lock-Free Transposition Table (256 MB default on PC) + 128-bit wyhash
//   - OTHE v3/v4/v5 N-Tuple Evaluator (12 pats x 16 smooth phases, BMI2 PEXT + interleaved w_pairs)
//   - Full-Segment + Wall/Corner Exact Stability (Kogge-Stone 4-axis) + 2-Way Exact Cutoffs
//   - Runtime-Configurable Per-Board Multi-ProbCut (models/mpc_v5.cfg) + Pure Minimax Default
//   - Persistent Worker Pool Lazy SMP (Midgame PVS+Aspiration+Salvage, Exact WDL & Margin Endgame)
//   - Thermal-Adaptive Multi-Thread Pondering + OTHB v1 Binary Opening Book
// =============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using Clock = std::chrono::steady_clock;

constexpr uint64_t NOT_A = 0xFEFEFEFEFEFEFEFEULL;
constexpr uint64_t NOT_H = 0x7F7F7F7F7F7F7F7FULL;

constexpr int MAX_WORKER_THREADS = 32;
constexpr int WORKER_THREADS = 16;             // Default PC worker capacity (auto-scaled to host concurrency)
constexpr size_t LOCAL_TT_BUCKETS = 1ULL << 14; // 1MB fallback (16K x 4-way x 16B) for standalone Worker tests

static std::atomic<int> g_thermal_level{0}; // Android PowerManager thermal status: 0=NONE,1=LIGHT,2=MOD,3=SEVERE,4+=CRIT

static inline size_t floor_pow2_size(size_t n) {
    if (n < 1024) return 1024;
    size_t p = 1024;
    while ((p << 1) <= n && (p << 1) > p) p <<= 1;
    return p;
}

struct CpuTopology {
    std::vector<int> big_cpus;     // Big + Prime cores sorted fastest-first (heterogeneous ARM SoCs)
    std::vector<int> ponder_cpus;  // Cooler non-prime cores for background pondering
    int online_cpus = 8;
    int default_search_threads = 8;
    size_t shared_tt_buckets = 1ULL << 21; // 128MB (2M x 4-way x 16B) default; 256MB on >=12GB PC

    CpuTopology() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw > 0) online_cpus = static_cast<int>(hw);
#if defined(__linux__) || defined(__ANDROID__)
        long n_on = sysconf(_SC_NPROCESSORS_ONLN);
        if (n_on > 0) online_cpus = static_cast<int>(n_on);
        long pages = sysconf(_SC_PHYS_PAGES);
        long psz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && psz > 0) {
            uint64_t ram_mb = (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz)) >> 20;
            if (ram_mb >= 12000) {
                shared_tt_buckets = 1ULL << 22; // 4M x 64B = 256MB on 12GB+ PC/Server
            } else if (ram_mb >= 5500) {
                shared_tt_buckets = 1ULL << 21; // 2M x 64B = 128MB
            } else {
                shared_tt_buckets = 1ULL << 20; // 1M x 64B = 64MB
            }
        }
        std::vector<std::pair<long, int>> freq_cpu;
        long peak_freq = 0;
        for (int c = 0; c < std::min(online_cpus, 64); ++c) {
            char p[96];
            std::snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE* fp = std::fopen(p, "r");
            if (fp) {
                long f = 0;
                if (std::fscanf(fp, "%ld", &f) == 1 && f > 0) {
                    freq_cpu.push_back({f, c});
                    if (f > peak_freq) peak_freq = f;
                }
                std::fclose(fp);
            }
        }
        bool heterogeneous = false;
        if (peak_freq > 0 && freq_cpu.size() >= 4) {
            long min_freq = peak_freq;
            for (const auto& fc : freq_cpu) min_freq = std::min(min_freq, fc.first);
            heterogeneous = (min_freq * 100 < peak_freq * 80);
        }
        if (heterogeneous) {
            std::sort(freq_cpu.begin(), freq_cpu.end(),
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                      });
            long thresh = (peak_freq * 80) / 100;
            for (const auto& fc : freq_cpu) {
                if (fc.first >= thresh && static_cast<int>(big_cpus.size()) < MAX_WORKER_THREADS) {
                    big_cpus.push_back(fc.second);
                }
            }
            if (big_cpus.size() >= 4 && online_cpus <= 10) {
                default_search_threads = static_cast<int>(big_cpus.size());
                for (size_t i = big_cpus.size() - 1; i >= 1 && ponder_cpus.size() < 2; --i) {
                    ponder_cpus.push_back(big_cpus[i]);
                }
                if (ponder_cpus.empty()) ponder_cpus.push_back(big_cpus.back());
            } else {
                ponder_cpus = big_cpus;
                big_cpus.clear();
                default_search_threads = std::clamp(online_cpus, 2, MAX_WORKER_THREADS);
            }
        } else {
            default_search_threads = std::clamp(online_cpus, 2, MAX_WORKER_THREADS);
        }
#else
        default_search_threads = std::clamp(online_cpus, 2, MAX_WORKER_THREADS);
        if (sizeof(void*) >= 8 && online_cpus >= 8) {
            shared_tt_buckets = 1ULL << 22; // 256MB (4M x 64B 4-way buckets) on 64-bit PC
        }
#endif
        if (const char* env_th = std::getenv("OTHELLO_THREADS")) {
            int t = std::atoi(env_th);
            if (t >= 1) default_search_threads = std::clamp(t, 1, MAX_WORKER_THREADS);
        }
        if (const char* env_tt = std::getenv("OTHELLO_TT_MB")) {
            long long mb = std::atoll(env_tt);
            if (mb >= 4 && mb <= 8192) {
                size_t bytes = static_cast<size_t>(mb) << 20;
                shared_tt_buckets = floor_pow2_size(bytes / 64ULL);
            }
        }
    }

    int effective_search_threads() const {
        int th = g_thermal_level.load(std::memory_order_relaxed);
        int base = default_search_threads;
        if (th >= 4) return std::clamp(base / 2, 1, MAX_WORKER_THREADS);
        if (th == 3) return std::clamp(base - 2, 1, MAX_WORKER_THREADS);
        return std::clamp(base, 1, MAX_WORKER_THREADS);
    }

    int effective_ponder_threads() const {
        int th = g_thermal_level.load(std::memory_order_relaxed);
        if (th >= 3) return 0;
        if (th == 2) return 1;
        return static_cast<int>(std::clamp<size_t>(ponder_cpus.empty() ? 1 : ponder_cpus.size(), 1, 2));
    }

    int effective_ponder_ms(int requested_ms) const {
        int th = g_thermal_level.load(std::memory_order_relaxed);
        if (th >= 3) return 0;
        if (th == 2) return std::min(requested_ms, 4000);
        return std::min(requested_ms, 7000);
    }

    static void apply_thread_affinity(const std::vector<int>& cpus, int nice_val = 0) {
#if defined(__linux__) || defined(__ANDROID__)
        if (!cpus.empty()) {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int c : cpus) {
                if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
            }
            sched_setaffinity(0, sizeof(set), &set);
        }
        if (nice_val != 0) {
            setpriority(PRIO_PROCESS, 0, nice_val);
        }
#else
        (void)cpus; (void)nice_val;
#endif
    }
};

static const CpuTopology& cpu_topo() {
    static const CpuTopology inst;
    return inst;
}

constexpr uint8_t FLAG_EXACT = 0;
constexpr uint8_t FLAG_LOWER = 1;
constexpr uint8_t FLAG_UPPER = 2;
constexpr int32_t INF = 100000;

constexpr int BLACK = 1;
constexpr int WHITE = -1;

struct TTData {
    int32_t score = 0;
    int8_t depth = 0;
    uint8_t flag = 0;
    uint8_t best_sq = 255;
    uint8_t gen = 0;
};

struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> payload{0};
};

// 4-Way Set-Associative Lock-Free Transposition Table (64B bucket = EXACTLY 1 x86_64/ARM64 cache line!):
// Probing all 4 ways touches a single cache line; priority replacement protects deep/exact same-gen entries.
struct alignas(64) TTBucket {
    AtomicTTEntry slots[4];
};
static_assert(sizeof(TTBucket) == 64, "TTBucket must fit a single 64-byte cache line");

class SharedTT {
public:
    explicit SharedTT(size_t buckets = 0) {
        size_t nb = floor_pow2_size((buckets > 0) ? buckets : cpu_topo().shared_tt_buckets);
        size_ = nb;
        mask_ = nb - 1;
        table_ = std::make_unique<TTBucket[]>(nb);
    }

    void clear() {
        for (size_t i = 0; i < size_; ++i) {
            for (int w = 0; w < 4; ++w) {
                table_[i].slots[w].key_xor.store(0, std::memory_order_relaxed);
                table_[i].slots[w].payload.store(0, std::memory_order_relaxed);
            }
        }
    }

    void next_gen() {
        gen_ = static_cast<uint8_t>((gen_ + 1) & 0xFF);
        if (gen_ == 0) gen_ = 1;
    }

    uint8_t gen() const { return gen_; }
    size_t bucket_count() const { return size_; }

    static inline uint64_t pack(int32_t score, int8_t depth, uint8_t flag, uint8_t best_sq, uint8_t gen) {
        return static_cast<uint64_t>(static_cast<uint32_t>(score)) |
               (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 32) |
               (static_cast<uint64_t>(flag) << 40) |
               (static_cast<uint64_t>(best_sq) << 48) |
               (static_cast<uint64_t>(gen) << 56);
    }

    static inline TTData unpack(uint64_t p) {
        TTData d;
        d.score = static_cast<int32_t>(static_cast<uint32_t>(p & 0xFFFFFFFFULL));
        d.depth = static_cast<int8_t>((p >> 32) & 0xFF);
        d.flag = static_cast<uint8_t>((p >> 40) & 0xFF);
        d.best_sq = static_cast<uint8_t>((p >> 48) & 0xFF);
        d.gen = static_cast<uint8_t>((p >> 56) & 0xFF);
        return d;
    }

    inline void prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table_[static_cast<size_t>(key) & mask_], 0, 1);
#elif defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(&table_[static_cast<size_t>(key) & mask_]), _MM_HINT_T1);
#else
        (void)key;
#endif
    }

    inline bool probe(uint64_t key, TTData& out) const {
        const auto& b = table_[static_cast<size_t>(key) & mask_];
        for (int w = 0; w < 4; ++w) {
            uint64_t p = b.slots[w].payload.load(std::memory_order_relaxed);
            uint64_t kx = b.slots[w].key_xor.load(std::memory_order_relaxed);
            if (p != 0 && (kx ^ p) == key) {
                out = unpack(p);
                return true;
            }
        }
        return false;
    }

    inline void store(uint64_t key, int32_t score, int8_t depth, uint8_t flag, uint8_t best_sq) {
        auto& b = table_[static_cast<size_t>(key) & mask_];
        uint64_t p = pack(score, depth, flag, best_sq, gen_);
        uint64_t kx = key ^ p;

        int victim = 0;
        int victim_prio = 0x7FFFFFFF;
        int empty_slot = -1;

        for (int w = 0; w < 4; ++w) {
            uint64_t sp = b.slots[w].payload.load(std::memory_order_relaxed);
            uint64_t skx = b.slots[w].key_xor.load(std::memory_order_relaxed);
            if (sp == 0) {
                if (empty_slot < 0) empty_slot = w;
                continue;
            }
            if ((skx ^ sp) == key) {
                TTData old_d = unpack(sp);
                bool same_exact = ((old_d.flag & 4) == (flag & 4));
                if (same_exact && old_d.gen == gen_) {
                    if (old_d.depth > depth) return;
                    if (old_d.depth == depth && (old_d.flag & 3) == FLAG_EXACT && (flag & 3) != FLAG_EXACT) return;
                }
                b.slots[w].key_xor.store(kx, std::memory_order_relaxed);
                b.slots[w].payload.store(p, std::memory_order_relaxed);
                return;
            }
            TTData old_d = unpack(sp);
            int prio = static_cast<int>(old_d.depth) * 2
                     + ((old_d.flag & 4) ? 64 : 0)
                     + (((old_d.flag & 3) == FLAG_EXACT) ? 4 : 0)
                     - ((old_d.gen != gen_) ? 1024 : 0);
            if (prio < victim_prio) {
                victim_prio = prio;
                victim = w;
            }
        }

        int dst = (empty_slot >= 0) ? empty_slot : victim;
        b.slots[dst].key_xor.store(kx, std::memory_order_relaxed);
        b.slots[dst].payload.store(p, std::memory_order_relaxed);
    }

private:
    size_t size_ = 0;
    size_t mask_ = 0;
    uint8_t gen_ = 1;
    std::unique_ptr<TTBucket[]> table_;
};

static inline uint64_t dilate_8(uint64_t x) {
    uint64_t h = x | ((x & NOT_H) << 1) | ((x & NOT_A) >> 1);
    return h | (h << 8) | (h >> 8);
}

static inline uint64_t shift_dir(uint64_t bits, int dir) {
    switch (dir) {
        case 0: return (bits & NOT_H) << 1;  // E
        case 1: return (bits & NOT_A) >> 1;  // W
        case 2: return bits << 8;            // S
        case 3: return bits >> 8;            // N
        case 4: return (bits & NOT_H) << 9;  // SE
        case 5: return (bits & NOT_A) << 7;  // SW
        case 6: return (bits & NOT_H) >> 7;  // NE
        default: return (bits & NOT_A) >> 9; // NW
    }
}

#if defined(__ARM_NEON)
static inline uint64x2_t neon_ray_moves(uint64x2_t v_me, uint64x2_t v_opp, int64x2_t sh1, int64x2_t sh2) {
    uint64x2_t f = vandq_u64(v_opp, vshlq_u64(v_me, sh1));
    f = vorrq_u64(f, vandq_u64(v_opp, vshlq_u64(f, sh1)));
    uint64x2_t o2 = vandq_u64(v_opp, vshlq_u64(v_opp, sh1));
    f = vorrq_u64(f, vandq_u64(o2, vshlq_u64(f, sh2)));
    f = vorrq_u64(f, vandq_u64(o2, vshlq_u64(f, sh2)));
    return vshlq_u64(f, sh1);
}

static inline uint64x2_t neon_ray_flips(uint64x2_t v_mv, uint64x2_t v_me, uint64x2_t v_opp, int64x2_t sh1, int64x2_t sh2) {
    uint64x2_t f = vandq_u64(v_opp, vshlq_u64(v_mv, sh1));
    f = vorrq_u64(f, vandq_u64(v_opp, vshlq_u64(f, sh1)));
    uint64x2_t o2 = vandq_u64(v_opp, vshlq_u64(v_opp, sh1));
    f = vorrq_u64(f, vandq_u64(o2, vshlq_u64(f, sh2)));
    f = vorrq_u64(f, vandq_u64(o2, vshlq_u64(f, sh2)));
    uint64x2_t mask = vtstq_u64(vshlq_u64(f, sh1), v_me);
    return vandq_u64(f, mask);
}
#endif

static inline uint64_t legal_moves_bb(uint64_t me, uint64_t opp, uint64_t blocked) {
    const uint64_t empty = ~(me | opp | blocked);
    const uint64_t opp_h = opp & 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t opp_v = opp & 0x00FFFFFFFFFFFF00ULL;
    const uint64_t opp_d = opp & 0x007E7E7E7E7E7E00ULL;
#if defined(__AVX2__)
    const __m256i v_sh  = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i v_sh2 = _mm256_set_epi64x(14, 18, 16, 2);
    const __m256i v_opp = _mm256_set_epi64x(opp_d, opp_d, opp_v, opp_h);
    const __m256i v_me  = _mm256_set1_epi64x(static_cast<int64_t>(me));

    __m256i fp = _mm256_and_si256(v_opp, _mm256_sllv_epi64(v_me, v_sh));
    fp = _mm256_or_si256(fp, _mm256_and_si256(v_opp, _mm256_sllv_epi64(fp, v_sh)));
    __m256i op2 = _mm256_and_si256(v_opp, _mm256_sllv_epi64(v_opp, v_sh));
    fp = _mm256_or_si256(fp, _mm256_and_si256(op2, _mm256_sllv_epi64(fp, v_sh2)));
    fp = _mm256_or_si256(fp, _mm256_and_si256(op2, _mm256_sllv_epi64(fp, v_sh2)));
    __m256i mp = _mm256_sllv_epi64(fp, v_sh);

    __m256i fn = _mm256_and_si256(v_opp, _mm256_srlv_epi64(v_me, v_sh));
    fn = _mm256_or_si256(fn, _mm256_and_si256(v_opp, _mm256_srlv_epi64(fn, v_sh)));
    __m256i on2 = _mm256_and_si256(v_opp, _mm256_srlv_epi64(v_opp, v_sh));
    fn = _mm256_or_si256(fn, _mm256_and_si256(on2, _mm256_srlv_epi64(fn, v_sh2)));
    fn = _mm256_or_si256(fn, _mm256_and_si256(on2, _mm256_srlv_epi64(fn, v_sh2)));
    __m256i mn = _mm256_srlv_epi64(fn, v_sh);

    __m256i m = _mm256_or_si256(mp, mn);
    __m128i lo = _mm_or_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    uint64_t res = static_cast<uint64_t>(_mm_cvtsi128_si64(lo)) |
                   static_cast<uint64_t>(_mm_extract_epi64(lo, 1));
    return res & empty;
#elif defined(__ARM_NEON)
    const uint64x2_t v_me = vdupq_n_u64(me);
    const uint64x2_t v_hv = {opp_h, opp_v};
    const uint64x2_t v_dd = vdupq_n_u64(opp_d);
    const int64x2_t sh_hv_p = {1, 8},   sh_hv_p2 = {2, 16};
    const int64x2_t sh_hv_n = {-1, -8}, sh_hv_n2 = {-2, -16};
    const int64x2_t sh_dd_p = {9, 7},   sh_dd_p2 = {18, 14};
    const int64x2_t sh_dd_n = {-9, -7}, sh_dd_n2 = {-18, -14};
    uint64x2_t m = vorrq_u64(
        vorrq_u64(neon_ray_moves(v_me, v_hv, sh_hv_p, sh_hv_p2),
                  neon_ray_moves(v_me, v_hv, sh_hv_n, sh_hv_n2)),
        vorrq_u64(neon_ray_moves(v_me, v_dd, sh_dd_p, sh_dd_p2),
                  neon_ray_moves(v_me, v_dd, sh_dd_n, sh_dd_n2)));
    return (vgetq_lane_u64(m, 0) | vgetq_lane_u64(m, 1)) & empty;
#else
    auto ray_p = [](uint64_t m, uint64_t o, int s) -> uint64_t {
        uint64_t f = o & (m << s);
        f |= o & (f << s);
        uint64_t o2 = o & (o << s);
        f |= o2 & (f << (s * 2));
        f |= o2 & (f << (s * 2));
        return f << s;
    };
    auto ray_n = [](uint64_t m, uint64_t o, int s) -> uint64_t {
        uint64_t f = o & (m >> s);
        f |= o & (f >> s);
        uint64_t o2 = o & (o >> s);
        f |= o2 & (f >> (s * 2));
        f |= o2 & (f >> (s * 2));
        return f >> s;
    };
    uint64_t res = ray_p(me, opp_h, 1) | ray_n(me, opp_h, 1) |
                   ray_p(me, opp_v, 8) | ray_n(me, opp_v, 8) |
                   ray_p(me, opp_d, 9) | ray_n(me, opp_d, 9) |
                   ray_p(me, opp_d, 7) | ray_n(me, opp_d, 7);
    return res & empty;
#endif
}

static inline uint64_t compute_flips_bb(uint64_t me, uint64_t opp, int sq) {
    const uint64_t mv = 1ULL << sq;
    const uint64_t opp_h = opp & 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t opp_v = opp & 0x00FFFFFFFFFFFF00ULL;
    const uint64_t opp_d = opp & 0x007E7E7E7E7E7E00ULL;
#if defined(__AVX2__)
    const __m256i v_sh   = _mm256_set_epi64x(7, 9, 8, 1);
    const __m256i v_sh2  = _mm256_set_epi64x(14, 18, 16, 2);
    const __m256i v_opp  = _mm256_set_epi64x(opp_d, opp_d, opp_v, opp_h);
    const __m256i v_mv   = _mm256_set1_epi64x(static_cast<int64_t>(mv));
    const __m256i v_me   = _mm256_set1_epi64x(static_cast<int64_t>(me));
    const __m256i v_zero = _mm256_setzero_si256();

    __m256i fp = _mm256_and_si256(v_opp, _mm256_sllv_epi64(v_mv, v_sh));
    fp = _mm256_or_si256(fp, _mm256_and_si256(v_opp, _mm256_sllv_epi64(fp, v_sh)));
    __m256i op2 = _mm256_and_si256(v_opp, _mm256_sllv_epi64(v_opp, v_sh));
    fp = _mm256_or_si256(fp, _mm256_and_si256(op2, _mm256_sllv_epi64(fp, v_sh2)));
    fp = _mm256_or_si256(fp, _mm256_and_si256(op2, _mm256_sllv_epi64(fp, v_sh2)));
    __m256i ep = _mm256_and_si256(_mm256_sllv_epi64(fp, v_sh), v_me);
    fp = _mm256_andnot_si256(_mm256_cmpeq_epi64(ep, v_zero), fp);

    __m256i fn = _mm256_and_si256(v_opp, _mm256_srlv_epi64(v_mv, v_sh));
    fn = _mm256_or_si256(fn, _mm256_and_si256(v_opp, _mm256_srlv_epi64(fn, v_sh)));
    __m256i on2 = _mm256_and_si256(v_opp, _mm256_srlv_epi64(v_opp, v_sh));
    fn = _mm256_or_si256(fn, _mm256_and_si256(on2, _mm256_srlv_epi64(fn, v_sh2)));
    fn = _mm256_or_si256(fn, _mm256_and_si256(on2, _mm256_srlv_epi64(fn, v_sh2)));
    __m256i en = _mm256_and_si256(_mm256_srlv_epi64(fn, v_sh), v_me);
    fn = _mm256_andnot_si256(_mm256_cmpeq_epi64(en, v_zero), fn);

    __m256i fl = _mm256_or_si256(fp, fn);
    __m128i lo = _mm_or_si128(_mm256_castsi256_si128(fl), _mm256_extracti128_si256(fl, 1));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(lo)) |
           static_cast<uint64_t>(_mm_extract_epi64(lo, 1));
#elif defined(__ARM_NEON)
    const uint64x2_t v_mv = vdupq_n_u64(mv);
    const uint64x2_t v_me = vdupq_n_u64(me);
    const uint64x2_t v_hv = {opp_h, opp_v};
    const uint64x2_t v_dd = vdupq_n_u64(opp_d);
    const int64x2_t sh_hv_p = {1, 8},   sh_hv_p2 = {2, 16};
    const int64x2_t sh_hv_n = {-1, -8}, sh_hv_n2 = {-2, -16};
    const int64x2_t sh_dd_p = {9, 7},   sh_dd_p2 = {18, 14};
    const int64x2_t sh_dd_n = {-9, -7}, sh_dd_n2 = {-18, -14};
    uint64x2_t fl = vorrq_u64(
        vorrq_u64(neon_ray_flips(v_mv, v_me, v_hv, sh_hv_p, sh_hv_p2),
                  neon_ray_flips(v_mv, v_me, v_hv, sh_hv_n, sh_hv_n2)),
        vorrq_u64(neon_ray_flips(v_mv, v_me, v_dd, sh_dd_p, sh_dd_p2),
                  neon_ray_flips(v_mv, v_me, v_dd, sh_dd_n, sh_dd_n2)));
    return vgetq_lane_u64(fl, 0) | vgetq_lane_u64(fl, 1);
#else
    auto flip_p = [me](uint64_t m, uint64_t o, int s) -> uint64_t {
        uint64_t f = o & (m << s);
        f |= o & (f << s);
        uint64_t o2 = o & (o << s);
        f |= o2 & (f << (s * 2));
        f |= o2 & (f << (s * 2));
        return ((f << s) & me) ? f : 0ULL;
    };
    auto flip_n = [me](uint64_t m, uint64_t o, int s) -> uint64_t {
        uint64_t f = o & (m >> s);
        f |= o & (f >> s);
        uint64_t o2 = o & (o >> s);
        f |= o2 & (f >> (s * 2));
        f |= o2 & (f >> (s * 2));
        return ((f >> s) & me) ? f : 0ULL;
    };
    return flip_p(mv, opp_h, 1) | flip_n(mv, opp_h, 1) |
           flip_p(mv, opp_v, 8) | flip_n(mv, opp_v, 8) |
           flip_p(mv, opp_d, 9) | flip_n(mv, opp_d, 9) |
           flip_p(mv, opp_d, 7) | flip_n(mv, opp_d, 7);
#endif
}

static inline int popcnt64(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

static constexpr std::array<uint64_t, 64> make_adj_masks() {
    std::array<uint64_t, 64> a{};
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bit = 1ULL << sq;
        uint64_t h = ((bit & NOT_H) << 1) | ((bit & NOT_A) >> 1);
        uint64_t b = bit | h;
        a[sq] = (h | (b << 8) | (b >> 8)) & ~bit;
    }
    return a;
}
static constexpr auto ADJ_MASK = make_adj_masks();

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Legacy OTHB v1 book hash (kept exclusively for OpeningBook::probe binary compatibility).
static inline uint64_t hash_book(uint64_t me, uint64_t opp) {
    uint64_t x = me * 0x9E3779B97F4A7C15ULL ^ opp * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Fast 2-MUL 128-bit wyhash-style non-zero SharedTT hash (full 64-bit avalanche on both me & opp in ~6 cycles!)
static inline uint64_t hash_pos(uint64_t me, uint64_t opp, bool exact) {
    static constexpr uint64_t K1 = 0x9E3779B97F4A7C15ULL;
    static constexpr uint64_t K2 = 0xBF58476D1CE4E5B9ULL;
    static constexpr uint64_t K3 = 0x94D049BB133111EBULL;
#if defined(__SIZEOF_INT128__)
    __uint128_t r1 = static_cast<__uint128_t>(me ^ K1) * static_cast<__uint128_t>(opp ^ K2);
    uint64_t x = static_cast<uint64_t>(r1) ^ static_cast<uint64_t>(r1 >> 64) ^ (exact ? K3 : 0ULL);
    __uint128_t r2 = static_cast<__uint128_t>(x ^ (me >> 32)) * static_cast<__uint128_t>(K3 ^ ((opp << 17) | (opp >> 47)));
    uint64_t h = static_cast<uint64_t>(r2) ^ static_cast<uint64_t>(r2 >> 64);
    return h ? h : 1ULL;
#else
    uint64_t h1 = splitmix64(me ^ K1);
    uint64_t h2 = splitmix64(opp ^ 0xD1B54A32D192ED03ULL);
    uint64_t x = h1 ^ (h2 * K2 ^ (h2 >> 29));
    if (exact) x ^= K3;
    uint64_t h = splitmix64(x);
    return h ? h : 1ULL;
#endif
}

struct Board {
    uint64_t black = 0;
    uint64_t white = 0;
    uint64_t blocked = 0;

    bool operator==(const Board& o) const {
        return black == o.black && white == o.white && blocked == o.blocked;
    }
    bool operator!=(const Board& o) const { return !(*this == o); }
    int empty_count() const { return 64 - popcnt64(black | white | blocked); }
};

static inline uint64_t legal_for(const Board& b, int side) {
    return side == BLACK ? legal_moves_bb(b.black, b.white, b.blocked)
                         : legal_moves_bb(b.white, b.black, b.blocked);
}

static inline Board apply_move_board(const Board& b, int side, int sq) {
    uint64_t mv = 1ULL << sq;
    if (side == BLACK) {
        uint64_t fl = compute_flips_bb(b.black, b.white, sq);
        return {b.black | mv | fl, b.white ^ fl, b.blocked};
    } else {
        uint64_t fl = compute_flips_bb(b.white, b.black, sq);
        return {b.black ^ fl, b.white | mv | fl, b.blocked};
    }
}

static inline bool find_legal_transition(const Board& prev, const Board& curr, int player) {
    if (prev.blocked != curr.blocked) return false;
    uint64_t added = (curr.black | curr.white) & ~(prev.black | prev.white);
    if (popcnt64(added) != 1) return false;
    int sq = ctz64(added);
    uint64_t me = (player == BLACK) ? prev.black : prev.white;
    uint64_t opp = (player == BLACK) ? prev.white : prev.black;
    if (compute_flips_bb(me, opp, sq) == 0) return false;
    return apply_move_board(prev, player, sq) == curr;
}

static inline bool is_game_over_board(const Board& b) {
    return legal_moves_bb(b.black, b.white, b.blocked) == 0 &&
           legal_moves_bb(b.white, b.black, b.blocked) == 0;
}

enum class BoardKind : uint8_t { STD_8X8, FOUR_HOLE, OCTAGON_12, CROSS_16, GENERIC };

constexpr uint64_t MASK_4HOLE   = 0x0042000000004200ULL;
constexpr uint64_t MASK_OCT12   = 0xC3810000000081C3ULL;
constexpr uint64_t MASK_CROSS16 = 0xC3C300000000C3C3ULL;

struct Topology {
    uint64_t blocked = 0;
    uint64_t corners = 0;
    BoardKind kind = BoardKind::GENERIC;
    uint64_t notch_sq = 0;
    uint64_t mask_tier_hi = 0;   // strong interior/edge
    uint64_t mask_tier_mid = 0;  // sweet-16 corners (c3,f3,c6,f6)
    uint64_t mask_tier_low = 0;  // center / good inner
    uint64_t mask_tier_bad = 0;  // bad 2nd ring (c2,d2,e2,f2,b3,g3,...)
    std::array<uint64_t, 4> parity_regions{};
    std::array<uint64_t, 4> wing_edges{};
    int n_wing_edges = 0;
    std::array<uint64_t, 64> adj_to_corner{};
    std::array<uint64_t, 64> diag_to_corner{};
    std::array<int32_t, 64> base_weight{};

    static Topology build(uint64_t blk) {
        Topology topo;
        topo.blocked = blk;
        uint64_t playable = ~blk;

        if (blk == 0ULL) topo.kind = BoardKind::STD_8X8;
        else if (blk == MASK_4HOLE) topo.kind = BoardKind::FOUR_HOLE;
        else if (blk == MASK_OCT12) topo.kind = BoardKind::OCTAGON_12;
        else if (blk == MASK_CROSS16) topo.kind = BoardKind::CROSS_16;
        else topo.kind = BoardKind::GENERIC;

        topo.parity_regions = {
            0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
            0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL
        };

        static constexpr int32_t std_w[64] = {
            125, -18,  16,   6,   6,  16, -18, 125,
            -18, -32,  -5,  -4,  -4,  -5, -32, -18,
             16,  -5,  10,   2,   2,  10,  -5,  16,
              6,  -4,   2,   1,   1,   2,  -4,   6,
              6,  -4,   2,   1,   1,   2,  -4,   6,
             16,  -5,  10,   2,   2,  10,  -5,  16,
            -18, -32,  -5,  -4,  -4,  -5, -32, -18,
            125, -18,  16,   6,   6,  16, -18, 125,
        };
        static constexpr int pairs[4][2] = {{0, 1}, {2, 3}, {4, 7}, {5, 6}};

        for (int sq = 0; sq < 64; ++sq) {
            uint64_t bit = 1ULL << sq;
            if (!(playable & bit)) continue;
            topo.base_weight[sq] = std_w[sq];

            bool is_anchor = true;
            int anchored_axes = 0;
            for (int p = 0; p < 4; ++p) {
                uint64_t n1 = shift_dir(bit, pairs[p][0]) & playable;
                uint64_t n2 = shift_dir(bit, pairs[p][1]) & playable;
                if (n1 != 0 && n2 != 0) is_anchor = false;
                if (n1 == 0 || n2 == 0) ++anchored_axes;
            }
            if (is_anchor) {
                topo.corners |= bit;
                topo.base_weight[sq] = 125;
                uint64_t neigh = 0;
                uint64_t diag = 0;
                for (int d = 0; d < 8; ++d) {
                    uint64_t nb = shift_dir(bit, d) & playable;
                    neigh |= nb;
                    if (d >= 4) diag |= nb;
                }
                topo.adj_to_corner[sq] = neigh;
                topo.diag_to_corner[sq] = diag;
            } else if (topo.kind == BoardKind::GENERIC) {
                if (anchored_axes >= 3) topo.base_weight[sq] += 14;
                else if (anchored_axes == 2) topo.base_weight[sq] += 6;
            }
        }

        if (topo.kind == BoardKind::STD_8X8) {
            topo.wing_edges = {
                0x00000000000000FFULL, 0xFF00000000000000ULL,
                0x0101010101010101ULL, 0x8080808080808080ULL
            };
            topo.n_wing_edges = 4;
            topo.mask_tier_mid = 0x0000240000240000ULL; // c3,f3,c6,f6 sweet-16 corners
            topo.mask_tier_low = 0x0000183C3C180000ULL; // inner sweet-16
            topo.mask_tier_bad = 0x003C424242423C00ULL; // 2nd ring (c2..f2, b3..b6, g3..g6, c7..f7)
        } else if (topo.kind == BoardKind::FOUR_HOLE) {
            // b2, g2, b7, g7 are wooden holes; c2/f2/b3/g3/b6/g6/c7/f7 sit next to holes (neutral, not bad!)
            static constexpr int hole_adj[8] = {10, 13, 17, 22, 41, 46, 50, 53};
            for (int sq : hole_adj) topo.base_weight[sq] = 0;
            topo.wing_edges = {
                0x00000000000000FFULL, 0xFF00000000000000ULL,
                0x0101010101010101ULL, 0x8080808080808080ULL
            };
            topo.n_wing_edges = 4;
            topo.mask_tier_mid = 0x0000240000240000ULL; // c3,f3,c6,f6
            topo.mask_tier_low = 0x0000183C3C180000ULL; // inner sweet-16
            topo.mask_tier_bad = 0x0018004242001800ULL; // d2,e2,b4,g4,b5,g5,d7,e7 (unshielded 2nd ring)
        } else if (topo.kind == BoardKind::OCTAGON_12) {
            topo.notch_sq = MASK_4HOLE;
            static constexpr int edge4_mid[8] = {3, 4, 24, 31, 32, 39, 59, 60};
            static constexpr int wing_inner[8] = {11, 12, 25, 30, 33, 38, 51, 52};
            static constexpr int wing_c[8] = {10, 13, 17, 22, 41, 46, 50, 53};
            for (int sq : edge4_mid) topo.base_weight[sq] = 4;
            for (int sq : wing_inner) topo.base_weight[sq] = 0;
            for (int sq : wing_c) topo.base_weight[sq] = -6;
            for (uint64_t nb = topo.notch_sq; nb; nb &= nb - 1) topo.base_weight[ctz64(nb)] = -8;
            topo.wing_edges = {
                0x000000000000003CULL, 0x3C00000000000000ULL,
                0x0000010101010000ULL, 0x0000808080800000ULL
            };
            topo.n_wing_edges = 4;
            topo.mask_tier_mid = 0x0000240000240000ULL;
            topo.mask_tier_low = 0x0000183C3C180000ULL;
            topo.mask_tier_bad = 0ULL; // corner-adjacent danger on Oct12 is strictly dynamic!
        } else if (topo.kind == BoardKind::CROSS_16) {
            static constexpr int arm_mid[8] = {3, 4, 24, 31, 32, 39, 59, 60};
            static constexpr int arm_gate[8] = {11, 12, 25, 30, 33, 38, 51, 52};
            static constexpr int arm_c[8] = {10, 13, 17, 22, 41, 46, 50, 53};
            for (int sq : arm_mid) topo.base_weight[sq] = 4;
            for (int sq : arm_gate) topo.base_weight[sq] = 2;
            for (int sq : arm_c) topo.base_weight[sq] = -6;
            topo.wing_edges = {
                0x000000000000003CULL, 0x3C00000000000000ULL,
                0x0000010101010000ULL, 0x0000808080800000ULL
            };
            topo.n_wing_edges = 4;
            topo.parity_regions = {
                0x0000000000003C3CULL, 0x3C3C000000000000ULL,
                0x0000030303030000ULL, 0x0000C0C0C0C00000ULL
            };
            topo.mask_tier_mid = 0x0000240000240000ULL;
            topo.mask_tier_low = 0x0000183C3C180000ULL;
            topo.mask_tier_bad = 0ULL; // corner-adjacent danger on Cross16 is strictly dynamic!
        } else {
            for (int sq = 0; sq < 64; ++sq) {
                uint64_t bit = 1ULL << sq;
                if (!(playable & bit) || (topo.corners & bit)) continue;
                int32_t w = topo.base_weight[sq];
                if (w >= 14) topo.mask_tier_hi |= bit;
                else if (w >= 6) topo.mask_tier_mid |= bit;
                else if (w >= 2) topo.mask_tier_low |= bit;
                else if (w <= -4) topo.mask_tier_bad |= bit;
            }
        }
        return topo;
    }
};

// Precomputed L1-cache Edge Pattern Tables:
// - EDGE8[6561]: exact strategic score for every 8-cell edge (8x8 & 4-Hole) — catches wedges, unbalanced edges,
//   anchored C-squares, A-square battles, and 1-hole traps in O(1)!
// - EDGE4[81]: exact strategic score for every 4-cell outer wing (Octagon-12 & Cross-16)!
struct PatternTables {
    int16_t edge8[6561]{};
    int16_t edge4[81]{};
    uint16_t pow3_8[256]{}; // maps 8-bit mask -> base-3 value (bit i -> 3^i)

    PatternTables() {
        static constexpr int p3[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
        for (int m = 0; m < 256; ++m) {
            uint16_t v = 0;
            for (int i = 0; i < 8; ++i) if (m & (1 << i)) v += p3[i];
            pow3_8[m] = v;
        }

        // Build EDGE8[6561]: state 0=empty, 1=me (+1), 2=opp (-1)
        // Strictly antisymmetric: score(swap me<->opp) == -score!
        for (int idx = 0; idx < 6561; ++idx) {
            int s[8];
            int tmp = idx;
            for (int i = 0; i < 8; ++i) {
                int d = tmp % 3;
                s[i] = (d == 1) ? 1 : (d == 2 ? -1 : 0);
                tmp /= 3;
            }
            int sc = 0;
            // 1. Corner ownership + anchored C/A extensions
            if (s[0] != 0) {
                int c = s[0];
                sc += c * 32; // extra edge-cohesion value beyond global corner weight
                for (int i = 1; i < 7 && s[i] == c; ++i) sc += c * 14;
            } else {
                // Corner 0 is empty: C-square s[1] danger depends heavily on A-square s[2] & edge balance!
                if (s[1] != 0) {
                    int c = s[1];
                    if (s[2] == -c) sc -= c * 52;      // Opponent sits on A-square -> immediate wedge/corner giveaway!
                    else if (s[2] == 0) sc -= c * 36;  // Lone C-square next to empty corner
                    else sc -= c * 16;                 // C+A pair (still risky if unbalanced!)
                }
            }
            if (s[7] != 0) {
                int c = s[7];
                sc += c * 32;
                for (int i = 6; i > 0 && s[i] == c; --i) sc += c * 14;
            } else {
                if (s[6] != 0) {
                    int c = s[6];
                    if (s[5] == -c) sc -= c * 52;
                    else if (s[5] == 0) sc -= c * 36;
                    else sc -= c * 16;
                }
            }

            // 2. A-square (s[2], s[5]) and B-square (s[3], s[4]) value
            sc += (s[2] + s[5]) * 12 + (s[3] + s[4]) * 6;

            // 3. Unbalanced edge trap: . X X X X X . . (5-disc unbalanced strip -> classic Stoner/wedge target!)
            if (s[0] == 0 && s[7] == 0) {
                int c1 = s[1], c6 = s[6];
                if (c1 != 0 && c6 == 0 && s[2] == c1 && s[3] == c1 && s[4] == c1 && s[5] == c1) sc -= c1 * 48;
                if (c6 != 0 && c1 == 0 && s[5] == c6 && s[4] == c6 && s[3] == c6 && s[2] == c6) sc -= c6 * 48;
                // Balanced 6-disc block (. X X X X X X .) is STRONG!
                if (c1 != 0 && c1 == c6 && s[2] == c1 && s[3] == c1 && s[4] == c1 && s[5] == c1) sc += c1 * 55;
            }

            // 4. Wedge detection: opponent disc sandwiched between two friendly discs with empty adjacent!
            for (int i = 1; i <= 6; ++i) {
                if (s[i] != 0 && s[i - 1] == -s[i] && s[i + 1] == -s[i]) {
                    // Pure wedge s[i] inside opponent edge! Strong for s[i] if corners still open
                    if (s[0] == 0 || s[7] == 0) sc += s[i] * 26;
                }
            }

            // 5. Full-edge control
            if (s[0] != 0 && s[0] == s[1] && s[0] == s[2] && s[0] == s[3] &&
                s[0] == s[4] && s[0] == s[5] && s[0] == s[6] && s[0] == s[7]) {
                sc += s[0] * 45;
            }
            edge8[idx] = static_cast<int16_t>(sc);
        }

        // Build EDGE4[81] for 4-square outer wings (Octagon-12 & Cross-16: c1-d1-e1-f1 etc.)
        for (int idx = 0; idx < 81; ++idx) {
            int s[4];
            int tmp = idx;
            for (int i = 0; i < 4; ++i) {
                int d = tmp % 3;
                s[i] = (d == 1) ? 1 : (d == 2 ? -1 : 0);
                tmp /= 3;
            }
            int sc = 0;
            // Corner extensions on 4-square wing
            if (s[0] != 0) {
                sc += s[0] * 26;
                if (s[1] == s[0]) { sc += s[0] * 20; if (s[2] == s[0]) sc += s[0] * 18; }
            }
            if (s[3] != 0) {
                sc += s[3] * 26;
                if (s[2] == s[3]) { sc += s[3] * 20; if (s[1] == s[3]) sc += s[3] * 18; }
            }
            // Both corners empty on 4-square wing:
            //   . X . . (lone mid) -> gives away corner s[0] or s[3] (-44!)
            //   . X O . (mixed mids) -> tempo battle (-8)
            //   . X X . (balanced center pair) -> solid (-10 only, NOT -96!)
            if (s[0] == 0 && s[3] == 0) {
                if (s[1] != 0 && s[2] == 0) sc -= s[1] * 44;
                else if (s[2] != 0 && s[1] == 0) sc -= s[2] * 44;
                else if (s[1] != 0 && s[1] == s[2]) sc -= s[1] * 10;
            } else if (s[0] == 0 && s[3] != 0) {
                // Only left corner empty: owning s[1] when s[2] is opponent gives away s[0]!
                if (s[1] != 0 && s[2] == -s[1]) sc -= s[1] * 42;
                else if (s[1] != 0 && s[1] != s[3]) sc -= s[1] * 28;
            } else if (s[3] == 0 && s[0] != 0) {
                if (s[2] != 0 && s[1] == -s[2]) sc -= s[2] * 42;
                else if (s[2] != 0 && s[2] != s[0]) sc -= s[2] * 28;
            }
            // Full 4-square wing lock
            if (s[0] != 0 && s[0] == s[1] && s[0] == s[2] && s[0] == s[3]) {
                sc += s[0] * 45;
            }
            edge4[idx] = static_cast<int16_t>(sc);
        }
    }

    inline int32_t eval_edge8(uint8_t me_bits, uint8_t opp_bits) const {
        return edge8[pow3_8[me_bits] + 2 * pow3_8[opp_bits]];
    }
    inline int32_t eval_edge4(uint8_t me4, uint8_t opp4) const {
        return edge4[pow3_8[me4 & 0xF] + 2 * pow3_8[opp4 & 0xF]];
    }
};

static const PatternTables g_pat;

// Fast bit-gather helpers for column A (file 0) and column H (file 7) using magic multiply (2 CPU ops!)
static inline uint8_t gather_col_a(uint64_t bb) {
    return static_cast<uint8_t>(((bb & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
}
static inline uint8_t gather_col_h(uint64_t bb) {
    return static_cast<uint8_t>((((bb >> 7) & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
}

static inline uint64_t stable_discs(uint64_t discs, uint64_t blocked) {
    uint64_t stable = 0;
    for (int i = 0; i < 16; ++i) {
        uint64_t wall = stable | blocked;
        uint64_t ew = ((wall & NOT_A) >> 1) | ~NOT_H | ((wall & NOT_H) << 1) | ~NOT_A;
        uint64_t sn = (wall >> 8) | 0xFF00000000000000ULL | (wall << 8) | 0x00000000000000FFULL;
        uint64_t senw = ((wall & NOT_A) >> 9) | ~NOT_H | 0xFF00000000000000ULL |
                        ((wall & NOT_H) << 9) | ~NOT_A | 0x00000000000000FFULL;
        uint64_t swne = ((wall & NOT_H) >> 7) | ~NOT_A | 0xFF00000000000000ULL |
                        ((wall & NOT_A) << 7) | ~NOT_H | 0x00000000000000FFULL;
        uint64_t next = discs & ew & sn & senw & swne;
        if (next == stable) break;
        stable = next;
    }
    return stable;
}

// Full-Segment + Wall/Corner Exact Stability Proof:
// A disc is permanently unflippable along an axis iff EITHER an adjacent cell on that axis
// is already wall/blocked/same-color-stable OR its entire unblocked contiguous line segment
// along that axis contains ZERO empty squares (proven via branchless Kogge-Stone flood-fill).
static inline uint64_t stable_discs_exact(uint64_t discs, uint64_t occ, uint64_t blocked) {
    if (!discs) return 0ULL;
    const uint64_t p = ~blocked;
    const uint64_t e = ~(occ | blocked);

    // EW full segments: squares NOT reachable from any empty square along E/W inside playable `p`
    uint64_t r1 = e, m1 = p & NOT_A;
    r1 |= (r1 << 1) & m1; m1 &= (m1 << 1);
    r1 |= (r1 << 2) & m1; m1 &= (m1 << 2);
    r1 |= (r1 << 4) & m1;
    uint64_t r2 = e, m2 = p & NOT_H;
    r2 |= (r2 >> 1) & m2; m2 &= (m2 >> 1);
    r2 |= (r2 >> 2) & m2; m2 &= (m2 >> 2);
    r2 |= (r2 >> 4) & m2;
    const uint64_t full_ew = ~(r1 | r2);

    // NS full segments
    r1 = e; m1 = p;
    r1 |= (r1 << 8) & m1; m1 &= (m1 << 8);
    r1 |= (r1 << 16) & m1; m1 &= (m1 << 16);
    r1 |= (r1 << 32) & m1;
    r2 = e; m2 = p;
    r2 |= (r2 >> 8) & m2; m2 &= (m2 >> 8);
    r2 |= (r2 >> 16) & m2; m2 &= (m2 >> 16);
    r2 |= (r2 >> 32) & m2;
    const uint64_t full_sn = ~(r1 | r2);

    // NW-SE full segments (<<9 enters from sq-9 -> target not col A; >>9 enters from sq+9 -> target not col H)
    r1 = e; m1 = p & NOT_A;
    r1 |= (r1 << 9) & m1; m1 &= (m1 << 9);
    r1 |= (r1 << 18) & m1; m1 &= (m1 << 18);
    r1 |= (r1 << 36) & m1;
    r2 = e; m2 = p & NOT_H;
    r2 |= (r2 >> 9) & m2; m2 &= (m2 >> 9);
    r2 |= (r2 >> 18) & m2; m2 &= (m2 >> 18);
    r2 |= (r2 >> 36) & m2;
    const uint64_t full_senw = ~(r1 | r2);

    // NE-SW full segments (<<7 enters from sq-7 -> target not col H; >>7 enters from sq+7 -> target not col A)
    r1 = e; m1 = p & NOT_H;
    r1 |= (r1 << 7) & m1; m1 &= (m1 << 7);
    r1 |= (r1 << 14) & m1; m1 &= (m1 << 14);
    r1 |= (r1 << 28) & m1;
    r2 = e; m2 = p & NOT_A;
    r2 |= (r2 >> 7) & m2; m2 &= (m2 >> 7);
    r2 |= (r2 >> 14) & m2; m2 &= (m2 >> 14);
    r2 |= (r2 >> 28) & m2;
    const uint64_t full_swne = ~(r1 | r2);

    uint64_t stable = 0;
    for (int i = 0; i < 16; ++i) {
        uint64_t wall = stable | blocked;
        uint64_t ew = full_ew | ((wall & NOT_A) >> 1) | ~NOT_H | ((wall & NOT_H) << 1) | ~NOT_A;
        uint64_t sn = full_sn | (wall >> 8) | 0xFF00000000000000ULL | (wall << 8) | 0x00000000000000FFULL;
        uint64_t senw = full_senw | ((wall & NOT_A) >> 9) | ~NOT_H | 0xFF00000000000000ULL |
                        ((wall & NOT_H) << 9) | ~NOT_A | 0x00000000000000FFULL;
        uint64_t swne = full_swne | ((wall & NOT_H) >> 7) | ~NOT_A | 0xFF00000000000000ULL |
                        ((wall & NOT_A) << 7) | ~NOT_H | 0x00000000000000FFULL;
        uint64_t next = discs & ew & sn & senw & swne;
        if (next == stable) break;
        stable = next;
    }
    return stable;
}

// Calibrated Per-Board x Stage Multi-ProbCut (MPC) Default Tables (b=0 by antisymmetry)
// [board: 0=4-Hole, 1=Octagon-12, 2=Cross-16][stage: 0..3][pair: 0:(4->1),1:(5->1),2:(6->2),3:(7->3),4:(8->4),5:(9->3 & d->d-6)]
static constexpr int16_t MPC_A_X256[3][4][6] = {
    { {225, 216, 239, 242, 237, 238}, {247, 249, 258, 261, 265, 271}, {256, 259, 262, 263, 267, 270}, {270, 273, 265, 267, 268, 276} },
    { {235, 236, 265, 265, 265, 254}, {236, 240, 253, 257, 255, 257}, {259, 262, 266, 268, 264, 269}, {256, 256, 258, 257, 256, 260} },
    { {238, 246, 271, 264, 257, 257}, {247, 251, 263, 264, 264, 272}, {265, 269, 267, 269, 268, 275}, {264, 266, 264, 266, 265, 272} }
};
static constexpr int16_t MPC_SIGMA[3][4][6] = {
    { {41, 40, 32, 25, 23, 27}, {56, 57, 33, 32, 31, 43}, {86, 87, 44, 47, 43, 63}, {122, 127, 64, 69, 71, 94} },
    { {46, 45, 32, 29, 27, 32}, {59, 59, 33, 33, 30, 41}, {68, 68, 35, 34, 32, 44}, {73, 73, 34, 37, 32, 46} },
    { {37, 38, 22, 20, 19, 23}, {48, 49, 25, 24, 24, 32}, {59, 62, 32, 33, 29, 40}, {65, 68, 33, 36, 32, 47} }
};
static constexpr int32_t MPC_Z_X100[3] = {240, 210, 240};

// Calibrated OTHE v5 Gen-2 Soup Champion defaults (auto-overridden by models/mpc_v5.cfg when present)
static constexpr int16_t MPC_A_V5_X256[3][4][6] = {
    { {216, 215, 242, 242, 249, 244}, {219, 219, 256, 258, 258, 258}, {251, 255, 264, 265, 267, 274}, {271, 275, 267, 268, 268, 275} },
    { {250, 253, 256, 264, 259, 266}, {255, 257, 259, 261, 260, 262}, {259, 263, 264, 266, 264, 267}, {259, 260, 259, 260, 259, 263} },
    { {231, 235, 257, 255, 264, 255}, {262, 264, 261, 261, 261, 263}, {263, 267, 263, 265, 266, 270}, {256, 257, 255, 256, 260, 262} }
};
static constexpr int16_t MPC_SIGMA_V5[3][4][6] = {
    { {43, 42, 28, 25, 23, 29}, {61, 61, 32, 30, 30, 41}, {92, 94, 46, 46, 42, 63}, {112, 116, 58, 61, 58, 84} },
    { {40, 42, 28, 25, 23, 29}, {46, 46, 22, 24, 23, 30}, {57, 59, 26, 28, 28, 37}, {63, 63, 31, 30, 28, 40} },
    { {20, 21, 18, 18, 16, 20}, {39, 40, 21, 21, 22, 27}, {45, 48, 28, 26, 24, 32}, {51, 53, 25, 26, 26, 36} }
};
static constexpr int32_t MPC_Z_V5_X100[3] = {240, 240, 240};

struct MpcProfile {
    int16_t a[3][4][6]{};
    int16_t sigma[3][4][6]{};
    int32_t z[3] = {240, 240, 240};
    bool valid = false;

    static MpcProfile defaults(bool v5) {
        MpcProfile p;
        for (int b = 0; b < 3; ++b) {
            p.z[b] = v5 ? MPC_Z_V5_X100[b] : MPC_Z_X100[b];
            for (int s = 0; s < 4; ++s)
                for (int k = 0; k < 6; ++k) {
                    p.a[b][s][k] = v5 ? MPC_A_V5_X256[b][s][k] : MPC_A_X256[b][s][k];
                    p.sigma[b][s][k] = v5 ? MPC_SIGMA_V5[b][s][k] : MPC_SIGMA[b][s][k];
                }
        }
        p.valid = true;
        return p;
    }

    bool load_file(const char* path) {
        FILE* f = std::fopen(path, "r");
        if (!f) return false;
        MpcProfile tmp = defaults(true);
        char line[256];
        int got_a = 0, got_s = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            if (line[0] == 'Z' && (line[1] == ' ' || line[1] == '\t')) {
                int z0, z1, z2;
                if (std::sscanf(line + 1, "%d %d %d", &z0, &z1, &z2) == 3) {
                    tmp.z[0] = std::clamp(z0, 100, 400);
                    tmp.z[1] = std::clamp(z1, 100, 400);
                    tmp.z[2] = std::clamp(z2, 100, 400);
                }
            } else if ((line[0] == 'A' || line[0] == 'S') && (line[1] == ' ' || line[1] == '\t')) {
                int b, st, v[6];
                if (std::sscanf(line + 1, "%d %d %d %d %d %d %d %d",
                                &b, &st, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 8 &&
                    b >= 0 && b < 3 && st >= 0 && st < 4) {
                    for (int k = 0; k < 6; ++k) {
                        if (line[0] == 'A') tmp.a[b][st][k] = static_cast<int16_t>(std::clamp(v[k], 128, 384));
                        else tmp.sigma[b][st][k] = static_cast<int16_t>(std::clamp(v[k], 5, 400));
                    }
                    if (line[0] == 'A') ++got_a; else ++got_s;
                }
            }
        }
        std::fclose(f);
        if (got_a < 12 || got_s < 12) return false;
        *this = tmp;
        valid = true;
        return true;
    }

    bool save_file(const char* path) const {
        FILE* f = std::fopen(path, "w");
        if (!f) return false;
        std::fprintf(f, "# Runtime Multi-ProbCut Profile (auto-generated by 05_calibrate_mpc_v4 & 05_ab_mpc_v4)\n");
        std::fprintf(f, "MPC_V5\n");
        std::fprintf(f, "Z %d %d %d\n", z[0], z[1], z[2]);
        for (int b = 0; b < 3; ++b)
            for (int s = 0; s < 4; ++s)
                std::fprintf(f, "A %d %d %d %d %d %d %d %d\n", b, s,
                             a[b][s][0], a[b][s][1], a[b][s][2], a[b][s][3], a[b][s][4], a[b][s][5]);
        for (int b = 0; b < 3; ++b)
            for (int s = 0; s < 4; ++s)
                std::fprintf(f, "S %d %d %d %d %d %d %d %d\n", b, s,
                             sigma[b][s][0], sigma[b][s][1], sigma[b][s][2], sigma[b][s][3], sigma[b][s][4], sigma[b][s][5]);
        std::fclose(f);
        return true;
    }
};

// Trained Board-Specific N-Tuple Pattern Evaluator (4-Hole, Octagon-12, Cross-16)
// Supports OTHE v3 (8x 8-sq), OTHE v4 (8x 8/10-sq x 12ph), and OTHE v5 (up to 16 patterns x 32ph + smooth phase lerp).
// Accelerated on x86_64 BMI2 via _pext_u64 + L1d-resident 5+5 bit LUT (100% bit-exact vs scalar gather!).
struct TrainedBoardEval {
    static constexpr int MAX_PHASES = 32;
    static constexpr int N_PHASES = 6; // legacy default; runtime uses dynamic n_phases
    static constexpr int N_PATS = 8;   // legacy default; runtime uses dynamic n_pats
    static constexpr int MAX_PATS = 16;
    static constexpr int MAX_PAT_LEN = 10;
    uint64_t blocked = 0;
    int max_empties = 56;
    int n_phases = 6;
    int n_pats = 8;
    uint8_t model_version = 4;
    bool smooth_phases = false;
    uint8_t pat_len[MAX_PATS]{};
    uint8_t n_syms[MAX_PATS]{};
    uint8_t sq[MAX_PATS][8][MAX_PAT_LEN]{};
    uint32_t pat_off[MAX_PATS]{};
    uint64_t pat_mask[MAX_PATS][8]{};
    uint16_t pext_lo[MAX_PATS][8][32]{};
    uint16_t pext_hi[MAX_PATS][8][32]{};
    uint8_t pext_ok[MAX_PATS][8]{};
    struct alignas(16) FlatOcc {
        uint64_t mask;
        uint32_t off;
        uint32_t _pad;
        uint16_t lo[32];
        uint16_t hi[32];
    };

    uint32_t phase_stride = 0;
    int16_t scalars[MAX_PHASES][7]{}; // mob, pot, front, parity, cmob, pass, bias (in 1/16 disc units)
    int16_t mpc_a[4][6]{};            // runtime-configurable per-board MPC slope (x256)
    int16_t mpc_sigma[4][6]{};        // runtime-configurable per-board MPC sigma
    int32_t mpc_z = 240;              // runtime-configurable per-board MPC z (x100)
    std::vector<int16_t> w;           // [n_phases * phase_stride]
    std::vector<uint32_t> w_pairs;    // legacy fallback if !flat_ready
    // Stabilizer-folded, L2-compressed flat tables (100.000% bit-exact vs scalar gather!)
    FlatOcc flat_i8[MAX_PATS * 8]{};
    FlatOcc flat_i16[MAX_PATS * 8]{};
    int n_i8_m1 = 0, n_i8_m2 = 0, n_i8_tot = 0; // contiguous ranges: [0,m1) x1, [m1,m2) x2, [m2,tot) x4
    int n_i16_tot = 0;                          // always x1 (multiplicity folded directly into i16)
    uint32_t i8_stride = 0, i16_stride = 0;
    uint16_t emp_pos_x256[65]{};
    std::vector<int8_t> w_i8;
    std::vector<int16_t> w_i16;
    std::vector<uint16_t> w_pairs_i8;           // packed {lo8=w[ph], hi8=w[ph+1]} -> 768 KB/phase (L2-resident!)
    std::vector<uint32_t> w_pairs_i16;          // packed {lo16=w[ph], hi16=w[ph+1]} for patterns with |w| > 127
    bool flat_ready = false;
    bool loaded = false;

    void apply_mpc_profile(const MpcProfile& mp) {
        int bi = (blocked == MASK_4HOLE) ? 0 : (blocked == MASK_OCT12 ? 1 : (blocked == MASK_CROSS16 ? 2 : -1));
        if (bi < 0) return;
        mpc_z = mp.z[bi];
        for (int s = 0; s < 4; ++s)
            for (int k = 0; k < 6; ++k) {
                mpc_a[s][k] = mp.a[bi][s][k];
                mpc_sigma[s][k] = mp.sigma[bi][s][k];
            }
    }

    void build_pext_luts() {
        static constexpr uint16_t P3[10] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683};
        for (int e = 0; e <= 64; ++e) {
            int played = std::clamp(max_empties - e, 0, max_empties);
            emp_pos_x256[e] = static_cast<uint16_t>((played * (n_phases - 1) * 256) / std::max(1, max_empties));
        }
        bool all_pext = (n_pats > 0 && n_phases > 0 && w.size() == static_cast<size_t>(n_phases) * phase_stride);
        for (int p = 0; p < n_pats; ++p) {
            int len = pat_len[p];
            int ns = n_syms[p];
            for (int si = 0; si < ns; ++si) {
                uint64_t mask = 0;
                bool ok = (len == 8 || len == 10);
                for (int k = 0; k < len; ++k) {
                    if (sq[p][si][k] >= 64) { ok = false; break; }
                    mask |= (1ULL << sq[p][si][k]);
                }
                if (!ok || popcnt64(mask) != len) {
                    pat_mask[p][si] = 0;
                    pext_ok[p][si] = 0;
                    all_pext = false;
                    continue;
                }
                pat_mask[p][si] = mask;
                pext_ok[p][si] = 1;
                uint16_t bit_w[10]{};
                int b = 0;
                for (uint64_t m = mask; m; m &= m - 1, ++b) {
                    int s_bit = ctz64(m);
                    for (int k = 0; k < len; ++k) {
                        if (sq[p][si][k] == s_bit) { bit_w[b] = P3[k]; break; }
                    }
                }
                for (int x = 0; x < 32; ++x) {
                    uint16_t vlo = 0, vhi = 0;
                    for (int j = 0; j < 5; ++j) {
                        if (x & (1 << j)) {
                            vlo += bit_w[j];
                            if ((5 + j) < len) vhi += bit_w[5 + j];
                        }
                    }
                    pext_lo[p][si][x] = vlo;
                    pext_hi[p][si][x] = vhi;
                }
            }
        }

        // Build stabilizer-folded & L2-compressed i8/i16 flat tables (100.000% bit-exact!)
        w_pairs.clear();
        w_i8.clear(); w_i16.clear();
        w_pairs_i8.clear(); w_pairs_i16.clear();
        n_i8_m1 = n_i8_m2 = n_i8_tot = n_i16_tot = 0;
        i8_stride = i16_stride = 0;
        flat_ready = false;

        if (all_pext) {
            struct PatPlan {
                bool use_i8 = false;
                int occ_mult = 1; // 1, 2, or 4 (for i16 always 1, folded into weights)
                uint32_t new_off = 0;
                uint32_t nst = 0;
                std::vector<int> rep_sis;
                std::vector<int16_t> folded_w; // [n_phases * nst], exact integer values per state
            };
            std::vector<PatPlan> plans(n_pats);
            for (int p = 0; p < n_pats; ++p) {
                auto& pl = plans[p];
                int len = pat_len[p], ns = n_syms[p];
                uint32_t nst = (len == 10) ? 59049u : 6561u;
                uint32_t off = pat_off[p];
                pl.nst = nst;

                // Group occurrences of pattern p by identical 64-bit mask
                std::vector<std::vector<int>> groups;
                for (int si = 0; si < ns; ++si) {
                    uint64_t mk = pat_mask[p][si];
                    int found = -1;
                    for (int gi = 0; gi < static_cast<int>(groups.size()); ++gi) {
                        if (pat_mask[p][groups[gi][0]] == mk) { found = gi; break; }
                    }
                    if (found >= 0) groups[found].push_back(si);
                    else groups.push_back({si});
                }

                // Check uniform stabilizer permutation group across all unique masks
                using Perm = std::array<uint8_t, MAX_PAT_LEN>;
                std::vector<Perm> ref_perms;
                bool uniform_stab = true;
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    int base = groups[gi][0];
                    std::vector<Perm> gp;
                    for (int s : groups[gi]) {
                        Perm pr{};
                        for (int k = 0; k < len; ++k) {
                            uint8_t target = sq[p][s][k];
                            uint8_t idx_in_base = 255;
                            for (int j = 0; j < len; ++j) {
                                if (sq[p][base][j] == target) { idx_in_base = static_cast<uint8_t>(j); break; }
                            }
                            if (idx_in_base == 255) { uniform_stab = false; break; }
                            pr[k] = idx_in_base;
                        }
                        if (!uniform_stab) break;
                        gp.push_back(pr);
                    }
                    if (!uniform_stab) break;
                    std::sort(gp.begin(), gp.end());
                    if (gi == 0) ref_perms = std::move(gp);
                    else if (gp != ref_perms) { uniform_stab = false; break; }
                }

                int mult = uniform_stab ? static_cast<int>(ref_perms.size()) : 1;
                bool can_fold = uniform_stab && (mult > 1) && (groups.size() < static_cast<size_t>(ns));

                // Precompute state index maps for non-identity permutations if folding
                std::vector<std::vector<uint32_t>> pmaps;
                bool exact_aut_eq = false;
                if (can_fold) {
                    Perm id_perm{};
                    for (int k = 0; k < len; ++k) id_perm[k] = static_cast<uint8_t>(k);
                    for (const auto& pr : ref_perms) {
                        if (pr == id_perm) continue;
                        std::vector<uint32_t> mp(nst);
                        for (uint32_t st = 0; st < nst; ++st) {
                            uint32_t t = st, digs[MAX_PAT_LEN];
                            for (int k = 0; k < len; ++k) { digs[k] = t % 3u; t /= 3u; }
                            uint32_t mst = 0;
                            for (int k = 0; k < len; ++k) mst += digs[pr[k]] * P3[k];
                            mp[st] = mst;
                        }
                        pmaps.push_back(std::move(mp));
                    }
                    // Verify if w[ph][off + st] == w[ph][off + mp[st]] across ALL phases & states!
                    exact_aut_eq = (mult == 2 || mult == 4);
                    for (int ph = 0; ph < n_phases && exact_aut_eq; ++ph) {
                        const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                        for (const auto& mp : pmaps) {
                            for (uint32_t st = 0; st < nst; ++st) {
                                if (wp[st] != wp[mp[st]]) { exact_aut_eq = false; break; }
                            }
                            if (!exact_aut_eq) break;
                        }
                    }
                }

                pl.folded_w.resize(static_cast<size_t>(n_phases) * nst);
                if (can_fold && exact_aut_eq) {
                    int max_abs = 0;
                    for (int ph = 0; ph < n_phases; ++ph) {
                        const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                        for (uint32_t st = 0; st < nst; ++st) {
                            int v = wp[st];
                            if (v < 0) v = -v;
                            if (v > max_abs) max_abs = v;
                        }
                    }
                    for (const auto& g : groups) pl.rep_sis.push_back(g[0]);
                    if (max_abs <= 127) {
                        pl.use_i8 = true;
                        pl.occ_mult = mult;
                        for (int ph = 0; ph < n_phases; ++ph) {
                            const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                            std::memcpy(pl.folded_w.data() + static_cast<size_t>(ph) * nst, wp, nst * sizeof(int16_t));
                        }
                    } else if (max_abs * mult <= 32767) {
                        pl.use_i8 = false;
                        pl.occ_mult = 1; // fold multiplicity directly into i16!
                        for (int ph = 0; ph < n_phases; ++ph) {
                            const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                            int16_t* dst = pl.folded_w.data() + static_cast<size_t>(ph) * nst;
                            for (uint32_t st = 0; st < nst; ++st) dst[st] = static_cast<int16_t>(wp[st] * mult);
                        }
                    } else {
                        can_fold = false;
                    }
                } else if (can_fold) {
                    // Sum across permutations (still 100% exact even when weights aren't identical!)
                    int max_abs = 0;
                    for (int ph = 0; ph < n_phases; ++ph) {
                        const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                        int16_t* dst = pl.folded_w.data() + static_cast<size_t>(ph) * nst;
                        for (uint32_t st = 0; st < nst; ++st) {
                            int32_t s32 = wp[st];
                            for (const auto& mp : pmaps) s32 += wp[mp[st]];
                            int a = s32 < 0 ? -s32 : s32;
                            if (a > max_abs) max_abs = a;
                            dst[st] = static_cast<int16_t>(std::clamp<int32_t>(s32, -32767, 32767));
                        }
                    }
                    if (max_abs <= 32767) {
                        for (const auto& g : groups) pl.rep_sis.push_back(g[0]);
                        pl.use_i8 = (max_abs <= 127);
                        pl.occ_mult = 1;
                    } else {
                        can_fold = false;
                    }
                }

                if (!can_fold) {
                    pl.rep_sis.clear();
                    for (int si = 0; si < ns; ++si) pl.rep_sis.push_back(si);
                    int max_abs = 0;
                    for (int ph = 0; ph < n_phases; ++ph) {
                        const int16_t* wp = w.data() + static_cast<size_t>(ph) * phase_stride + off;
                        int16_t* dst = pl.folded_w.data() + static_cast<size_t>(ph) * nst;
                        for (uint32_t st = 0; st < nst; ++st) {
                            int v = wp[st];
                            dst[st] = static_cast<int16_t>(v);
                            if (v < 0) v = -v;
                            if (v > max_abs) max_abs = v;
                        }
                    }
                    pl.use_i8 = (max_abs <= 127);
                    pl.occ_mult = 1;
                }

                if (pl.use_i8) { pl.new_off = i8_stride; i8_stride += nst; }
                else           { pl.new_off = i16_stride; i16_stride += nst; }
            }

            // Pack contiguous FlatOcc arrays sorted by multiplicity (m=1, m=2, m=4) for zero-branch loops!
            auto make_occ = [&](int p, int si, uint32_t new_off) -> FlatOcc {
                FlatOcc o{};
                o.mask = pat_mask[p][si];
                o.off  = new_off;
                std::memcpy(o.lo, pext_lo[p][si], sizeof(o.lo));
                std::memcpy(o.hi, pext_hi[p][si], sizeof(o.hi));
                return o;
            };
            for (int target_m : {1, 2, 4}) {
                for (int p = 0; p < n_pats; ++p) {
                    if (plans[p].use_i8 && plans[p].occ_mult == target_m) {
                        for (int si : plans[p].rep_sis) flat_i8[n_i8_tot++] = make_occ(p, si, plans[p].new_off);
                    }
                }
                if (target_m == 1) n_i8_m1 = n_i8_tot;
                else if (target_m == 2) n_i8_m2 = n_i8_tot;
            }
            for (int p = 0; p < n_pats; ++p) {
                if (!plans[p].use_i8) {
                    for (int si : plans[p].rep_sis) flat_i16[n_i16_tot++] = make_occ(p, si, plans[p].new_off);
                }
            }

            // Populate compact i8 & i16 weight arrays + interleaved phase pairs
            if (i8_stride > 0) {
                w_i8.resize(static_cast<size_t>(n_phases) * i8_stride);
                for (int p = 0; p < n_pats; ++p) {
                    if (!plans[p].use_i8) continue;
                    for (int ph = 0; ph < n_phases; ++ph) {
                        const int16_t* src = plans[p].folded_w.data() + static_cast<size_t>(ph) * plans[p].nst;
                        int8_t* dst = w_i8.data() + static_cast<size_t>(ph) * i8_stride + plans[p].new_off;
                        for (uint32_t st = 0; st < plans[p].nst; ++st) dst[st] = static_cast<int8_t>(src[st]);
                    }
                }
                if (smooth_phases && n_phases > 1) {
                    w_pairs_i8.resize(static_cast<size_t>(n_phases - 1) * i8_stride);
                    for (int ph = 0; ph < n_phases - 1; ++ph) {
                        const int8_t* w0 = w_i8.data() + static_cast<size_t>(ph) * i8_stride;
                        const int8_t* w1 = w_i8.data() + static_cast<size_t>(ph + 1) * i8_stride;
                        uint16_t* dst = w_pairs_i8.data() + static_cast<size_t>(ph) * i8_stride;
                        for (uint32_t j = 0; j < i8_stride; ++j) {
                            dst[j] = static_cast<uint16_t>(static_cast<uint8_t>(w0[j])) |
                                     (static_cast<uint16_t>(static_cast<uint8_t>(w1[j])) << 8);
                        }
                    }
                }
            }
            if (i16_stride > 0) {
                w_i16.resize(static_cast<size_t>(n_phases) * i16_stride);
                for (int p = 0; p < n_pats; ++p) {
                    if (plans[p].use_i8) continue;
                    for (int ph = 0; ph < n_phases; ++ph) {
                        const int16_t* src = plans[p].folded_w.data() + static_cast<size_t>(ph) * plans[p].nst;
                        int16_t* dst = w_i16.data() + static_cast<size_t>(ph) * i16_stride + plans[p].new_off;
                        std::memcpy(dst, src, plans[p].nst * sizeof(int16_t));
                    }
                }
                if (smooth_phases && n_phases > 1) {
                    w_pairs_i16.resize(static_cast<size_t>(n_phases - 1) * i16_stride);
                    for (int ph = 0; ph < n_phases - 1; ++ph) {
                        const int16_t* w0 = w_i16.data() + static_cast<size_t>(ph) * i16_stride;
                        const int16_t* w1 = w_i16.data() + static_cast<size_t>(ph + 1) * i16_stride;
                        uint32_t* dst = w_pairs_i16.data() + static_cast<size_t>(ph) * i16_stride;
                        for (uint32_t j = 0; j < i16_stride; ++j) {
                            dst[j] = static_cast<uint32_t>(static_cast<uint16_t>(w0[j])) |
                                     (static_cast<uint32_t>(static_cast<uint16_t>(w1[j])) << 16);
                        }
                    }
                }
            }
            flat_ready = true;
        } else if (smooth_phases && n_phases > 1 && w.size() == static_cast<size_t>(n_phases) * phase_stride) {
            w_pairs.resize(static_cast<size_t>(n_phases - 1) * phase_stride);
            for (int ph = 0; ph < n_phases - 1; ++ph) {
                const int16_t* w0 = w.data() + static_cast<size_t>(ph) * phase_stride;
                const int16_t* w1 = w.data() + static_cast<size_t>(ph + 1) * phase_stride;
                uint32_t* dst = w_pairs.data() + static_cast<size_t>(ph) * phase_stride;
                for (uint32_t j = 0; j < phase_stride; ++j) {
                    dst[j] = static_cast<uint32_t>(static_cast<uint16_t>(w0[j])) |
                             (static_cast<uint32_t>(static_cast<uint16_t>(w1[j])) << 16);
                }
            }
        }
    }

    inline int32_t eval_phase_scalar(uint64_t me, uint64_t opp, int ph,
                                     int32_t d_mob, int32_t d_pot, int32_t d_front,
                                     int32_t parity_sgn, int32_t d_cmob, int32_t pass_sgn) const {
        const int16_t* sc = scalars[ph];
        int32_t acc = d_mob * sc[0] + d_pot * sc[1] + d_front * sc[2] +
                      parity_sgn * sc[3] + d_cmob * sc[4] + pass_sgn * sc[5] + sc[6];
        const int16_t* pw_phase = w.data() + static_cast<size_t>(ph) * phase_stride;
        for (int p = 0; p < n_pats; ++p) {
            const int16_t* pw = pw_phase + pat_off[p];
            int ns = n_syms[p];
            int len = pat_len[p];
            for (int si = 0; si < ns; ++si) {
                const uint8_t* s = sq[p][si];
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
                acc += pw[idx];
            }
        }
        return acc;
    }

    inline int32_t eval_phase_fast(uint64_t me, uint64_t opp, int ph,
                                   int32_t d_mob, int32_t d_pot, int32_t d_front,
                                   int32_t parity_sgn, int32_t d_cmob, int32_t pass_sgn) const {
#if defined(__BMI2__)
        const int16_t* sc = scalars[ph];
        int32_t acc = d_mob * sc[0] + d_pot * sc[1] + d_front * sc[2] +
                      parity_sgn * sc[3] + d_cmob * sc[4] + pass_sgn * sc[5] + sc[6];
        if (flat_ready) {
            const int8_t* wp8 = i8_stride ? (w_i8.data() + static_cast<size_t>(ph) * i8_stride) : nullptr;
            int32_t s1 = 0, s2 = 0, s4 = 0;
            for (int k = 0; k < n_i8_m1; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                s1 += wp8[idx];
            }
            for (int k = n_i8_m1; k < n_i8_m2; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                s2 += wp8[idx];
            }
            for (int k = n_i8_m2; k < n_i8_tot; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                s4 += wp8[idx];
            }
            acc += s1 + (s2 << 1) + (s4 << 2);
            if (n_i16_tot > 0) {
                const int16_t* wp16 = w_i16.data() + static_cast<size_t>(ph) * i16_stride;
                for (int k = 0; k < n_i16_tot; ++k) {
                    const FlatOcc& o = flat_i16[k];
                    uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                    uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                    uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                                 + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                    acc += wp16[idx];
                }
            }
            return acc;
        }
        const int16_t* pw_phase = w.data() + static_cast<size_t>(ph) * phase_stride;
        for (int p = 0; p < n_pats; ++p) {
            const int16_t* pw = pw_phase + pat_off[p];
            int ns = n_syms[p];
            int len = pat_len[p];
            for (int si = 0; si < ns; ++si) {
                if (pext_ok[p][si]) {
                    uint64_t pm = pat_mask[p][si];
                    uint32_t mb = static_cast<uint32_t>(_pext_u64(me, pm));
                    uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, pm));
                    const uint16_t* lo = pext_lo[p][si];
                    const uint16_t* hi = pext_hi[p][si];
                    int idx = static_cast<int>(lo[mb & 31u] + hi[mb >> 5])
                            + (static_cast<int>(lo[ob & 31u] + hi[ob >> 5]) << 1);
                    acc += pw[idx];
                } else {
                    const uint8_t* s = sq[p][si];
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
                    acc += pw[idx];
                }
            }
        }
        return acc;
#else
        return eval_phase_scalar(me, opp, ph, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
#endif
    }

    inline void eval_phase_pair_fast(uint64_t me, uint64_t opp, int ph0, int ph1,
                                     int32_t d_mob, int32_t d_pot, int32_t d_front,
                                     int32_t parity_sgn, int32_t d_cmob, int32_t pass_sgn,
                                     int32_t& acc0, int32_t& acc1) const {
        const int16_t* sc0 = scalars[ph0];
        const int16_t* sc1 = scalars[ph1];
        acc0 = d_mob * sc0[0] + d_pot * sc0[1] + d_front * sc0[2] +
               parity_sgn * sc0[3] + d_cmob * sc0[4] + pass_sgn * sc0[5] + sc0[6];
        acc1 = d_mob * sc1[0] + d_pot * sc1[1] + d_front * sc1[2] +
               parity_sgn * sc1[3] + d_cmob * sc1[4] + pass_sgn * sc1[5] + sc1[6];
#if defined(__BMI2__)
        if (flat_ready && ph1 == ph0 + 1 && (!w_pairs_i8.empty() || !w_pairs_i16.empty())) {
            const uint16_t* wp8 = i8_stride ? (w_pairs_i8.data() + static_cast<size_t>(ph0) * i8_stride) : nullptr;
            const uint32_t* wp16 = i16_stride ? (w_pairs_i16.data() + static_cast<size_t>(ph0) * i16_stride) : nullptr;
            // Single-pass direct flat BMI2 PEXT over stabilizer-folded L2-resident i8/i16 pairs!
            int32_t s1_0 = 0, s1_1 = 0, s2_0 = 0, s2_1 = 0, s4_0 = 0, s4_1 = 0;
            for (int k = 0; k < n_i8_m1; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                uint16_t pv = wp8[idx];
                s1_0 += static_cast<int8_t>(static_cast<uint8_t>(pv));
                s1_1 += static_cast<int8_t>(static_cast<uint8_t>(pv >> 8));
            }
            for (int k = n_i8_m1; k < n_i8_m2; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                uint16_t pv = wp8[idx];
                s2_0 += static_cast<int8_t>(static_cast<uint8_t>(pv));
                s2_1 += static_cast<int8_t>(static_cast<uint8_t>(pv >> 8));
            }
            for (int k = n_i8_m2; k < n_i8_tot; ++k) {
                const FlatOcc& o = flat_i8[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                uint16_t pv = wp8[idx];
                s4_0 += static_cast<int8_t>(static_cast<uint8_t>(pv));
                s4_1 += static_cast<int8_t>(static_cast<uint8_t>(pv >> 8));
            }
            acc0 += s1_0 + (s2_0 << 1) + (s4_0 << 2);
            acc1 += s1_1 + (s2_1 << 1) + (s4_1 << 2);
            for (int k = 0; k < n_i16_tot; ++k) {
                const FlatOcc& o = flat_i16[k];
                uint32_t mb = static_cast<uint32_t>(_pext_u64(me, o.mask));
                uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, o.mask));
                uint32_t idx = o.off + static_cast<uint32_t>(o.lo[mb & 31u] + o.hi[mb >> 5])
                             + (static_cast<uint32_t>(o.lo[ob & 31u] + o.hi[ob >> 5]) << 1);
                uint32_t pv = wp16[idx];
                acc0 += static_cast<int16_t>(static_cast<uint16_t>(pv));
                acc1 += static_cast<int16_t>(static_cast<uint16_t>(pv >> 16));
            }
            return;
        }
#endif
        const bool use_packed = (!w_pairs.empty() && ph1 == ph0 + 1);
        const uint32_t* wp_ph = use_packed ? (w_pairs.data() + static_cast<size_t>(ph0) * phase_stride) : nullptr;
        const int16_t* pw_ph0 = use_packed ? nullptr : (w.data() + static_cast<size_t>(ph0) * phase_stride);
        const int16_t* pw_ph1 = use_packed ? nullptr : (w.data() + static_cast<size_t>(ph1) * phase_stride);
        for (int p = 0; p < n_pats; ++p) {
            const uint32_t* wp = use_packed ? (wp_ph + pat_off[p]) : nullptr;
            const int16_t* pw0 = use_packed ? nullptr : (pw_ph0 + pat_off[p]);
            const int16_t* pw1 = use_packed ? nullptr : (pw_ph1 + pat_off[p]);
            int ns = n_syms[p];
            int len = pat_len[p];
            for (int si = 0; si < ns; ++si) {
                int idx;
#if defined(__BMI2__)
                if (pext_ok[p][si]) {
                    uint64_t pm = pat_mask[p][si];
                    uint32_t mb = static_cast<uint32_t>(_pext_u64(me, pm));
                    uint32_t ob = static_cast<uint32_t>(_pext_u64(opp, pm));
                    const uint16_t* lo = pext_lo[p][si];
                    const uint16_t* hi = pext_hi[p][si];
                    idx = static_cast<int>(lo[mb & 31u] + hi[mb >> 5])
                        + (static_cast<int>(lo[ob & 31u] + hi[ob >> 5]) << 1);
                } else
#endif
                {
                    const uint8_t* s = sq[p][si];
                    idx = static_cast<int>(((me >> s[0]) & 1ULL) + (((opp >> s[0]) & 1ULL) << 1))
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
                }
                if (use_packed) {
                    uint32_t pv = wp[idx];
                    acc0 += static_cast<int16_t>(pv & 0xFFFFu);
                    acc1 += static_cast<int16_t>(pv >> 16);
                } else {
                    acc0 += pw0[idx];
                    acc1 += pw1[idx];
                }
            }
        }
    }

    inline int32_t eval_discs_x16_scalar(uint64_t me, uint64_t opp, uint64_t my_moves, uint64_t op_moves,
                                         const Topology& topo, uint64_t empty, int32_t empties) const {
        int32_t mm = popcnt64(my_moves), om = popcnt64(op_moves);
        uint64_t adj_e = dilate_8(empty);
        uint64_t adj_o = dilate_8(opp);
        uint64_t adj_m = dilate_8(me);
        int32_t d_mob = mm - om;
        int32_t d_front = popcnt64(opp & adj_e) - popcnt64(me & adj_e);
        int32_t d_pot = popcnt64(adj_o & empty) - popcnt64(adj_m & empty);
        int32_t d_cmob = popcnt64(my_moves & topo.corners) - popcnt64(op_moves & topo.corners);
        int32_t parity_sgn = (empties & 1) ? 1 : -1;
        int32_t pass_sgn = (om == 0) ? 1 : (mm == 0 ? -1 : 0);

        if (!smooth_phases || n_phases <= 1) {
            int ph = (empties * n_phases) / (max_empties + 1);
            ph = std::clamp(n_phases - 1 - ph, 0, n_phases - 1);
            int32_t acc = eval_phase_scalar(me, opp, ph, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
            return std::clamp<int32_t>((acc * 14) >> 4, -45000, 45000);
        }
        int32_t played = std::clamp(max_empties - empties, 0, max_empties);
        int32_t pos_x256 = (played * (n_phases - 1) * 256) / std::max(1, max_empties);
        int ph0 = std::clamp(pos_x256 >> 8, 0, n_phases - 1);
        int frac = pos_x256 & 255;
        int32_t acc0 = eval_phase_scalar(me, opp, ph0, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
        if (frac == 0 || ph0 + 1 >= n_phases) {
            return std::clamp<int32_t>((acc0 * 14) >> 4, -45000, 45000);
        }
        int32_t acc1 = eval_phase_scalar(me, opp, ph0 + 1, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
        int32_t acc = acc0 + (((acc1 - acc0) * frac) >> 8);
        return std::clamp<int32_t>((acc * 14) >> 4, -45000, 45000);
    }

    inline int32_t eval_discs_x16(uint64_t me, uint64_t opp, uint64_t my_moves, uint64_t op_moves,
                                  const Topology& topo, uint64_t empty, int32_t empties) const {
        int32_t mm = popcnt64(my_moves), om = popcnt64(op_moves);
        uint64_t adj_e = dilate_8(empty);
        uint64_t adj_o = dilate_8(opp);
        uint64_t adj_m = dilate_8(me);
        int32_t d_mob = mm - om;
        int32_t d_front = popcnt64(opp & adj_e) - popcnt64(me & adj_e);
        int32_t d_pot = popcnt64(adj_o & empty) - popcnt64(adj_m & empty);
        int32_t d_cmob = popcnt64(my_moves & topo.corners) - popcnt64(op_moves & topo.corners);
        int32_t parity_sgn = (empties & 1) ? 1 : -1;
        int32_t pass_sgn = (om == 0) ? 1 : (mm == 0 ? -1 : 0);

        if (!smooth_phases || n_phases <= 1) {
            int ph = (empties * n_phases) / (max_empties + 1);
            ph = std::clamp(n_phases - 1 - ph, 0, n_phases - 1);
            int32_t acc = eval_phase_fast(me, opp, ph, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
            return std::clamp<int32_t>((acc * 14) >> 4, -45000, 45000);
        }

        // OTHE v5 single-pass PEXT smooth phase linear interpolation (fixed-point 8-bit fraction)
        int32_t pos_x256 = emp_pos_x256[std::clamp(empties, 0, 64)];
        int ph0 = std::clamp(pos_x256 >> 8, 0, n_phases - 1);
        int frac = pos_x256 & 255;
        if (frac == 0 || ph0 + 1 >= n_phases) {
            int32_t acc0 = eval_phase_fast(me, opp, ph0, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn);
            return std::clamp<int32_t>((acc0 * 14) >> 4, -45000, 45000);
        }
        int32_t acc0 = 0, acc1 = 0;
        eval_phase_pair_fast(me, opp, ph0, ph0 + 1, d_mob, d_pot, d_front, parity_sgn, d_cmob, pass_sgn, acc0, acc1);
        int32_t acc = acc0 + (((acc1 - acc0) * frac) >> 8);
        return std::clamp<int32_t>((acc * 14) >> 4, -45000, 45000);
    }
};

struct PatternEvalBank {
    TrainedBoardEval boards[3]; // 0=4-Hole, 1=Octagon-12, 2=Cross-16
    std::atomic<bool> ready{false};

    inline const TrainedBoardEval* find(uint64_t blk) const {
        if (!ready.load(std::memory_order_acquire)) return nullptr;
        for (int i = 0; i < 3; ++i) {
            if (boards[i].loaded && boards[i].blocked == blk) return &boards[i];
        }
        return nullptr;
    }

    int load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) return -1;
        char magic[4] = {0};
        uint8_t ver = 0, nb = 0, nph = 0;
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "OTHE", 4) != 0 ||
            fread(&ver, 1, 1, f) != 1 || (ver != 3 && ver != 4 && ver != 5) ||
            fread(&nb, 1, 1, f) != 1 || nb == 0 || nb > 3 ||
            fread(&nph, 1, 1, f) != 1 || nph == 0 || nph > TrainedBoardEval::MAX_PHASES) {
            fclose(f);
            return -1;
        }
        ready.store(false, std::memory_order_release);
        for (int i = 0; i < 3; ++i) boards[i].loaded = false;
        int loaded_cnt = 0;
        for (int i = 0; i < nb; ++i) {
            auto& tb = boards[i];
            uint8_t np = 0, me = 0;
            if (fread(&tb.blocked, 8, 1, f) != 1 ||
                fread(&me, 1, 1, f) != 1 ||
                fread(&np, 1, 1, f) != 1 || np == 0 || np > TrainedBoardEval::MAX_PATS ||
                (ver < 5 && np != TrainedBoardEval::N_PATS)) {
                fclose(f);
                return -1;
            }
            tb.max_empties = me;
            tb.n_phases = nph;
            tb.n_pats = np;
            tb.model_version = ver;
            tb.smooth_phases = (ver == 5);
            uint32_t stride = 0;
            for (int p = 0; p < np; ++p) {
                uint8_t plen = 8, ns = 0;
                if (ver >= 4) {
                    if (fread(&plen, 1, 1, f) != 1 || (plen != 8 && plen != 10)) { fclose(f); return -1; }
                }
                if (fread(&ns, 1, 1, f) != 1 || ns == 0 || ns > 8) { fclose(f); return -1; }
                tb.pat_len[p] = plen;
                tb.n_syms[p] = ns;
                tb.pat_off[p] = stride;
                stride += (plen == 10) ? 59049u : 6561u;
                for (int si = 0; si < ns; ++si) {
                    if (fread(tb.sq[p][si], 1, plen, f) != plen) { fclose(f); return -1; }
                }
            }
            tb.phase_stride = stride;
            tb.w.resize(static_cast<size_t>(nph) * stride);
            for (int ph = 0; ph < nph; ++ph) {
                if (fread(tb.scalars[ph], 2, 7, f) != 7) { fclose(f); return -1; }
                size_t off = static_cast<size_t>(ph) * stride;
                if (fread(tb.w.data() + off, 2, stride, f) != stride) { fclose(f); return -1; }
            }
            tb.build_pext_luts();
            tb.apply_mpc_profile(MpcProfile::defaults(ver >= 5));
            tb.loaded = true;
            ++loaded_cnt;
        }
        fclose(f);
        if (loaded_cnt > 0 && ver >= 5) {
            std::string pstr(path);
            MpcProfile mp;
            bool ok_mpc = mp.load_file((pstr + ".mpc").c_str());
            if (!ok_mpc) {
                size_t slash = pstr.find_last_of("/\\");
                std::string sidecar = (slash != std::string::npos)
                                          ? (pstr.substr(0, slash + 1) + "mpc_v5.cfg")
                                          : std::string("mpc_v5.cfg");
                ok_mpc = mp.load_file(sidecar.c_str());
            }
            if (ok_mpc) apply_mpc_profile(mp);
        }
        ready.store(loaded_cnt > 0, std::memory_order_release);
        return loaded_cnt;
    }

    void apply_mpc_profile(const MpcProfile& mp) {
        for (int i = 0; i < 3; ++i) {
            if (boards[i].loaded) boards[i].apply_mpc_profile(mp);
        }
    }

    bool load_mpc_cfg(const char* cfg_path) {
        MpcProfile mp;
        if (!mp.load_file(cfg_path)) return false;
        apply_mpc_profile(mp);
        return true;
    }
};

static PatternEvalBank g_pat_bank;
static const PatternEvalBank* g_override_bank = nullptr;
static thread_local const PatternEvalBank* tl_pat_bank = nullptr;
static bool g_enable_mpc = true;
static thread_local bool tl_enable_mpc = true;
static int g_stab_w_default = 6;
static thread_local int tl_stab_w = -1;
static thread_local int tl_mpc_z_override = -1;
static int g_fast_exact_cap = 0;

static int load_pattern_eval_file(const char* path) {
    return g_pat_bank.load(path);
}

static bool load_mpc_profile(const char* cfg_path) {
    return g_pat_bank.load_mpc_cfg(cfg_path);
}

static inline const TrainedBoardEval* resolve_pat_eval(uint64_t blk) {
    return (tl_pat_bank ? tl_pat_bank : (g_override_bank ? g_override_bank : &g_pat_bank))->find(blk);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int32_t evaluate_pos_fallback(uint64_t me, uint64_t opp, const Topology& topo,
                                     uint64_t my_moves, uint64_t op_moves,
                                     int32_t my_m, int32_t op_m, uint64_t empty, int32_t empties) {
    int32_t my_c = popcnt64(me & topo.corners);
    int32_t op_c = popcnt64(opp & topo.corners);
    int32_t my_stab = (my_c > 0) ? popcnt64(stable_discs(me, topo.blocked)) : 0;
    int32_t op_stab = (op_c > 0) ? popcnt64(stable_discs(opp, topo.blocked)) : 0;

    // Per-board tactical tempo: 8-corner boards (Oct12/Cross16) punish open corner threats & passes heavily!
    bool is_8corner = (topo.kind == BoardKind::OCTAGON_12 || topo.kind == BoardKind::CROSS_16);
    int32_t my_cmob = popcnt64(my_moves & topo.corners);
    int32_t op_cmob = popcnt64(op_moves & topo.corners);
    int32_t cmob_w = is_8corner ? 88 : 34;
    int32_t pass_w = is_8corner ? 170 : 85;
    int32_t pass_bonus = (op_m == 0) ? pass_w : ((my_m == 0) ? -pass_w : 0);

    int32_t pattern_sc = 0;
    int32_t danger = 0;

    if (topo.kind == BoardKind::STD_8X8 || topo.kind == BoardKind::FOUR_HOLE) {
        // Exact 4x EDGE8 pattern evaluation (corners, C-squares, A-squares, wedges, unbalanced edges!)
        pattern_sc += g_pat.eval_edge8(static_cast<uint8_t>(me & 0xFF), static_cast<uint8_t>(opp & 0xFF));
        pattern_sc += g_pat.eval_edge8(static_cast<uint8_t>(me >> 56), static_cast<uint8_t>(opp >> 56));
        pattern_sc += g_pat.eval_edge8(gather_col_a(me), gather_col_a(opp));
        pattern_sc += g_pat.eval_edge8(gather_col_h(me), gather_col_h(opp));

        // On STD_8X8, X-squares (b2,g2,b7,g7) are deadly when their corner is empty!
        if (topo.kind == BoardKind::STD_8X8) {
            uint64_t diag_danger = 0;
            uint64_t ec = empty & topo.corners;
            while (ec) {
                int csq = ctz64(ec); ec &= ec - 1;
                diag_danger |= topo.diag_to_corner[csq];
            }
            danger += (popcnt64(opp & diag_danger) - popcnt64(me & diag_danger)) * 82;
        }
    } else if (topo.kind == BoardKind::OCTAGON_12 || topo.kind == BoardKind::CROSS_16) {
        // Exact 4x EDGE4 outer-wing pattern evaluation (c1..f1, c8..f8, a3..a6, h3..h6)
        pattern_sc += g_pat.eval_edge4(static_cast<uint8_t>((me >> 2) & 0xF), static_cast<uint8_t>((opp >> 2) & 0xF));
        pattern_sc += g_pat.eval_edge4(static_cast<uint8_t>((me >> 58) & 0xF), static_cast<uint8_t>((opp >> 58) & 0xF));
        uint8_t ma = gather_col_a(me), oa = gather_col_a(opp);
        uint8_t mh = gather_col_h(me), oh = gather_col_h(opp);
        pattern_sc += g_pat.eval_edge4((ma >> 2) & 0xF, (oa >> 2) & 0xF);
        pattern_sc += g_pat.eval_edge4((mh >> 2) & 0xF, (oh >> 2) & 0xF);

        // Inner wing C/X danger (strictly non-overlapping, never double-penalizing notch squares!)
        uint64_t diag_danger = 0, orth_inner = 0;
        uint64_t ec = empty & topo.corners;
        while (ec) {
            int csq = ctz64(ec); ec &= ec - 1;
            uint64_t d = topo.diag_to_corner[csq];
            uint64_t o = topo.adj_to_corner[csq] & ~d;
            diag_danger |= d;
            orth_inner |= o;
        }
        // Exclude outer 4-sq wing edges (already evaluated by EDGE4!) and notch squares
        static constexpr uint64_t ALL_WINGS = 0x3C0081818181003CULL;
        orth_inner &= ~ALL_WINGS;
        diag_danger &= ~(orth_inner | topo.notch_sq | ALL_WINGS);
        danger += (popcnt64(opp & orth_inner) - popcnt64(me & orth_inner)) * 34 +
                  (popcnt64(opp & diag_danger) - popcnt64(me & diag_danger)) * 22;

        if (topo.kind == BoardKind::OCTAGON_12) {
            // Notch squares b2(9), g2(14), b7(49), g7(54) evaluated ONCE
            static constexpr struct { uint8_t sq, c1, c2; } NOTCHES[4] = {
                {9, 2, 16}, {14, 5, 23}, {49, 40, 58}, {54, 47, 61}
            };
            for (const auto& n : NOTCHES) {
                uint64_t bit = 1ULL << n.sq;
                int owner = (me & bit) ? 1 : ((opp & bit) ? -1 : 0);
                if (!owner) continue;
                int emp_c = (((empty >> n.c1) & 1) ? 1 : 0) + (((empty >> n.c2) & 1) ? 1 : 0);
                int32_t val = (emp_c == 2) ? -68 : (emp_c == 1 ? -24 : 18);
                pattern_sc += owner * val;
            }
        } else if (empties <= 28) {
            // Cross-16 4-Arm regional parity
            for (int a = 0; a < 4; ++a) {
                int ae = popcnt64(empty & topo.parity_regions[a]);
                if (ae & 1) {
                    if (my_moves & topo.parity_regions[a]) pattern_sc += 14;
                    if (op_moves & topo.parity_regions[a]) pattern_sc -= 10;
                }
            }
        }
    } else {
        uint64_t diag_danger = 0, orth_danger = 0;
        uint64_t ec = empty & topo.corners;
        while (ec) {
            int csq = ctz64(ec); ec &= ec - 1;
            uint64_t d = topo.diag_to_corner[csq];
            diag_danger |= d;
            orth_danger |= (topo.adj_to_corner[csq] & ~d);
        }
        diag_danger &= ~orth_danger;
        danger += (popcnt64(opp & diag_danger) - popcnt64(me & diag_danger)) * 64 +
                  (popcnt64(opp & orth_danger) - popcnt64(me & orth_danger)) * 40;
    }

    // O(1) interior positional score (Sweet-16 control + true negative 2nd-ring penalty!)
    int32_t pos = (popcnt64(me & topo.mask_tier_hi) - popcnt64(opp & topo.mask_tier_hi)) * 12 +
                  (popcnt64(me & topo.mask_tier_mid) - popcnt64(opp & topo.mask_tier_mid)) * 10 +
                  (popcnt64(me & topo.mask_tier_low) - popcnt64(opp & topo.mask_tier_low)) * 3 -
                  (popcnt64(me & topo.mask_tier_bad) - popcnt64(opp & topo.mask_tier_bad)) * 9;

    uint64_t adj_empty = dilate_8(empty);
    uint64_t adj_opp = dilate_8(opp);
    uint64_t adj_me = dilate_8(me);
    int32_t my_front = popcnt64(me & adj_empty);
    int32_t op_front = popcnt64(opp & adj_empty);
    int32_t my_pot = popcnt64(adj_opp & empty);
    int32_t op_pot = popcnt64(adj_me & empty);

    int32_t mob_w = empties > 30 ? 28 : (empties > 16 ? 22 : 14);
    int32_t pot_w = empties > 26 ? 9 : (empties > 14 ? 5 : 2);
    int32_t front_w = empties > 20 ? 10 : (empties > 10 ? 5 : 2);
    int32_t disc_diff = popcnt64(me) - popcnt64(opp);
    int32_t disc_w = empties > 28 ? -3 : (empties > 16 ? -1 : (empties > 8 ? 2 : 5));
    int32_t parity = (empties & 1) ? 14 : -14;

    int32_t total = (my_c - op_c) * (is_8corner ? 125 : 115) + (my_cmob - op_cmob) * cmob_w +
                    (my_stab - op_stab) * 46 + pattern_sc + danger + pass_bonus +
                    (my_m - op_m) * mob_w + (my_pot - op_pot) * pot_w +
                    (op_front - my_front) * front_w + pos + disc_diff * disc_w + parity;
    return std::clamp<int32_t>(total, -45000, 45000);
}

static inline int32_t evaluate_pos_with_pe(uint64_t me, uint64_t opp, const Topology& topo,
                                           const TrainedBoardEval* pe) {
    uint64_t my_moves = legal_moves_bb(me, opp, topo.blocked);
    uint64_t op_moves = legal_moves_bb(opp, me, topo.blocked);
    int32_t my_m = popcnt64(my_moves);
    int32_t op_m = popcnt64(op_moves);
    if (my_m == 0 && op_m == 0) {
        int32_t diff = popcnt64(me) - popcnt64(opp);
        return diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
    }

    uint64_t empty = ~(me | opp | topo.blocked);
    int32_t empties = popcnt64(empty);

    // Use board-specific trained N-tuple pattern evaluator + exact stability/arm-parity hybrid!
    if (__builtin_expect(pe != nullptr, 1)) {
        int32_t pat_ev = pe->eval_discs_x16(me, opp, my_moves, op_moves, topo, empty, empties);
        const int stab_w = (tl_stab_w >= 0) ? tl_stab_w
                         : ((pe->model_version >= 5) ? 0 : g_stab_w_default);
        int32_t bonus = 0;
        if (__builtin_expect(stab_w != 0, 0)) {
            int32_t my_stab = (me & topo.corners) ? popcnt64(stable_discs(me, topo.blocked)) : 0;
            int32_t op_stab = (opp & topo.corners) ? popcnt64(stable_discs(opp, topo.blocked)) : 0;
            bonus = (my_stab - op_stab) * stab_w;
        }
        if (topo.kind == BoardKind::CROSS_16 && empties <= 28) {
            for (int a = 0; a < 4; ++a) {
                int ae = popcnt64(empty & topo.parity_regions[a]);
                if (ae & 1) {
                    if (my_moves & topo.parity_regions[a]) bonus += 16;
                    if (op_moves & topo.parity_regions[a]) bonus -= 12;
                }
            }
        }
        return std::clamp<int32_t>(pat_ev + bonus, -45000, 45000);
    }
    return evaluate_pos_fallback(me, opp, topo, my_moves, op_moves, my_m, op_m, empty, empties);
}

static inline int32_t evaluate_pos(uint64_t me, uint64_t opp, const Topology& topo) {
    return evaluate_pos_with_pe(me, opp, topo, resolve_pat_eval(topo.blocked));
}

struct MoveEval {
    uint8_t sq;
    float score;
    bool is_exact;
    int8_t depth;
    bool is_wdl = false;
    bool is_bound = false;
};

struct ScopedMpcZ {
    int prev;
    explicit ScopedMpcZ(int val) : prev(tl_mpc_z_override) { tl_mpc_z_override = val; }
    ~ScopedMpcZ() { tl_mpc_z_override = prev; }
};

static inline int32_t div_ceil_i32(int32_t num, int32_t den) {
    return (num >= 0) ? ((num + den - 1) / den) : (num / den);
}
static inline int32_t div_floor_i32(int32_t num, int32_t den) {
    return (num >= 0) ? (num / den) : ((num - den + 1) / den);
}

struct Worker {
    SharedTT* tt = nullptr;
    std::unique_ptr<SharedTT> owned_tt;
    uint8_t killers[64][2]{};
    int32_t history[64]{};
    uint64_t nodes = 0;
    Clock::time_point deadline;
    bool aborted = false;

    Worker() {
        owned_tt = std::make_unique<SharedTT>(LOCAL_TT_BUCKETS);
        tt = owned_tt.get();
        clear_killers();
    }
    explicit Worker(SharedTT* shared) : tt(shared) {
        clear_killers();
    }
    void clear_tt() {
        if (tt) tt->clear();
    }
    void clear_killers() {
        std::memset(killers, 255, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }
    void clear_history() {
        std::memset(history, 0, sizeof(history));
    }

    // Ultra-fast zero-TT register-only leaf endgame solvers for 1..5 empties (~85% of endgame nodes!)
    static inline int32_t eval_end1(uint64_t me, uint64_t opp, int sq) {
        if (opp & ADJ_MASK[sq]) {
            uint64_t fl = compute_flips_bb(me, opp, sq);
            if (fl) return popcnt64(me | (1ULL << sq) | fl) - popcnt64(opp ^ fl);
        }
        if (me & ADJ_MASK[sq]) {
            uint64_t ofl = compute_flips_bb(opp, me, sq);
            if (ofl) return popcnt64(me ^ ofl) - popcnt64(opp | (1ULL << sq) | ofl);
        }
        return popcnt64(me) - popcnt64(opp);
    }

    inline int32_t eval_end2(uint64_t me, uint64_t opp, int sq1, int sq2,
                             int32_t alpha, int32_t beta, bool passed) {
        ++nodes;
        int32_t best = -INF;
        if (opp & ADJ_MASK[sq1]) {
            uint64_t fl1 = compute_flips_bb(me, opp, sq1);
            if (fl1) {
                int32_t sc = -eval_end1(opp ^ fl1, me | (1ULL << sq1) | fl1, sq2);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                best = sc;
            }
        }
        if (opp & ADJ_MASK[sq2]) {
            uint64_t fl2 = compute_flips_bb(me, opp, sq2);
            if (fl2) {
                int32_t sc = -eval_end1(opp ^ fl2, me | (1ULL << sq2) | fl2, sq1);
                if (sc > best) best = sc;
            }
        }
        if (best != -INF) return best;
        if (passed) return popcnt64(me) - popcnt64(opp);
        return -eval_end2(opp, me, sq1, sq2, -beta, -alpha, true);
    }

    inline int32_t eval_end3(uint64_t me, uint64_t opp, int sq1, int sq2, int sq3,
                             int32_t alpha, int32_t beta, bool passed) {
        ++nodes;
        int32_t best = -INF;
        if (opp & ADJ_MASK[sq1]) {
            uint64_t fl = compute_flips_bb(me, opp, sq1);
            if (fl) {
                int32_t sc = -eval_end2(opp ^ fl, me | (1ULL << sq1) | fl, sq2, sq3, -beta, -alpha, false);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                best = sc;
            }
        }
        if (opp & ADJ_MASK[sq2]) {
            uint64_t fl = compute_flips_bb(me, opp, sq2);
            if (fl) {
                int32_t sc = -eval_end2(opp ^ fl, me | (1ULL << sq2) | fl, sq1, sq3, -beta, -alpha, false);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                if (sc > best) best = sc;
            }
        }
        if (opp & ADJ_MASK[sq3]) {
            uint64_t fl = compute_flips_bb(me, opp, sq3);
            if (fl) {
                int32_t sc = -eval_end2(opp ^ fl, me | (1ULL << sq3) | fl, sq1, sq2, -beta, -alpha, false);
                if (sc > best) best = sc;
            }
        }
        if (best != -INF) return best;
        if (passed) return popcnt64(me) - popcnt64(opp);
        return -eval_end3(opp, me, sq1, sq2, sq3, -beta, -alpha, true);
    }

    inline int32_t eval_end4(uint64_t me, uint64_t opp, int s0, int s1, int s2, int s3,
                             int32_t alpha, int32_t beta, bool passed) {
        ++nodes;
        int32_t best = -INF;
        if (opp & ADJ_MASK[s0]) {
            uint64_t fl = compute_flips_bb(me, opp, s0);
            if (fl) {
                int32_t sc = -eval_end3(opp ^ fl, me | (1ULL << s0) | fl, s1, s2, s3, -beta, -alpha, false);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                best = sc;
            }
        }
        if (opp & ADJ_MASK[s1]) {
            uint64_t fl = compute_flips_bb(me, opp, s1);
            if (fl) {
                int32_t sc = -eval_end3(opp ^ fl, me | (1ULL << s1) | fl, s0, s2, s3, -beta, -alpha, false);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                if (sc > best) best = sc;
            }
        }
        if (opp & ADJ_MASK[s2]) {
            uint64_t fl = compute_flips_bb(me, opp, s2);
            if (fl) {
                int32_t sc = -eval_end3(opp ^ fl, me | (1ULL << s2) | fl, s0, s1, s3, -beta, -alpha, false);
                if (sc >= beta) return sc;
                if (sc > alpha) alpha = sc;
                if (sc > best) best = sc;
            }
        }
        if (opp & ADJ_MASK[s3]) {
            uint64_t fl = compute_flips_bb(me, opp, s3);
            if (fl) {
                int32_t sc = -eval_end3(opp ^ fl, me | (1ULL << s3) | fl, s0, s1, s2, -beta, -alpha, false);
                if (sc > best) best = sc;
            }
        }
        if (best != -INF) return best;
        if (passed) return popcnt64(me) - popcnt64(opp);
        return -eval_end4(opp, me, s0, s1, s2, s3, -beta, -alpha, true);
    }

    inline int32_t negamax_end_fast(uint64_t me, uint64_t opp, uint64_t empty, int8_t rem,
                                    int32_t alpha, int32_t beta, bool passed) {
        if (rem == 4) {
            uint64_t e = empty;
            int s0 = ctz64(e); e &= e - 1;
            int s1 = ctz64(e); e &= e - 1;
            int s2 = ctz64(e); e &= e - 1;
            int s3 = ctz64(e);
            // 1-hole parity ordering: place isolated (odd) empty squares first for earlier cutoffs
            if ((empty & ADJ_MASK[s1]) == 0) std::swap(s0, s1);
            if ((empty & ADJ_MASK[s2]) == 0) std::swap(s1, s2);
            if ((empty & ADJ_MASK[s3]) == 0) std::swap(s2, s3);
            return eval_end4(me, opp, s0, s1, s2, s3, alpha, beta, passed);
        }
        if (rem == 3) {
            uint64_t e = empty;
            int s0 = ctz64(e); e &= e - 1;
            int s1 = ctz64(e); e &= e - 1;
            int s2 = ctz64(e);
            return eval_end3(me, opp, s0, s1, s2, alpha, beta, passed);
        }
        if (rem == 2) {
            int sq1 = ctz64(empty);
            int sq2 = ctz64(empty & (empty - 1));
            return eval_end2(me, opp, sq1, sq2, alpha, beta, passed);
        }
        if (rem == 1) {
            ++nodes;
            return eval_end1(me, opp, ctz64(empty));
        }
        if (rem == 0) {
            ++nodes;
            return popcnt64(me) - popcnt64(opp);
        }
        ++nodes;
        int32_t best = -INF;
        uint64_t cand = empty & dilate_8(opp);
        // Try isolated 1-hole empty squares first at rem==5, then remaining squares
        uint64_t rem_cand = 0;
        for (uint64_t em = cand; em; em &= em - 1) {
            int sq = ctz64(em);
            uint64_t bit = 1ULL << sq;
            if ((empty & ADJ_MASK[sq]) != 0) {
                rem_cand |= bit;
                continue;
            }
            uint64_t fl = compute_flips_bb(me, opp, sq);
            if (!fl) continue;
            int32_t sc = -negamax_end_fast(opp ^ fl, me | bit | fl, empty ^ bit,
                                           static_cast<int8_t>(rem - 1), -beta, -alpha, false);
            if (sc > best) {
                best = sc;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) return best;
                }
            }
        }
        for (uint64_t em = rem_cand; em; em &= em - 1) {
            int sq = ctz64(em);
            uint64_t fl = compute_flips_bb(me, opp, sq);
            if (!fl) continue;
            uint64_t bit = 1ULL << sq;
            int32_t sc = -negamax_end_fast(opp ^ fl, me | bit | fl, empty ^ bit,
                                           static_cast<int8_t>(rem - 1), -beta, -alpha, false);
            if (sc > best) {
                best = sc;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) return best;
                }
            }
        }
        if (best != -INF) return best;
        if (passed) return popcnt64(me) - popcnt64(opp);
        return -negamax_end_fast(opp, me, empty, rem, -beta, -alpha, true);
    }

    int32_t negamax(uint64_t me, uint64_t opp, int8_t depth, int32_t alpha, int32_t beta,
                    bool exact, const Topology& topo, std::atomic<bool>& global_abort,
                    bool allow_mpc = true, bool use_tt_param = true, int thread_id = 0) {
        const TrainedBoardEval* pe = resolve_pat_eval(topo.blocked);
        return negamax_impl(me, opp, depth, alpha, beta, exact, topo, pe, global_abort,
                            allow_mpc, use_tt_param, thread_id);
    }

    int32_t negamax_impl(uint64_t me, uint64_t opp, int8_t depth, int32_t alpha, int32_t beta,
                         bool exact, const Topology& topo, const TrainedBoardEval* pe,
                         std::atomic<bool>& global_abort,
                         bool allow_mpc, bool use_tt_param, int thread_id) {
        if (exact && depth <= 6) {
            return negamax_end_fast(me, opp, ~(me | opp | topo.blocked), depth, alpha, beta, false);
        }

        ++nodes;
        if ((nodes & 4095) == 0) {
            if (global_abort.load(std::memory_order_relaxed) || Clock::now() >= deadline) {
                aborted = true;
                return 0;
            }
        }

        uint64_t moves = legal_moves_bb(me, opp, topo.blocked);
        if (moves == 0) {
            if (legal_moves_bb(opp, me, topo.blocked) == 0) {
                int32_t diff = popcnt64(me) - popcnt64(opp);
                if (exact) return diff;
                return diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
            }
            return -negamax_impl(opp, me, depth, -beta, -alpha, exact, topo, pe,
                                 global_abort, allow_mpc, use_tt_param, thread_id);
        }

        if (depth <= 0) {
            return exact ? (popcnt64(me) - popcnt64(opp)) : evaluate_pos_with_pe(me, opp, topo, pe);
        }

        int32_t orig_alpha = alpha;
        bool use_tt = use_tt_param && (depth >= 2);
        uint64_t key = use_tt ? hash_pos(me, opp, exact) : 0;
        uint8_t tt_move = 255;
        uint8_t exact_bit = exact ? 4 : 0;
        if (use_tt) {
            TTData entry{};
            if (tt->probe(key, entry) && (entry.flag & 4) == exact_bit) {
                tt_move = entry.best_sq;
                if (entry.depth >= depth) {
                    uint8_t bnd = entry.flag & 3;
                    if (bnd == FLAG_EXACT) return entry.score;
                    if (bnd == FLAG_LOWER) {
                        if (entry.score >= beta) return entry.score;
                        if (entry.score > alpha) alpha = entry.score;
                    } else if (bnd == FLAG_UPPER) {
                        if (entry.score <= alpha) return entry.score;
                        if (entry.score < beta) beta = entry.score;
                    }
                    if (alpha >= beta) return entry.score;
                }
            } else if (exact) {
                uint64_t hkey = hash_pos(me, opp, false);
                TTData he{};
                if (tt->probe(hkey, he) && (he.flag & 4) == 0) tt_move = he.best_sq;
            }
        }

        // 2-Way Full-Segment + Wall/Corner Exact Stability Cutoff (both UB from opp & LB from me!)
        if (exact && depth >= 9) {
            int32_t total_sq = 64 - popcnt64(topo.blocked);
            uint64_t occ = me | opp;
            if (alpha > -28 && ((opp & topo.corners) || depth <= 18)) {
                int32_t op_stab = popcnt64(stable_discs_exact(opp, occ, topo.blocked));
                int32_t ub = total_sq - 2 * op_stab;
                if (ub <= alpha) return ub;
                if (ub < beta) beta = ub;
            }
            if (beta < 28 && ((me & topo.corners) || depth <= 18)) {
                int32_t my_stab = popcnt64(stable_discs_exact(me, occ, topo.blocked));
                int32_t lb = 2 * my_stab - total_sq;
                if (lb >= beta) return lb;
                if (lb > alpha) alpha = lb;
            }
            if (alpha >= beta) return alpha;
        }

        // Single-move forced fastpath: skip MPC, odd_regions, ETC, FFO & sorting completely!
        if ((moves & (moves - 1)) == 0) {
            uint8_t sq = static_cast<uint8_t>(ctz64(moves));
            uint64_t fl = compute_flips_bb(me, opp, sq);
            int32_t score = -negamax_impl(opp ^ fl, me | (1ULL << sq) | fl, depth - 1, -beta, -alpha,
                                          exact, topo, pe, global_abort, allow_mpc, use_tt_param, thread_id);
            if (aborted) return 0;
            if (use_tt) {
                uint8_t bound = (score <= orig_alpha) ? FLAG_UPPER
                                : (score >= beta)     ? FLAG_LOWER
                                                      : FLAG_EXACT;
                tt->store(key, score, depth, static_cast<uint8_t>(bound | exact_bit), sq);
            }
            return score;
        }

        // Calibrated Null-Window Multi-ProbCut (MPC): ONLY when N-Tuple eval `pe` is loaded for a calibrated board!
        if (!exact && allow_mpc && pe != nullptr &&
            (tl_pat_bank ? tl_enable_mpc : g_enable_mpc) && tl_mpc_z_override != 0 &&
            depth >= 4 && beta == alpha + 1 && alpha > -30000 && beta < 30000 &&
            (topo.kind == BoardKind::FOUR_HOLE || topo.kind == BoardKind::OCTAGON_12 || topo.kind == BoardKind::CROSS_16)) {
            int32_t emp_now = 64 - popcnt64(me | opp | topo.blocked);
            if (emp_now >= 14) {
                int bi = (topo.kind == BoardKind::FOUR_HOLE) ? 0 : (topo.kind == BoardKind::OCTAGON_12 ? 1 : 2);
                static constexpr int MAX_E[3] = {56, 48, 44};
                int stg = std::clamp(3 - ((emp_now - 15) * 4) / (MAX_E[bi] - 14), 0, 3);
                int pidx, d_s;
                if (depth <= 8) {
                    static constexpr int DS_TBL[5] = {1, 1, 2, 3, 4};
                    pidx = depth - 4;
                    d_s = DS_TBL[pidx];
                } else {
                    pidx = 5;
                    d_s = depth - 6;
                }
                int32_t a_x256 = pe->mpc_a[stg][pidx];
                int32_t sig_val = pe->mpc_sigma[stg][pidx];
                int32_t z_eff = (tl_mpc_z_override > 0) ? tl_mpc_z_override : pe->mpc_z;
                // Recursive MPC on deep shallow probes (d_s >= 4) with +30 variance-compounding safety margin:
                // avoids brute-force D8..D12 probes at D14..D22 while preserving full tactical precision!
                bool rec_mpc = (d_s >= 4);
                int32_t margin = (sig_val * (rec_mpc ? (z_eff + 30) : z_eff)) / 100;
                int32_t hi = div_ceil_i32((beta + margin) * 256, a_x256);
                if (hi < 35000) {
                    int32_t v = negamax_impl(me, opp, static_cast<int8_t>(d_s), hi - 1, hi, false, topo, pe,
                                             global_abort, rec_mpc, true, thread_id);
                    if (aborted) return 0;
                    if (v >= hi) return beta;
                }
                int32_t lo = div_floor_i32((alpha - margin) * 256, a_x256);
                if (lo > -35000) {
                    int32_t v = negamax_impl(me, opp, static_cast<int8_t>(d_s), lo, lo + 1, false, topo, pe,
                                             global_abort, rec_mpc, true, thread_id);
                    if (aborted) return 0;
                    if (v <= lo) return alpha;
                }
            }
        }

        // Board-aware regional parity mask for endgame move ordering (4 quadrants or Cross-16 4 arms!)
        uint64_t odd_regions = 0;
        if (exact && depth <= 11) {
            uint64_t emp_bb = ~(me | opp | topo.blocked);
            for (int q = 0; q < 4; ++q) {
                if (popcnt64(emp_bb & topo.parity_regions[q]) & 1) {
                    odd_regions |= topo.parity_regions[q];
                }
            }
        }

        int d_idx = std::clamp<int>(depth, 0, 63);
        uint8_t k0 = killers[d_idx][0];
        uint8_t k1 = killers[d_idx][1];

        struct MoveCand {
            uint8_t sq;
            int32_t prio;
            uint64_t nme;
            uint64_t nopp;
            uint64_t ckey;
        };
        MoveCand list[36];
        int n = 0;
        const bool precompute_children = (depth >= 7);
        // ETC is 100% exact in endgame; in midgame, restrict to scout nodes (beta == alpha + 1)
        // so MPC-pruned child TT bounds can never contaminate PV nodes!
        const bool use_etc = use_tt && ((exact && depth >= 9) || (!exact && depth >= 7 && beta == alpha + 1));

        if (precompute_children) {
            // Pass 1: compute children + prefetch all child TT buckets in parallel to hide L3/DRAM latency!
            for (uint64_t mm = moves; mm; mm &= mm - 1) {
                uint8_t sq = static_cast<uint8_t>(ctz64(mm));
                uint64_t fl = compute_flips_bb(me, opp, sq);
                uint64_t nme = me | (1ULL << sq) | fl;
                uint64_t nopp = opp ^ fl;
                uint64_t ck = use_etc ? hash_pos(nopp, nme, exact) : 0ULL;
                if (use_etc) tt->prefetch(ck);
                list[n++] = {sq, 0, nme, nopp, ck};
            }
            // Pass 2: ETC immediate beta cutoffs + rich FFO/Corner-Threat/PEXT-eval move ordering
            for (int i = 0; i < n; ++i) {
                uint8_t sq = list[i].sq;
                uint64_t nme = list[i].nme;
                uint64_t nopp = list[i].nopp;
                int32_t prio = 0;

                if (use_etc) {
                    TTData ce{};
                    if (tt->probe(list[i].ckey, ce) &&
                        (ce.flag & 4) == exact_bit && ce.depth >= depth - 1) {
                        uint8_t cb = ce.flag & 3;
                        int32_t csc = -ce.score;
                        if ((cb == FLAG_EXACT || cb == FLAG_UPPER) && csc >= beta) {
                            tt->store(key, csc, depth, static_cast<uint8_t>(FLAG_LOWER | exact_bit), sq);
                            return csc;
                        }
                        if ((cb == FLAG_EXACT || cb == FLAG_UPPER) && csc > alpha) {
                            prio += 12000 + std::clamp(csc, -5000, 5000);
                        }
                    }
                }

                if (sq == tt_move) {
                    prio = 30000;
                } else if (exact) {
                    uint64_t op_moves = legal_moves_bb(nopp, nme, topo.blocked);
                    int32_t op_mob = popcnt64(op_moves);
                    int32_t op_cmob = popcnt64(op_moves & topo.corners);
                    int32_t ffo = (op_mob == 0 ? 520 : (300 - op_mob * 36 - op_cmob * 72));
                    if (topo.corners & (1ULL << sq)) ffo += 110;
                    if (odd_regions & (1ULL << sq)) ffo += 65;
                    if (depth >= 11 && pe != nullptr) {
                        int32_t ev = -evaluate_pos_with_pe(nopp, nme, topo, pe);
                        ffo += std::clamp(ev >> 1, -240, 240);
                    }
                    prio = (prio >= 5000) ? (prio + ffo) : ffo;
                } else {
                    int32_t base = topo.base_weight[sq];
                    if (topo.corners & (1ULL << sq)) base += 200;
                    if (sq == k0) base += 140;
                    else if (sq == k1) base += 90;
                    base += std::min<int32_t>(history[sq] >> 4, 180);
                    uint64_t op_moves = legal_moves_bb(nopp, nme, topo.blocked);
                    base += 90 - popcnt64(op_moves) * 12 - popcnt64(op_moves & topo.corners) * 32;
                    // Edax-style Shallow-Eval / Shallow-Search Move Ordering on upper tree (d>=9 / d>=13)!
                    if (depth >= 9 && pe != nullptr) {
                        int32_t ev;
                        if (depth >= 13) {
                            ev = -negamax_impl(nopp, nme, 1, -INF, INF, false, topo, pe,
                                               global_abort, false, true, thread_id);
                            if (aborted) return 0;
                        } else {
                            ev = -evaluate_pos_with_pe(nopp, nme, topo, pe);
                        }
                        base += std::clamp(ev * 2, -6000, 6000);
                    }
                    prio += base;
                }
                if (thread_id > 0 && sq != tt_move) {
                    prio += static_cast<int32_t>((((sq * 17 + thread_id * 37) ^ (depth * 11)) & 15)) - 7;
                }
                list[i].prio = prio;
            }
        } else {
            for (uint64_t mm = moves; mm; mm &= mm - 1) {
                uint8_t sq = static_cast<uint8_t>(ctz64(mm));
                int32_t prio = topo.base_weight[sq];
                if (sq == tt_move) {
                    prio = 30000;
                } else if (exact) {
                    if (odd_regions & (1ULL << sq)) prio += 70;
                    if (topo.corners & (1ULL << sq)) prio += 50;
                } else {
                    if (topo.corners & (1ULL << sq)) prio += 200;
                    if (sq == k0) prio += 140;
                    else if (sq == k1) prio += 90;
                    prio += std::min<int32_t>(history[sq] >> 4, 180);
                }
                if (thread_id > 0 && sq != tt_move && depth >= 4) {
                    prio += static_cast<int32_t>((((sq * 17 + thread_id * 37) ^ (depth * 11)) & 15)) - 7;
                }
                list[n++] = {sq, prio, 0ULL, 0ULL, 0ULL};
            }
        }
        for (int i = 1; i < n; ++i) {
            auto x = list[i];
            int j = i;
            while (j > 0 && list[j - 1].prio < x.prio) {
                list[j] = list[j - 1];
                --j;
            }
            list[j] = x;
        }

        int32_t best_score = -INF;
        uint8_t best_sq = list[0].sq;

        for (int i = 0; i < n; ++i) {
            uint8_t sq = list[i].sq;
            uint64_t nme, nopp;
            if (precompute_children) {
                nme = list[i].nme;
                nopp = list[i].nopp;
            } else {
                uint64_t fl = compute_flips_bb(me, opp, sq);
                nme = me | (1ULL << sq) | fl;
                nopp = opp ^ fl;
            }

            int32_t score;
            if (i == 0) {
                score = -negamax_impl(nopp, nme, depth - 1, -beta, -alpha, exact, topo, pe,
                                      global_abort, allow_mpc, use_tt_param, thread_id);
            } else {
                score = -negamax_impl(nopp, nme, depth - 1, -alpha - 1, -alpha, exact, topo, pe,
                                      global_abort, allow_mpc, use_tt_param, thread_id);
                if (!aborted && score > alpha && score < beta) {
                    score = -negamax_impl(nopp, nme, depth - 1, -beta, -alpha, exact, topo, pe,
                                          global_abort, allow_mpc, use_tt_param, thread_id);
                }
            }
            if (aborted) return 0;
            if (score > best_score) {
                best_score = score;
                best_sq = sq;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (!exact) {
                            if (sq != k0) {
                                killers[d_idx][1] = k0;
                                killers[d_idx][0] = sq;
                            }
                            history[sq] += static_cast<int32_t>(depth) * static_cast<int32_t>(depth);
                            if (history[sq] > 65536) {
                                for (int h = 0; h < 64; ++h) history[h] >>= 1;
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (use_tt) {
            uint8_t bound = (best_score <= orig_alpha) ? FLAG_UPPER
                            : (best_score >= beta)     ? FLAG_LOWER
                                                       : FLAG_EXACT;
            tt->store(key, best_score, depth, static_cast<uint8_t>(bound | exact_bit), best_sq);
        }
        return best_score;
    }
};

class ParallelSolver {
public:
    ParallelSolver() : shared_tt_() {
        workers_.reserve(MAX_WORKER_THREADS);
        for (int i = 0; i < MAX_WORKER_THREADS; ++i) {
            workers_.emplace_back(&shared_tt_);
        }
        ponder_workers_.reserve(2);
        for (int i = 0; i < 2; ++i) {
            ponder_workers_.emplace_back(&shared_tt_);
        }
        init_pool(static_cast<size_t>(cpu_topo().effective_search_threads()));
        if (const char* env_sh = std::getenv("OTHELLO_SHARP")) {
            enable_midgame_trap_ = (std::atoi(env_sh) != 0);
        }
        if (const char* env_ct = std::getenv("OTHELLO_CONTEMPT")) {
            contempt_discs_ = std::clamp(static_cast<float>(std::atof(env_ct)), 0.0f, 2.0f);
        }
    }
    ~ParallelSolver() {
        stop_ponder();
        shutdown_pool();
    }

    void set_mpc_z(int z_x100) { mpc_z_override_ = z_x100; }
    void set_midgame_trap(bool enabled) { enable_midgame_trap_ = enabled; }
    bool midgame_trap_enabled() const { return enable_midgame_trap_; }
    void set_contempt(float discs) { contempt_discs_ = std::clamp(discs, 0.0f, 2.0f); }
    float contempt() const { return contempt_discs_; }
    void clear_tt() { shared_tt_.clear(); }

    void stop_ponder() {
        ponder_abort_.store(true, std::memory_order_relaxed);
        for (auto& th : ponder_threads_) {
            if (th.joinable()) th.join();
        }
        ponder_threads_.clear();
    }

    // Thermal-Adaptive Lazy-SMP Background Pondering on cool non-prime big cores:
    // Warms SharedTT while prime core rests & sheds heat!
    void start_ponder(const Board& b, int opp_side, int max_ms = 7000) {
        stop_ponder();
        if (b.blocked == 0) return;
        if (is_game_over_board(b)) return;
        const auto& ct = cpu_topo();
        int np = ct.effective_ponder_threads();
        int cap_ms = ct.effective_ponder_ms(max_ms);
        if (np <= 0 || cap_ms <= 0) return;

        if (last_blocked_ != b.blocked) {
            shared_tt_.clear();
            last_blocked_ = b.blocked;
        }
        ponder_abort_.store(false, std::memory_order_relaxed);
        ponder_threads_.reserve(np);
        for (int tid = 0; tid < np; ++tid) {
            ponder_threads_.emplace_back([this, b, opp_side, cap_ms, tid]() {
                CpuTopology::apply_thread_affinity(cpu_topo().ponder_cpus, 0);
                uint64_t me = (opp_side == BLACK) ? b.black : b.white;
                uint64_t opp = (opp_side == BLACK) ? b.white : b.black;
                Topology topo = Topology::build(b.blocked);
                int empties = b.empty_count();
                uint64_t moves = legal_moves_bb(me, opp, b.blocked);
                if (!moves) {
                    std::swap(me, opp);
                    moves = legal_moves_bb(me, opp, b.blocked);
                    if (!moves) return;
                }
                auto& pw = ponder_workers_[tid];
                pw.clear_killers();
                pw.nodes = 0;
                pw.aborted = false;
                pw.deadline = Clock::now() + std::chrono::milliseconds(cap_ms);
                int exact_lim = (topo.kind == BoardKind::CROSS_16) ? 27
                                : (topo.kind == BoardKind::OCTAGON_12 ? 26 : 25);
                if (empties <= exact_lim + 1) {
                    for (int d = 6 + tid; d <= std::min(9, empties - 2) && !ponder_abort_.load(std::memory_order_relaxed); d += 2) {
                        pw.aborted = false;
                        pw.negamax(me, opp, static_cast<int8_t>(d), -INF, INF, false, topo, ponder_abort_, true, true, tid);
                        if (pw.aborted) return;
                    }
                    if (!ponder_abort_.load(std::memory_order_relaxed)) {
                        pw.aborted = false;
                        pw.negamax(me, opp, static_cast<int8_t>(empties), -1, 1, true, topo, ponder_abort_, false, true, tid);
                    }
                    if (!ponder_abort_.load(std::memory_order_relaxed) && !pw.aborted) {
                        pw.aborted = false;
                        pw.negamax(me, opp, static_cast<int8_t>(empties), -64, 64, true, topo, ponder_abort_, false, true, tid);
                    }
                    return;
                }
                int max_d = std::clamp<int>(empties - 1, 6, 24);
                for (int d = 6 + tid; d <= max_d && !ponder_abort_.load(std::memory_order_relaxed); ++d) {
                    pw.aborted = false;
                    pw.negamax(me, opp, static_cast<int8_t>(d), -INF, INF, false, topo, ponder_abort_, true, true, tid);
                    if (pw.aborted) break;
                }
            });
        }
    }

    static inline float raw_to_discs(int32_t raw) {
        if (raw >= 40000) return static_cast<float>(std::clamp(raw - 50000, 1, 64));
        if (raw <= -40000) return static_cast<float>(std::clamp(raw + 50000, -64, -1));
        return std::clamp(static_cast<float>(raw) / 14.0f, -60.0f, 60.0f);
    }

    // Depth-consistent Partial-Iteration Salvage:
    // Never mixes stale (d-1) exact scores with newer depth-d scores in `completed`!
    // Every evaluated move at depth `d` gets its depth-d score (including refuted old Move #0);
    // unevaluated moves from (d-1) are demoted to bounded entries strictly below `partial_best_raw`.
    static void apply_partial_salvage(std::vector<MoveEval>& completed,
                                      std::vector<uint8_t>& move_list,
                                      const std::vector<int32_t>& scores,
                                      const std::vector<uint8_t>& is_bound,
                                      const std::vector<uint8_t>& eval_done,
                                      int depth_d,
                                      uint8_t partial_best_sq,
                                      int32_t partial_best_raw) {
        const size_t n = move_list.size();
        if (n == 0 || completed.empty()) return;
        float best_d_sc = raw_to_discs(partial_best_raw);
        std::vector<MoveEval> salvaged;
        salvaged.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (eval_done[i]) {
                salvaged.push_back({move_list[i], raw_to_discs(scores[i]), false,
                                    static_cast<int8_t>(depth_d), false, is_bound[i] != 0});
            } else {
                salvaged.push_back({move_list[i], best_d_sc - 1.0f, false,
                                    static_cast<int8_t>(depth_d - 1), false, true});
            }
        }
        std::sort(salvaged.begin(), salvaged.end(),
                  [](const MoveEval& a, const MoveEval& c) {
                      if (a.is_bound != c.is_bound) return !a.is_bound;
                      return a.score > c.score;
                  });
        // Guarantee partial_best_sq stays at index 0
        auto it = std::find_if(salvaged.begin(), salvaged.end(),
                               [&](const MoveEval& e) { return e.sq == partial_best_sq; });
        if (it != salvaged.end() && it != salvaged.begin()) {
            std::rotate(salvaged.begin(), it, it + 1);
        }
        for (size_t i = 0; i < n; ++i) move_list[i] = salvaged[i].sq;
        completed = std::move(salvaged);
    }

    std::vector<MoveEval> solve(const Board& b, int side, int time_ms,
                                uint64_t* out_nodes = nullptr, bool full_window = false,
                                bool allow_wdl = false, uint64_t excluded_root_moves = 0) {
        stop_ponder();
        ScopedMpcZ mpc_guard(mpc_z_override_);
        auto t0 = Clock::now();
        if (last_blocked_ != b.blocked) {
            shared_tt_.clear();
            last_blocked_ = b.blocked;
        } else {
            shared_tt_.next_gen();
        }
        for (auto& w : workers_) w.clear_killers();

        uint64_t me = (side == BLACK) ? b.black : b.white;
        uint64_t opp = (side == BLACK) ? b.white : b.black;
        Topology topo = Topology::build(b.blocked);
        const TrainedBoardEval* pe = resolve_pat_eval(b.blocked);

        uint64_t moves = legal_moves_bb(me, opp, b.blocked);
        if (excluded_root_moves && (moves & ~excluded_root_moves)) {
            moves &= ~excluded_root_moves;
        }
        std::vector<uint8_t> move_list;
        for (uint64_t mm = moves; mm; mm &= mm - 1) move_list.push_back(static_cast<uint8_t>(ctz64(mm)));
        if (move_list.empty()) return {};
        if (move_list.size() == 1) {
            return {{move_list[0], 0.0f, false, 0, false, false}};
        }

        // Seed root move order from warm 4-way SharedTT
        uint8_t root_tt_sq = 255;
        {
            TTData re{};
            if (shared_tt_.probe(hash_pos(me, opp, true), re) && (re.flag & 4) == 4 && re.best_sq < 64) {
                root_tt_sq = re.best_sq;
            } else if (shared_tt_.probe(hash_pos(me, opp, false), re) && (re.flag & 4) == 0 && re.best_sq < 64) {
                root_tt_sq = re.best_sq;
            }
        }
        std::sort(move_list.begin(), move_list.end(), [&](uint8_t a, uint8_t c) {
            if (a == root_tt_sq) return true;
            if (c == root_tt_sq) return false;
            return topo.base_weight[a] > topo.base_weight[c];
        });

        int8_t empties = static_cast<int8_t>(b.empty_count());
        std::atomic<uint64_t> total_nodes{0};
        std::vector<MoveEval> completed;
        const auto& ct = cpu_topo();
        const size_t active_threads = std::min<size_t>(
            static_cast<size_t>(ct.effective_search_threads()),
            pool_threads_.size() + 1);

        // Scale exact endgame horizon & budget proportionally to time_ms:
        // prevents 7,000ms exact/WDL stalls in fast games (<= 500ms/move) while keeping full
        // EX25..27 depth in deep/analysis mode (time_ms >= 2000ms).
        int base_exact = (topo.kind == BoardKind::CROSS_16) ? 27
                         : (topo.kind == BoardKind::OCTAGON_12 ? 26 : 25);
        int exact_limit = (time_ms >= 2000) ? base_exact
                          : ((time_ms >= 700) ? std::min(base_exact, 24 + (topo.kind == BoardKind::CROSS_16 ? 1 : 0))
                                              : (22 + (topo.kind == BoardKind::CROSS_16 ? 1 : 0) + (time_ms >= 400 ? 1 : 0)));
        if (g_fast_exact_cap > 0) exact_limit = std::min(exact_limit, g_fast_exact_cap);

        int endgame_ms = time_ms;
        if (!full_window && empties <= exact_limit) {
            if (time_ms >= 2000) {
                endgame_ms = (empties >= 19) ? std::max(time_ms, 7000)
                                             : ((empties >= 16) ? std::max(time_ms, 3800) : time_ms);
            } else if (empties >= 16) {
                int mult = (empties >= 19) ? 3 : 2;
                endgame_ms = std::min(7000, std::max(time_ms, time_ms * mult));
            }
        }
        int warmup_ms = (empties <= 14)
                            ? 0
                            : (empties <= 18
                                   ? std::min(180, std::max(60, endgame_ms * 8 / 100))
                                   : (empties <= 21
                                          ? std::min(time_ms, std::max(100, endgame_ms * 12 / 100))
                                          : (empties <= exact_limit
                                                 ? std::min(time_ms, std::max(120, endgame_ms * 18 / 100))
                                                 : time_ms)));

        // Phase 1: Midgame Search (Persistent Thread Pool Lazy SMP!)
        if (warmup_ms > 0) {
            // When sharp/anti-draw mode is active on midgame moves, reserve <= 10% (max 30ms) INSIDE
            // warmup_ms for fast MPC-enabled sibling unlock -> ZERO clock overshoot!
            int p1_ms = (enable_midgame_trap_ && !full_window && empties > exact_limit && warmup_ms >= 100)
                            ? (warmup_ms - std::min(30, warmup_ms / 10))
                            : warmup_ms;
            auto phase1_deadline = t0 + std::chrono::milliseconds(p1_ms);
            int max_d = (empties <= 18)
                            ? std::clamp<int>(empties - 4, 4, 12)
                            : ((empties <= 21)
                                   ? std::clamp<int>(empties - 4, 4, 14)
                                   : ((empties <= exact_limit)
                                          ? std::clamp<int>(empties - 2, 4, 16)
                                          : std::clamp<int>(empties - 1, 4, 28)));

            if (!full_window) {
                std::atomic<bool> phase1_abort{false};
                std::atomic<int> shared_depth{4};
                const size_t n_moves = move_list.size();
                std::vector<uint8_t> helper_moves = move_list;
                const PatternEvalBank* caller_tl_bank = tl_pat_bank;
                const bool caller_tl_mpc = tl_enable_mpc;
                const int caller_tl_stab = tl_stab_w;

                dispatch_pool(active_threads, [&](size_t tid) {
                    const PatternEvalBank* saved_bank = tl_pat_bank;
                    bool saved_mpc = tl_enable_mpc;
                    int saved_stab = tl_stab_w;
                    ScopedMpcZ z_guard(mpc_z_override_);
                    if (tid > 0) {
                        tl_pat_bank = caller_tl_bank;
                        tl_enable_mpc = caller_tl_mpc;
                        tl_stab_w = caller_tl_stab;
                    }

                    if (tid > 0) {
                        auto& w = workers_[tid];
                        w.nodes = 0;
                        w.aborted = false;
                        w.deadline = phase1_deadline;
                        int last_d = 0;
                        const int depth_off = (tid % 3 == 1) ? 1 : ((tid % 3 == 2) ? 2 : 0);
                        while (!phase1_abort.load(std::memory_order_relaxed) && Clock::now() < phase1_deadline) {
                            int md = shared_depth.load(std::memory_order_relaxed);
                            int hd = std::max(last_d + 1, md + depth_off);
                            if (hd > max_d) hd = max_d;
                            w.aborted = false;
                            if ((tid & 1) == 1 || n_moves <= 2) {
                                w.negamax_impl(me, opp, static_cast<int8_t>(hd), -INF, INF, false, topo, pe,
                                               phase1_abort, true, true, static_cast<int>(tid));
                            } else {
                                size_t rot = (tid / 2) % n_moves;
                                for (size_t k = 0; k < n_moves && !phase1_abort.load(std::memory_order_relaxed); ++k) {
                                    uint8_t sq = helper_moves[(rot + k) % n_moves];
                                    uint64_t fl = compute_flips_bb(me, opp, sq);
                                    w.aborted = false;
                                    w.negamax_impl(opp ^ fl, me | (1ULL << sq) | fl, static_cast<int8_t>(hd - 1),
                                                   -INF, INF, false, topo, pe, phase1_abort, true, true, static_cast<int>(tid));
                                    if (w.aborted) break;
                                }
                            }
                            if (w.aborted) break;
                            last_d = hd;
                            if (hd >= max_d) break;
                        }
                        total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                    } else {
                        // Master Thread 0: PVS Iterative Deepening + Aspiration Windows + Depth-Safe Salvage
                        auto& w0 = workers_[0];
                        w0.nodes = 0;
                        w0.aborted = false;
                        w0.deadline = phase1_deadline;
                        int32_t prev_best_raw = 0;
                        bool has_prev_raw = false;

                        for (int d = 4; d <= max_d; d += (d < 8 ? 2 : 1)) {
                            if (Clock::now() >= phase1_deadline) break;
                            shared_depth.store(d, std::memory_order_relaxed);
                            std::vector<int32_t> scores(n_moves, -INF);
                            std::vector<uint8_t> is_bound(n_moves, 0);
                            std::vector<uint8_t> eval_done(n_moves, 0);
                            int32_t alpha = -INF;
                            bool iter_aborted = false;
                            bool mv0_done = false;
                            uint8_t partial_best_sq = move_list[0];
                            int32_t partial_best_raw = -INF;

                            for (size_t i = 0; i < n_moves; ++i) {
                                uint8_t sq = move_list[i];
                                uint64_t fl = compute_flips_bb(me, opp, sq);
                                uint64_t nme = me | (1ULL << sq) | fl;
                                uint64_t nopp = opp ^ fl;
                                int32_t raw;
                                bool bnd = false;
                                w0.aborted = false;

                                if (i == 0) {
                                    if (d >= 10 && has_prev_raw && std::abs(prev_best_raw) < 30000) {
                                        int32_t a0 = prev_best_raw - 45;
                                        int32_t b0 = prev_best_raw + 45;
                                        raw = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(d - 1), -b0, -a0, false, topo, pe, phase1_abort, true, true, 0);
                                        if (!w0.aborted && (raw <= a0 || raw >= b0)) {
                                            raw = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(d - 1), -INF, INF, false, topo, pe, phase1_abort, true, true, 0);
                                        }
                                    } else {
                                        raw = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(d - 1), -INF, INF, false, topo, pe, phase1_abort, true, true, 0);
                                    }
                                } else {
                                    int32_t opp_probe = w0.negamax_impl(nopp, nme, static_cast<int8_t>(d - 1), -alpha - 1, -alpha, false, topo, pe, phase1_abort, true, true, 0);
                                    if (!w0.aborted && -opp_probe > alpha) {
                                        raw = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(d - 1), -INF, -alpha, false, topo, pe, phase1_abort, true, true, 0);
                                    } else {
                                        raw = alpha - 1;
                                        bnd = true;
                                    }
                                }
                                if (w0.aborted) {
                                    iter_aborted = true;
                                    break;
                                }
                                scores[i] = raw;
                                is_bound[i] = bnd ? 1 : 0;
                                eval_done[i] = 1;
                                if (i == 0) {
                                    mv0_done = true;
                                    alpha = raw;
                                    partial_best_sq = sq;
                                    partial_best_raw = raw;
                                } else if (!bnd && raw > alpha) {
                                    alpha = raw;
                                    partial_best_sq = sq;
                                    partial_best_raw = raw;
                                }
                            }

                            if (iter_aborted) {
                                if (mv0_done && !completed.empty() && partial_best_sq != completed[0].sq) {
                                    apply_partial_salvage(completed, move_list, scores, is_bound, eval_done,
                                                          d, partial_best_sq, partial_best_raw);
                                }
                                break;
                            }

                            std::vector<MoveEval> iter_res;
                            iter_res.reserve(n_moves);
                            for (size_t i = 0; i < n_moves; ++i) {
                                iter_res.push_back({move_list[i], raw_to_discs(scores[i]), false, static_cast<int8_t>(d), false, is_bound[i] != 0});
                            }
                            std::sort(iter_res.begin(), iter_res.end(),
                                      [](const MoveEval& a, const MoveEval& c) {
                                          if (a.is_bound != c.is_bound) return !a.is_bound;
                                          return a.score > c.score;
                                      });
                            for (size_t i = 0; i < n_moves; ++i) move_list[i] = iter_res[i].sq;
                            prev_best_raw = scores[0];
                            for (size_t i = 0; i < n_moves; ++i) {
                                if (!is_bound[i] && scores[i] > prev_best_raw) prev_best_raw = scores[i];
                            }
                            has_prev_raw = true;
                            completed = std::move(iter_res);
                        }
                        phase1_abort.store(true, std::memory_order_relaxed);
                        total_nodes.fetch_add(w0.nodes, std::memory_order_relaxed);
                    }

                    if (tid > 0) {
                        tl_pat_bank = saved_bank;
                        tl_enable_mpc = saved_mpc;
                        tl_stab_w = saved_stab;
                    }
                });
            } else {
                const PatternEvalBank* caller_tl_bank = tl_pat_bank;
                const bool caller_tl_mpc = tl_enable_mpc;
                const int caller_tl_stab = tl_stab_w;
                for (int d = 4; d <= max_d; d += (d < 8 ? 2 : 1)) {
                    std::atomic<bool> global_abort{false};
                    std::atomic<size_t> next_idx{0};
                    size_t n_moves = move_list.size();
                    std::vector<int32_t> scores(n_moves, -INF);
                    size_t n_threads = std::min<size_t>(active_threads, n_moves);
                    dispatch_pool(n_threads, [&](size_t tid) {
                        const PatternEvalBank* saved_bank = tl_pat_bank;
                        bool saved_mpc = tl_enable_mpc;
                        int saved_stab = tl_stab_w;
                        ScopedMpcZ z_guard(mpc_z_override_);
                        if (tid > 0) {
                            tl_pat_bank = caller_tl_bank;
                            tl_enable_mpc = caller_tl_mpc;
                            tl_stab_w = caller_tl_stab;
                        }
                        auto& w = workers_[tid];
                        w.nodes = 0;
                        w.aborted = false;
                        w.deadline = phase1_deadline;
                        while (!global_abort.load(std::memory_order_relaxed)) {
                            size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (i >= n_moves) break;
                            uint8_t sq = move_list[i];
                            uint64_t fl = compute_flips_bb(me, opp, sq);
                            int32_t raw = -w.negamax_impl(opp ^ fl, me | (1ULL << sq) | fl, static_cast<int8_t>(d - 1),
                                                          -INF, INF, false, topo, pe, global_abort, true, true, static_cast<int>(tid));
                            if (w.aborted) { global_abort.store(true, std::memory_order_relaxed); break; }
                            scores[i] = raw;
                        }
                        total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                        if (tid > 0) {
                            tl_pat_bank = saved_bank;
                            tl_enable_mpc = saved_mpc;
                            tl_stab_w = saved_stab;
                        }
                    });
                    if (global_abort.load(std::memory_order_relaxed)) break;
                    std::vector<MoveEval> iter_res;
                    iter_res.reserve(n_moves);
                    for (size_t i = 0; i < n_moves; ++i) {
                        iter_res.push_back({move_list[i], raw_to_discs(scores[i]), false, static_cast<int8_t>(d), false, false});
                    }
                    std::sort(iter_res.begin(), iter_res.end(),
                              [](const MoveEval& a, const MoveEval& c) { return a.score > c.score; });
                    for (size_t i = 0; i < n_moves; ++i) move_list[i] = iter_res[i].sq;
                    completed = std::move(iter_res);
                }
            }

            // Fast Budget-Respecting Midgame Sharp/Anti-Draw Sibling Unlock (MPC=ON, strictly inside time_ms!)
            // Only fires in drawish/tense positions (-6.0..+2.5 discs) — never risks a clear win!
            if (enable_midgame_trap_ && !full_window && empties > exact_limit &&
                completed.size() >= 2 && !completed[0].is_bound && completed[0].depth >= 6 &&
                completed[0].score < 2.5f && completed[0].score > -6.0f) {
                float eps_mid = (std::fabs(completed[0].score) <= 0.65f) ? 0.55f : 0.35f;
                int32_t margin_raw = std::max<int32_t>(2, static_cast<int32_t>(std::round(eps_mid * 14.0f)));
                int32_t best_raw_est = static_cast<int32_t>(std::round(completed[0].score * 14.0f));
                auto trap_dl = t0 + std::chrono::milliseconds(time_ms);
                if (Clock::now() < trap_dl) {
                    int8_t d_done = completed[0].depth;
                    std::vector<size_t> to_probe;
                    size_t check_n = std::min<size_t>(4, completed.size());
                    for (size_t i = 1; i < check_n; ++i) {
                        if (completed[i].is_bound) to_probe.push_back(i);
                    }
                    if (!to_probe.empty()) {
                        std::atomic<bool> tr_ab{false};
                        std::atomic<size_t> tr_next{0};
                        size_t nt = std::min<size_t>(active_threads, to_probe.size());
                        int32_t thresh = best_raw_est - margin_raw;
                        const PatternEvalBank* caller_tl_bank = tl_pat_bank;
                        const bool caller_tl_mpc = tl_enable_mpc;
                        const int caller_tl_stab = tl_stab_w;
                        dispatch_pool(nt, [&](size_t tid) {
                            const PatternEvalBank* saved_bank = tl_pat_bank;
                            bool saved_mpc = tl_enable_mpc;
                            int saved_stab = tl_stab_w;
                            ScopedMpcZ z_guard(mpc_z_override_);
                            if (tid > 0) {
                                tl_pat_bank = caller_tl_bank;
                                tl_enable_mpc = caller_tl_mpc;
                                tl_stab_w = caller_tl_stab;
                            }
                            auto& wt = workers_[tid];
                            wt.nodes = 0;
                            wt.aborted = false;
                            wt.deadline = trap_dl;
                            while (!tr_ab.load(std::memory_order_relaxed)) {
                                size_t k = tr_next.fetch_add(1, std::memory_order_relaxed);
                                if (k >= to_probe.size()) break;
                                size_t idx = to_probe[k];
                                uint8_t sq = completed[idx].sq;
                                uint64_t fl = compute_flips_bb(me, opp, sq);
                                uint64_t nme = me | (1ULL << sq) | fl;
                                uint64_t nopp = opp ^ fl;
                                // MPC=ON keeps sibling unlock blazing fast inside remaining budget!
                                int32_t opp_pr = wt.negamax_impl(nopp, nme, static_cast<int8_t>(d_done - 1),
                                                                 -thresh, -thresh + 1, false, topo, pe, tr_ab, true, true, static_cast<int>(tid));
                                if (wt.aborted) break;
                                if (-opp_pr >= thresh) {
                                    int32_t raw = -wt.negamax_impl(nopp, nme, static_cast<int8_t>(d_done - 1),
                                                                   -INF, -thresh + 1, false, topo, pe, tr_ab, true, true, static_cast<int>(tid));
                                    if (wt.aborted) break;
                                    completed[idx].score = raw_to_discs(raw);
                                    completed[idx].depth = d_done;
                                    completed[idx].is_bound = false;
                                }
                            }
                            total_nodes.fetch_add(wt.nodes, std::memory_order_relaxed);
                            if (tid > 0) {
                                tl_pat_bank = saved_bank;
                                tl_enable_mpc = saved_mpc;
                                tl_stab_w = saved_stab;
                            }
                        });
                        std::sort(completed.begin(), completed.end(),
                                  [](const MoveEval& a, const MoveEval& c) {
                                      if (a.is_bound != c.is_bound) return !a.is_bound;
                                      return a.score > c.score;
                                  });
                    }
                }
            }
        }

        // Phase 2: Exact Lazy SMP — Two-Step Zero-Window WDL ([0,+1] win -> [-1,0] draw) + Width-1 Exact Margin!
        if (empties <= exact_limit) {
            auto exact_deadline = t0 + std::chrono::milliseconds(endgame_ms);
            const size_t n_moves = move_list.size();

            bool has_wdl_proof = false;
            uint8_t wdl_best_sq = move_list[0];
            int32_t wdl_best_score = -1;

            if (allow_wdl && !full_window && empties >= 18) {
                // Step 2a-1: Exact Lazy SMP WIN probe (opponent window [-1, 0] -> my [0, +1])
                std::atomic<bool> wdl_abort{false};
                std::atomic<bool> wdl_win_found{false};
                std::atomic<int> wdl_win_sq{-1};
                std::atomic<bool> master_done_all{false};

                dispatch_pool(active_threads, [&](size_t tid) {
                    auto& w = workers_[tid];
                    w.nodes = 0;
                    w.aborted = false;
                    w.deadline = exact_deadline;
                    size_t start_i = (tid <= 2) ? 0 : ((tid - 2) % n_moves);
                    bool all_ok = true;
                    for (size_t k = 0; k < n_moves && !wdl_abort.load(std::memory_order_relaxed); ++k) {
                        size_t i = (start_i + k) % n_moves;
                        uint8_t sq = move_list[i];
                        uint64_t fl = compute_flips_bb(me, opp, sq);
                        uint64_t nme = me | (1ULL << sq) | fl;
                        uint64_t nopp = opp ^ fl;
                        w.aborted = false;
                        int32_t sc = -w.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), -1, 0, true, topo, pe, wdl_abort, false, true, static_cast<int>(tid));
                        if (w.aborted) { all_ok = false; break; }
                        if (sc >= 1) {
                            if (!wdl_win_found.exchange(true, std::memory_order_relaxed)) {
                                wdl_win_sq.store(static_cast<int>(sq), std::memory_order_relaxed);
                            }
                            wdl_abort.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    if (all_ok && !wdl_win_found.load(std::memory_order_relaxed)) {
                        master_done_all.store(true, std::memory_order_relaxed);
                        wdl_abort.store(true, std::memory_order_relaxed);
                    }
                    total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                });

                if (wdl_win_found.load(std::memory_order_relaxed)) {
                    has_wdl_proof = true;
                    wdl_best_sq = static_cast<uint8_t>(wdl_win_sq.load(std::memory_order_relaxed));
                    wdl_best_score = 1;
                } else if (master_done_all.load(std::memory_order_relaxed) && Clock::now() < exact_deadline) {
                    // Step 2a-2: Exact Lazy SMP DRAW probe (opponent window [0, 1] -> my [-1, 0])
                    std::atomic<bool> draw_abort{false};
                    std::atomic<bool> draw_found{false};
                    std::atomic<int> draw_sq{-1};
                    dispatch_pool(active_threads, [&](size_t tid) {
                        auto& w = workers_[tid];
                        w.nodes = 0;
                        w.aborted = false;
                        w.deadline = exact_deadline;
                        size_t start_i = (tid <= 2) ? 0 : ((tid - 2) % n_moves);
                        bool all_ok = true;
                        for (size_t k = 0; k < n_moves && !draw_abort.load(std::memory_order_relaxed); ++k) {
                            size_t i = (start_i + k) % n_moves;
                            uint8_t sq = move_list[i];
                            uint64_t fl = compute_flips_bb(me, opp, sq);
                            uint64_t nme = me | (1ULL << sq) | fl;
                            uint64_t nopp = opp ^ fl;
                            w.aborted = false;
                            int32_t sc = -w.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), 0, 1, true, topo, pe, draw_abort, false, true, static_cast<int>(tid));
                            if (w.aborted) { all_ok = false; break; }
                            if (sc >= 0) {
                                if (!draw_found.exchange(true, std::memory_order_relaxed)) {
                                    draw_sq.store(static_cast<int>(sq), std::memory_order_relaxed);
                                }
                                draw_abort.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                        if (all_ok && !draw_found.load(std::memory_order_relaxed)) {
                            draw_abort.store(true, std::memory_order_relaxed);
                        }
                        total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                    });
                    if (draw_found.load(std::memory_order_relaxed)) {
                        has_wdl_proof = true;
                        wdl_best_sq = static_cast<uint8_t>(draw_sq.load(std::memory_order_relaxed));
                        wdl_best_score = 0;
                    }
                }

                if (has_wdl_proof) {
                    auto it = std::find(move_list.begin(), move_list.end(), wdl_best_sq);
                    if (it != move_list.end() && it != move_list.begin()) {
                        std::rotate(move_list.begin(), it, it + 1);
                    }
                }
            }

            // Phase 2b: Exact Lazy SMP Disc-Margin Refinement (Master Prover Thread 0 + Persistent Helpers!)
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(exact_deadline - Clock::now()).count();
            bool try_exact = (empties <= exact_limit - 1 && rem_ms > 100) || (has_wdl_proof && rem_ms >= 500);
            if (try_exact) {
                std::atomic<bool> exact_abort{false};
                int32_t init_best = (has_wdl_proof && wdl_best_score >= 1) ? 1
                                    : (has_wdl_proof && wdl_best_score == 0 ? 0 : -64);
                std::atomic<int32_t> shared_best{init_best};
                std::atomic<size_t> master_idx{0};
                std::vector<int32_t> scores(n_moves, -999);
                std::vector<uint8_t> ex_bound(n_moves, 0);
                bool exact_ok = true;

                if (full_window) {
                    std::atomic<size_t> next_idx{0};
                    size_t nt = std::min<size_t>(active_threads, n_moves);
                    dispatch_pool(nt, [&](size_t tid) {
                        auto& w = workers_[tid];
                        w.nodes = 0;
                        w.aborted = false;
                        w.deadline = exact_deadline;
                        while (!exact_abort.load(std::memory_order_relaxed)) {
                            size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (i >= n_moves) break;
                            uint8_t sq = move_list[i];
                            uint64_t fl = compute_flips_bb(me, opp, sq);
                            int32_t sc = -w.negamax_impl(opp ^ fl, me | (1ULL << sq) | fl, static_cast<int8_t>(empties - 1),
                                                         -64, 64, true, topo, pe, exact_abort, false, true, static_cast<int>(tid));
                            if (w.aborted) { exact_abort.store(true, std::memory_order_relaxed); break; }
                            scores[i] = sc;
                        }
                        total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                    });
                    exact_ok = !exact_abort.load(std::memory_order_relaxed);
                } else {
                    dispatch_pool(active_threads, [&](size_t tid) {
                        if (tid > 0) {
                            auto& w = workers_[tid];
                            w.nodes = 0;
                            w.aborted = false;
                            w.deadline = exact_deadline;
                            size_t last_mi = SIZE_MAX;
                            int32_t last_cb = -999;
                            size_t local_step = 0;
                            while (!exact_abort.load(std::memory_order_relaxed) && Clock::now() < exact_deadline) {
                                size_t mi = master_idx.load(std::memory_order_relaxed);
                                if (mi >= n_moves) break;
                                int32_t cb = shared_best.load(std::memory_order_relaxed);
                                if (mi != last_mi || cb != last_cb) {
                                    last_mi = mi;
                                    last_cb = cb;
                                    local_step = 0;
                                }
                                // Avoid spinning endlessly on already-probed siblings: rotate cleanly through
                                // remaining moves once per (mi, cb), then yield briefly while Master finishes!
                                if (local_step >= n_moves) {
                                    std::this_thread::yield();
                                    continue;
                                }
                                size_t idx = (tid <= 3)
                                    ? ((mi + local_step) % n_moves)
                                    : ((mi + (tid - 3) + local_step) % n_moves);
                                ++local_step;
                                if (idx < mi) continue;

                                uint8_t sq = move_list[idx];
                                uint64_t fl = compute_flips_bb(me, opp, sq);
                                uint64_t nme = me | (1ULL << sq) | fl;
                                uint64_t nopp = opp ^ fl;
                                w.aborted = false;
                                if (idx == 0) {
                                    int32_t ob = (has_wdl_proof && wdl_best_score >= 1) ? 0 : 64;
                                    w.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), -64, ob, true, topo, pe, exact_abort, false, true, static_cast<int>(tid));
                                } else if (cb > -64) {
                                    w.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), -cb, -cb + 1, true, topo, pe, exact_abort, false, true, static_cast<int>(tid));
                                } else {
                                    w.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), -64, 64, true, topo, pe, exact_abort, false, true, static_cast<int>(tid));
                                }
                                if (w.aborted) break;
                            }
                            total_nodes.fetch_add(w.nodes, std::memory_order_relaxed);
                        } else {
                            auto& w0 = workers_[0];
                            w0.nodes = 0;
                            w0.aborted = false;
                            w0.deadline = exact_deadline;
                            for (size_t i = 0; i < n_moves; ++i) {
                                master_idx.store(i, std::memory_order_relaxed);
                                uint8_t sq = move_list[i];
                                uint64_t fl = compute_flips_bb(me, opp, sq);
                                uint64_t nme = me | (1ULL << sq) | fl;
                                uint64_t nopp = opp ^ fl;
                                int32_t cur_best = shared_best.load(std::memory_order_relaxed);
                                int32_t sc;
                                bool bnd = false;
                                w0.aborted = false;

                                if (i == 0 || cur_best <= -64 || empties <= 14) {
                                    int32_t opp_beta = (i == 0 && has_wdl_proof && wdl_best_score >= 1) ? 0 : 64;
                                    sc = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1), -64, opp_beta, true, topo, pe, exact_abort, false, true, 0);
                                } else {
                                    int32_t opp_probe = w0.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1),
                                                                        -cur_best, -cur_best + 1, true, topo, pe, exact_abort, false, true, 0);
                                    if (!w0.aborted && opp_probe <= -cur_best) {
                                        sc = -w0.negamax_impl(nopp, nme, static_cast<int8_t>(empties - 1),
                                                              -64, -cur_best + 1, true, topo, pe, exact_abort, false, true, 0);
                                    } else {
                                        sc = cur_best - 1;
                                        bnd = true;
                                    }
                                }
                                if (w0.aborted) {
                                    exact_ok = false;
                                    break;
                                }
                                scores[i] = sc;
                                ex_bound[i] = bnd ? 1 : 0;
                                if (!bnd && sc > cur_best) {
                                    shared_best.store(sc, std::memory_order_relaxed);
                                }
                            }
                            exact_abort.store(true, std::memory_order_relaxed);
                            total_nodes.fetch_add(w0.nodes, std::memory_order_relaxed);
                        }
                    });
                }

                if (exact_ok) {
                    std::vector<MoveEval> exact_res;
                    exact_res.reserve(n_moves);
                    for (size_t i = 0; i < n_moves; ++i) {
                        exact_res.push_back({move_list[i], static_cast<float>(scores[i]), true, empties, false, ex_bound[i] != 0});
                    }
                    std::sort(exact_res.begin(), exact_res.end(),
                              [](const MoveEval& a, const MoveEval& c) {
                                  if (a.is_bound != c.is_bound) return !a.is_bound;
                                  return a.score > c.score;
                              });
                    apply_trap_tiebreak(exact_res, me, opp, topo, true, &workers_[0], empties, 0.0f);
                    if (out_nodes) *out_nodes = total_nodes.load(std::memory_order_relaxed);
                    return exact_res;
                }
            }

            if (has_wdl_proof) {
                std::vector<MoveEval> wdl_res;
                wdl_res.reserve(n_moves);
                wdl_res.push_back({wdl_best_sq, static_cast<float>(wdl_best_score), true, empties, true});
                for (const auto& e : completed) {
                    if (e.sq != wdl_best_sq) wdl_res.push_back(e);
                }
                if (out_nodes) *out_nodes = total_nodes.load(std::memory_order_relaxed);
                return wdl_res;
            }
        }

        if (completed.empty()) {
            for (uint8_t sq : move_list) {
                uint64_t fl = compute_flips_bb(me, opp, sq);
                uint64_t nme = me | (1ULL << sq) | fl;
                uint64_t nopp = opp ^ fl;
                float est = raw_to_discs(-evaluate_pos_with_pe(nopp, nme, topo, pe));
                completed.push_back({sq, est, false, 1});
            }
            std::sort(completed.begin(), completed.end(),
                      [](const MoveEval& a, const MoveEval& c) { return a.score > c.score; });
        }
        if (enable_midgame_trap_ || contempt_discs_ > 0.0f) {
            apply_trap_tiebreak(completed, me, opp, topo, false, &workers_[0], empties, contempt_discs_);
        }
        if (out_nodes) *out_nodes = total_nodes.load(std::memory_order_relaxed);
        return completed;
    }

    // Deep Horizon-Trap & Fortress Scorer (uses warm SharedTT, hard-capped to <=30ms):
    static float eval_horizon_trap(Worker& w, uint64_t me, uint64_t opp, uint8_t sq,
                                   float my_mm_discs, bool exact, int emp_after,
                                   int refute_d, const Topology& topo, Clock::time_point dl) {
        uint64_t fl = compute_flips_bb(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        uint64_t olm = legal_moves_bb(nopp, nme, topo.blocked);
        if (!olm) return legal_moves_bb(nme, nopp, topo.blocked) ? 35.0f : 0.0f;

        uint8_t omoves[36];
        int no = 0;
        for (uint64_t m = olm; m; m &= m - 1) omoves[no++] = static_cast<uint8_t>(ctz64(m));
        if (no == 1) return 4.0f;

        w.deadline = dl;
        w.aborted = false;
        std::atomic<bool> ab{false};

        int32_t best_o1 = -INF, best_o3 = -INF;
        uint8_t bait1 = omoves[0], bait3 = omoves[0];
        int bait_d3 = std::min(3, std::max(1, emp_after - 2));
        for (int i = 0; i < no && !ab.load(std::memory_order_relaxed); ++i) {
            uint8_t osq = omoves[i];
            uint64_t ofl = compute_flips_bb(nopp, nme, osq);
            uint64_t o2 = nopp | (1ULL << osq) | ofl;
            uint64_t m2 = nme ^ ofl;
            int32_t s1 = -evaluate_pos(m2, o2, topo);
            if (s1 > best_o1) { best_o1 = s1; bait1 = osq; }
            int32_t s3 = -w.negamax(m2, o2, static_cast<int8_t>(bait_d3 - 1), -INF, INF, false, topo, ab, false, false);
            if (w.aborted) return eval_trap_poison(me, opp, sq, topo);
            if (s3 > best_o3) { best_o3 = s3; bait3 = osq; }
        }

        bool use_ex = exact && (emp_after <= 16);
        int rd = use_ex ? (emp_after - 1) : std::min(refute_d, std::max(1, emp_after - 2));
        auto score_reply = [&](uint8_t osq) -> float {
            uint64_t ofl = compute_flips_bb(nopp, nme, osq);
            int32_t raw = w.negamax(nme ^ ofl, nopp | (1ULL << osq) | ofl, static_cast<int8_t>(rd),
                                    use_ex ? -64 : -INF, use_ex ? 64 : INF, use_ex, topo, ab, false);
            if (w.aborted) return my_mm_discs;
            if (use_ex) return static_cast<float>(raw);
            if (raw >= 40000) return static_cast<float>(std::clamp(raw - 50000, 1, 64));
            if (raw <= -40000) return static_cast<float>(std::clamp(raw + 50000, -64, -1));
            return std::clamp(static_cast<float>(raw) / 14.0f, -60.0f, 60.0f);
        };

        float sc_b1 = score_reply(bait1);
        float sc_b3 = (bait3 == bait1) ? sc_b1 : score_reply(bait3);
        if (w.aborted) return eval_trap_poison(me, opp, sq, topo);

        float cliff1 = std::clamp(sc_b1 - my_mm_discs, 0.0f, 30.0f);
        float cliff3 = std::clamp(sc_b3 - my_mm_discs, 0.0f, 30.0f);
        float poison = 1.6f * cliff3 + 0.7f * cliff1;
        if (my_mm_discs >= 2.0f) {
            poison += std::max(0.0f, 12.0f - static_cast<float>(no)) * 0.8f;
        }
        return std::clamp(poison, -6.0f, 40.0f);
    }

    static float eval_trap_poison(uint64_t me, uint64_t opp, uint8_t sq, const Topology& topo) {
        uint64_t fl = compute_flips_bb(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        uint64_t olm = legal_moves_bb(nopp, nme, topo.blocked);
        if (olm == 0) {
            return legal_moves_bb(nme, nopp, topo.blocked) ? 22.0f : 0.0f;
        }
        if (popcnt64(olm) == 1) {
            return 2.0f;
        }
        float my_vals[32];
        int n_opp = 0;
        for (uint64_t mm = olm; mm && n_opp < 32; mm &= mm - 1) {
            int osq = ctz64(mm);
            uint64_t ofl = compute_flips_bb(nopp, nme, osq);
            uint64_t nopp2 = nopp | (1ULL << osq) | ofl;
            uint64_t nme2 = nme ^ ofl;
            uint64_t ml2 = legal_moves_bb(nme2, nopp2, topo.blocked);
            float best_reply;
            if (ml2 == 0) {
                best_reply = static_cast<float>(evaluate_pos(nme2, nopp2, topo)) / 14.0f - 6.0f;
            } else {
                best_reply = -1e9f;
                for (uint64_t r = ml2; r; r &= r - 1) {
                    int msq = ctz64(r);
                    uint64_t mfl = compute_flips_bb(nme2, nopp2, msq);
                    float v = -static_cast<float>(evaluate_pos(nopp2 ^ mfl, nme2 | (1ULL << msq) | mfl, topo)) / 14.0f;
                    if (v > best_reply) best_reply = v;
                }
            }
            my_vals[n_opp++] = best_reply;
        }
        if (n_opp < 2) return 0.0f;
        std::sort(my_vals, my_vals + n_opp);
        float v0 = my_vals[0];
        float cliff1 = std::clamp(my_vals[1] - v0, 0.0f, 20.0f);
        float top_avg = (n_opp >= 3) ? 0.5f * (my_vals[1] + my_vals[2]) : my_vals[1];
        float cliff_avg = std::clamp(top_avg - v0, 0.0f, 20.0f);
        int safe_cnt = 0;
        for (int i = 0; i < n_opp; ++i) {
            if (my_vals[i] <= v0 + 2.0f) ++safe_cnt;
        }
        float poison = cliff1 + 0.35f * cliff_avg - 1.5f * static_cast<float>(safe_cnt - 1);
        return std::clamp(poison, -6.0f, 24.0f);
    }

    // Exact Swindle Scorer (for exact draws/losses where multiple moves tie on exact minimax score):
    // Counts how many opponent replies hold best_sc vs blunder into a WIN for us -> picks maximum-trap swindle!
    // 100% zero risk: only compares moves already proven equal on exact minimax score!
    static float eval_exact_swindle(Worker& w, uint64_t me, uint64_t opp, uint8_t sq,
                                    int32_t best_ex_sc, int emp_after, const Topology& topo, Clock::time_point dl) {
        uint64_t fl = compute_flips_bb(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        uint64_t olm = legal_moves_bb(nopp, nme, topo.blocked);
        if (!olm) return legal_moves_bb(nme, nopp, topo.blocked) ? 120.0f : 0.0f;
        int no = popcnt64(olm);
        if (no == 1) return -20.0f; // forced reply gives opponent zero chance to blunder!

        w.deadline = dl;
        w.aborted = false;
        std::atomic<bool> ab{false};
        const TrainedBoardEval* pe = resolve_pat_eval(topo.blocked);
        bool use_ex = (emp_after <= 18);
        int probe_d = use_ex ? (emp_after - 1) : std::min(5, std::max(1, emp_after - 2));

        int win_traps = 0, hold_replies = 0, checked = 0;
        int32_t best_o1 = -INF;
        float bait_my_sc = static_cast<float>(best_ex_sc);
        for (uint64_t m = olm; m && Clock::now() < dl; m &= m - 1) {
            uint8_t osq = static_cast<uint8_t>(ctz64(m));
            uint64_t ofl = compute_flips_bb(nopp, nme, osq);
            uint64_t o2 = nopp | (1ULL << osq) | ofl;
            uint64_t m2 = nme ^ ofl;
            int32_t s1 = -evaluate_pos_with_pe(m2, o2, topo, pe);
            w.aborted = false;
            int32_t my_sc;
            if (use_ex) {
                // Probe whether this reply lets us win (>= 1) or hold > best_ex_sc
                my_sc = w.negamax_impl(m2, o2, static_cast<int8_t>(probe_d),
                                       best_ex_sc, std::max(best_ex_sc + 1, 1), true, topo, pe, ab, false, true, 0);
            } else {
                int32_t raw = w.negamax_impl(m2, o2, static_cast<int8_t>(probe_d),
                                             -INF, INF, false, topo, pe, ab, false, true, 0);
                my_sc = static_cast<int32_t>(std::round(raw_to_discs(raw)));
            }
            if (w.aborted) break;
            ++checked;
            if (my_sc >= 1) ++win_traps;
            if (my_sc <= best_ex_sc) ++hold_replies;
            if (s1 > best_o1) {
                best_o1 = s1;
                bait_my_sc = static_cast<float>(my_sc);
            }
        }
        if (checked == 0) return eval_trap_poison(me, opp, sq, topo);
        float win_ratio = static_cast<float>(win_traps) / static_cast<float>(checked);
        float bait_gain = std::clamp(bait_my_sc - static_cast<float>(best_ex_sc), 0.0f, 20.0f);
        return 100.0f * win_ratio - 22.0f * static_cast<float>(hold_replies) + 2.5f * bait_gain;
    }

    static void apply_trap_tiebreak(std::vector<MoveEval>& ranked, uint64_t me, uint64_t opp,
                                    const Topology& topo, bool exact_only,
                                    Worker* w = nullptr, int empties = 30, float contempt_discs = 0.0f) {
        if (ranked.size() < 2 || ranked[0].is_bound) return;
        float best_sc = ranked[0].score;
        if (!exact_only && (best_sc >= 2.5f || best_sc <= -6.0f)) return; // never distort clear wins/losses!
        float eps = exact_only
                        ? 1e-4f
                        : ((std::fabs(best_sc) <= 0.65f) ? 0.55f : 0.35f);
        size_t band = 1;
        while (band < ranked.size() && !ranked[band].is_bound && (best_sc - ranked[band].score) <= eps) {
            if (exact_only) {
                if (best_sc > 0.0f && ranked[band].score <= 0.0f) break;
                if (best_sc == 0.0f && ranked[band].score < 0.0f) break;
            }
            ++band;
        }
        if (band < 2) return;

        auto dl = Clock::now() + std::chrono::milliseconds(exact_only ? 25 : 8);
        int refute_d = std::clamp<int>(ranked[0].depth - 2, 4, 7);
        std::vector<std::pair<float, MoveEval>> scored;
        scored.reserve(band);
        for (size_t i = 0; i < band; ++i) {
            float key;
            if (exact_only) {
                if (best_sc <= 0.0f && w != nullptr && Clock::now() < dl) {
                    key = eval_exact_swindle(*w, me, opp, ranked[i].sq,
                                             static_cast<int32_t>(std::round(best_sc)), empties - 1, topo, dl);
                } else {
                    key = (w != nullptr && Clock::now() < dl)
                              ? eval_horizon_trap(*w, me, opp, ranked[i].sq, ranked[i].score,
                                                  true, empties - 1, refute_d, topo, dl)
                              : eval_trap_poison(me, opp, ranked[i].sq, topo);
                }
            } else {
                // Fast (<0.3ms) tactical trap-gap + anti-draw contempt penalty (zero clock overrun!)
                float p = eval_trap_poison(me, opp, ranked[i].sq, topo);
                float draw_pen = (contempt_discs > 0.0f && std::fabs(ranked[i].score) <= 0.35f) ? -contempt_discs : 0.0f;
                key = ranked[i].score + 0.06f * p + draw_pen;
            }
            scored.push_back({key, ranked[i]});
        }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < band; ++i) ranked[i] = scored[i].second;
    }

private:
    void init_pool(size_t total_threads) {
        size_t n_helpers = (total_threads > 1) ? std::min<size_t>(total_threads - 1, MAX_WORKER_THREADS - 1) : 0;
        pool_threads_.reserve(n_helpers);
        for (size_t i = 0; i < n_helpers; ++i) {
            size_t tid = i + 1;
            pool_threads_.emplace_back([this, tid]() {
                CpuTopology::apply_thread_affinity(cpu_topo().big_cpus, 0);
                uint64_t local_epoch = 0;
                while (true) {
                    void (*fn)(void*, size_t) = nullptr;
                    void* ctx = nullptr;
                    size_t active = 0;
                    {
                        std::unique_lock<std::mutex> lk(pool_mu_);
                        pool_cv_.wait(lk, [&]() { return pool_shutdown_ || job_epoch_ != local_epoch; });
                        if (pool_shutdown_) return;
                        local_epoch = job_epoch_;
                        fn = job_fn_;
                        ctx = job_ctx_;
                        active = job_active_helpers_;
                    }
                    if (tid <= active && fn) {
                        fn(ctx, tid);
                        if (job_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> lk(pool_mu_);
                            done_cv_.notify_one();
                        }
                    }
                }
            });
        }
    }

    void shutdown_pool() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_shutdown_ = true;
        }
        pool_cv_.notify_all();
        for (auto& th : pool_threads_) {
            if (th.joinable()) th.join();
        }
        pool_threads_.clear();
    }

    template <typename Fn>
    void dispatch_pool(size_t n_threads, Fn&& fn) {
        size_t nt = std::clamp<size_t>(n_threads, 1, pool_threads_.size() + 1);
        if (nt <= 1) {
            fn(0);
            return;
        }
        auto trampoline = [](void* ctx, size_t tid) {
            (*static_cast<Fn*>(ctx))(tid);
        };
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            job_fn_ = trampoline;
            job_ctx_ = static_cast<void*>(&fn);
            job_active_helpers_ = nt - 1;
            job_remaining_.store(static_cast<int>(nt - 1), std::memory_order_release);
            ++job_epoch_;
        }
        pool_cv_.notify_all();

        fn(0);

        for (int spin = 0; spin < 256; ++spin) {
            if (job_remaining_.load(std::memory_order_acquire) == 0) return;
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lk(pool_mu_);
        done_cv_.wait(lk, [&]() { return job_remaining_.load(std::memory_order_acquire) == 0; });
    }

    SharedTT shared_tt_;
    std::vector<Worker> workers_;
    std::vector<Worker> ponder_workers_;
    std::vector<std::thread> ponder_threads_;
    std::atomic<bool> ponder_abort_{true};

    std::vector<std::thread> pool_threads_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    uint64_t job_epoch_ = 0;
    size_t job_active_helpers_ = 0;
    std::atomic<int> job_remaining_{0};
    void (*job_fn_)(void*, size_t) = nullptr;
    void* job_ctx_ = nullptr;
    bool pool_shutdown_ = false;

    int mpc_z_override_ = -1;
    bool enable_midgame_trap_ = false;
    float contempt_discs_ = 0.0f;
    uint64_t last_blocked_ = UINT64_MAX;
};

static MoveEval pick_with_stealth(const std::vector<MoveEval>& ranked, int empties, int stealth_mode, std::mt19937& rng) {
    if (stealth_mode == 2) {
        float worst_sc = ranked.back().score;
        std::vector<MoveEval> worst_ties;
        for (const auto& e : ranked) {
            if (std::fabs(e.score - worst_sc) <= 1e-4f) worst_ties.push_back(e);
        }
        std::uniform_int_distribution<size_t> dist(0, worst_ties.size() - 1);
        return worst_ties[dist(rng)];
    }

    if (ranked[0].is_wdl) {
        return ranked[0];
    }

    float best_sc = ranked[0].score;
    std::vector<MoveEval> best_ties;
    for (const auto& e : ranked) {
        if (std::fabs(e.score - best_sc) <= 1e-4f) best_ties.push_back(e);
    }

    bool all_exact = true;
    for (const auto& e : ranked) if (!e.is_exact) { all_exact = false; break; }

    // Safe Close-Win: never discard best move midgame unless overwhelmingly ahead (>= +24);
    // only trim margin to +4..+8 once endgame is mathematically exact!
    // When full-strength, preserve ranked[0] (already trap-maximized among minimax ties).
    if (stealth_mode == 0 || (!all_exact && best_sc < 24.0f) || (all_exact && best_sc < 10.0f)) {
        return ranked[0];
    }

    float lo = all_exact ? 4.0f : 16.0f;
    float hi = all_exact ? 8.0f : 24.0f;

    std::vector<MoveEval> in_band, above_band;
    for (const auto& e : ranked) {
        if (e.score >= lo && e.score <= hi) in_band.push_back(e);
        else if (e.score > hi) above_band.push_back(e);
    }
    if (!in_band.empty()) {
        std::uniform_int_distribution<size_t> dist(0, in_band.size() - 1);
        return in_band[dist(rng)];
    }
    if (!above_band.empty()) {
        return above_band.back();
    }
    std::uniform_int_distribution<size_t> dist(0, best_ties.size() - 1);
    return best_ties[dist(rng)];
}


struct OpeningBook {
    std::vector<uint64_t> keys;
    std::vector<uint8_t> moves;
    std::vector<int16_t> scores;
    uint64_t blocked = 0;
    bool loaded = false;

    bool load(const char* path){
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        char magic[4] = {0};
        uint8_t version = 0;
        uint32_t count = 0;
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "OTHB", 4) != 0 ||
            fread(&version, 1, 1, f) != 1 || version != 1 ||
            fread(&blocked, 8, 1, f) != 1 ||
            fread(&count, 4, 1, f) != 1 || count > 4'000'000u){
            fclose(f);
            return false;
        }
        keys.resize(count);
        moves.resize(count);
        scores.resize(count);
        for (uint32_t i = 0; i < count; ++i){
            if (fread(&keys[i], 8, 1, f) != 1 ||
                fread(&moves[i], 1, 1, f) != 1 ||
                fread(&scores[i], 2, 1, f) != 1){
                fclose(f);
                keys.clear(); moves.clear(); scores.clear();
                return false;
            }
        }
        fclose(f);
        loaded = true;
        return true;
    }

    // Returns the booked square, or 255 when the position is not covered.
    uint8_t probe(uint64_t me, uint64_t opp, uint64_t blk, int32_t& out_score) const {
        if (!loaded || blk != blocked) return 255;
        uint64_t key = hash_book(me, opp);
        auto it = std::lower_bound(keys.begin(), keys.end(), key);
        if (it == keys.end() || *it != key) return 255;
        size_t i = static_cast<size_t>(it - keys.begin());
        out_score = scores[i];
        return moves[i];
    }
};


static inline bool is_known_topology_mask(uint64_t m) {
    return m == 0ULL || m == MASK_4HOLE || m == MASK_OCT12 || m == MASK_CROSS16;
}

static inline std::string sq_to_coord(uint8_t sq) {
    char buf[3] = {static_cast<char>('a' + (sq & 7)), static_cast<char>('1' + (sq >> 3)), 0};
    return std::string(buf);
}

static inline int coord_to_sq(const std::string& s) {
    if (s.size() < 2) return -1;
    int col = (s[0] >= 'A' && s[0] <= 'H') ? (s[0] - 'A') : (s[0] - 'a');
    int row = s[1] - '1';
    if (col < 0 || col > 7 || row < 0 || row > 7) return -1;
    return row * 8 + col;
}