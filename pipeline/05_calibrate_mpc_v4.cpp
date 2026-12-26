// Empirical Multi-ProbCut (MPC) Calibration for eval_20xu_v4.bin (16 threads)
// Measures exact OLS (a, b, sigma) of v_deep = a * v_shallow + b + eps per board x 4 game stages x depth pair
// Outputs ready-to-embed C++ const tables for othello_core.cpp!

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <random>
#include <algorithm>

#define main othello_core_unused_main
#include "../engine/othello_engine.hpp"
#undef main

struct PairSpec { int d_deep; int d_shal; };
static const PairSpec PAIRS[6] = {
    {4, 1}, {5, 1}, {6, 2}, {7, 3}, {8, 4}, {9, 3}
};

struct RegStat {
    double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    void add(double x, double y) { n += 1; sx += x; sy += y; sxx += x*x; syy += y*y; sxy += x*y; }
    void merge(const RegStat& o) { n += o.n; sx += o.sx; sy += o.sy; sxx += o.sxx; syy += o.syy; sxy += o.sxy; }
    void solve(double& a, double& b, double& sig) const {
        if (n < 20) { a = 1.0; b = 0.0; sig = 120.0; return; }
        double mx = sx / n, my = sy / n;
        double vx = sxx - n * mx * mx;
        double cxy = sxy - n * mx * my;
        a = (vx > 1e-6) ? std::clamp(cxy / vx, 0.70, 1.30) : 1.0;
        b = 0.0; // exact zero-sum antisymmetric eval -> b = 0!
        double sse = syy - 2.0 * a * sxy + a * a * sxx;
        sig = std::sqrt(std::max(1.0, sse / n));
    }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v5.bin";
    const char* out_cfg   = (argc >= 3) ? argv[2] : nullptr;
    PatternEvalBank ev_v4;
    if (ev_v4.load(eval_path) != 3) { printf("FAIL load %s\n", eval_path); return 1; }

    uint64_t blks[3] = {0x0042000000004200ULL, 0xC3810000000081C3ULL, 0xC3C300000000C3C3ULL};
    const char* names[3] = {"4-Hole", "Octagon-12", "Cross-16"};
    const int max_emp[3] = {56, 48, 44};

    printf("=== CALIBRATING MPC (a, sigma in raw 1/14-disc units) ON %s ===\n", eval_path);
    // Print C++ struct table format directly!
    double out_a[3][4][6]{};
    double out_s[3][4][6]{};

    for (int bi = 0; bi < 3; ++bi) {
        Topology topo = Topology::build(blks[bi]);
        RegStat stats[4][6]; // 4 stage buckets (0=early..3=late midgame) x 6 depth pairs
        std::mutex mu;
        std::vector<std::thread> ths;
        int n_th = 8;
        if (const char* et = std::getenv("OTHELLO_THREADS")) n_th = std::clamp(std::atoi(et), 1, 16);
        int games_per_th = std::max(1, (288 + n_th - 1) / n_th);
        for (int t = 0; t < n_th; ++t) ths.emplace_back([&, t]() {
            Worker w;
            std::mt19937_64 rng(444444ULL + bi * 1000 + t);
            RegStat loc[4][6];
            std::atomic<bool> ab{false};
            tl_pat_bank = &ev_v4;
            for (int g = 0; g < games_per_th; ++g) {
                uint64_t b = (1ULL<<28)|(1ULL<<35), wh = (1ULL<<27)|(1ULL<<36);
                int side = BLACK;
                int rand_p = 3 + (int)(rng() % 7);
                for (int ply = 0; ply < 64; ++ply) {
                    uint64_t me = side==BLACK?b:wh, op = side==BLACK?wh:b;
                    uint64_t lm = legal_moves_bb(me, op, blks[bi]);
                    if (!lm) { if (!legal_moves_bb(op, me, blks[bi])) break; side = -side; continue; }
                    int emp = popcnt64(~(me | op | blks[bi]));
                    if (ply >= rand_p && emp >= 15 && emp <= max_emp[bi] - 4 && (rng() % 3 == 0)) {
                        int stg = std::clamp(3 - ((emp - 15) * 4) / (max_emp[bi] - 14), 0, 3);
                        w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
                        // Sample all 6 depth pairs at this position!
                        int v_sh[5] = {0};
                        for (int ds = 1; ds <= 4; ++ds) {
                            v_sh[ds] = w.negamax(me, op, (int8_t)ds, -INF, INF, false, topo, ab, false, true);
                        }
                        for (int pi = 0; pi < 6; ++pi) {
                            if (PAIRS[pi].d_deep >= emp - 1) continue;
                            int vd = w.negamax(me, op, (int8_t)PAIRS[pi].d_deep, -INF, INF, false, topo, ab, false, true);
                            int vs = v_sh[PAIRS[pi].d_shal];
                            if (std::abs(vd) < 30000 && std::abs(vs) < 30000) {
                                loc[stg][pi].add((double)vs, (double)vd);
                                loc[stg][pi].add((double)-vs, (double)-vd);
                            }
                        }
                    }
                    int ms[36], nm = 0; for (uint64_t m = lm; m; m &= m - 1) ms[nm++] = ctz64(m);
                    int sq = ms[0];
                    if (ply < rand_p) sq = ms[rng() % nm];
                    else {
                        int best_sc = -INF - 1; int a = -INF, be = INF;
                        w.deadline = Clock::now() + std::chrono::hours(1); w.aborted = false;
                        for (int i = 0; i < nm; ++i) {
                            uint64_t fl = compute_flips_bb(me, op, ms[i]);
                            int sc = -w.negamax(op ^ fl, me | (1ULL<<ms[i]) | fl, 3, -be, -a, false, topo, ab, false, true);
                            if (sc > best_sc) { best_sc = sc; sq = ms[i]; }
                            if (sc > a) a = sc;
                        }
                    }
                    uint64_t fl = compute_flips_bb(me, op, sq);
                    if (side==BLACK) { b|=(1ULL<<sq)|fl; wh^=fl; } else { wh|=(1ULL<<sq)|fl; b^=fl; }
                    side = -side;
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            for (int stg = 0; stg < 4; ++stg)
                for (int pi = 0; pi < 6; ++pi) stats[stg][pi].merge(loc[stg][pi]);
        });
        for (auto& th : ths) th.join();

        printf("\n=== %s ===\n", names[bi]);
        for (int pi = 0; pi < 6; ++pi) {
            printf("  d=%d->%d:", PAIRS[pi].d_deep, PAIRS[pi].d_shal);
            for (int stg = 0; stg < 4; ++stg) {
                double a, b, sig; stats[stg][pi].solve(a, b, sig);
                out_a[bi][stg][pi] = a; out_s[bi][stg][pi] = sig;
                printf("  s%d(N=%4d a=%.2f sig=%5.1f[%.1fd])", stg, (int)(stats[stg][pi].n/2), a, sig, sig/14.0);
            }
            printf("\n");
        }
    }

    printf("\n// C++ MPC table [board 0=4H,1=O12,2=C16][stage 0..3][pair 0..5: (4->1,5->1,6->2,7->3,8->4,9->3)]\n");
    printf("static constexpr int16_t MPC_A_X256[3][4][6] = {\n");
    for (int bi = 0; bi < 3; ++bi) {
        printf("  {\n");
        for (int stg = 0; stg < 4; ++stg) {
            printf("    {");
            for (int pi = 0; pi < 6; ++pi) printf("%d%s", (int)std::round(out_a[bi][stg][pi] * 256.0), pi < 5 ? ", " : "");
            printf("}%s\n", stg < 3 ? "," : "");
        }
        printf("  }%s\n", bi < 2 ? "," : "");
    }
    printf("};\n");
    printf("static constexpr int16_t MPC_SIGMA[3][4][6] = {\n");
    for (int bi = 0; bi < 3; ++bi) {
        printf("  {\n");
        for (int stg = 0; stg < 4; ++stg) {
            printf("    {");
            for (int pi = 0; pi < 6; ++pi) printf("%d%s", (int)std::round(out_s[bi][stg][pi]), pi < 5 ? ", " : "");
            printf("}%s\n", stg < 3 ? "," : "");
        }
        printf("  }%s\n", bi < 2 ? "," : "");
    }
    printf("};\n");
    if (out_cfg && out_cfg[0]) {
        MpcProfile mp = MpcProfile::defaults(ev_v4.boards[0].model_version >= 5);
        MpcProfile prev;
        if (prev.load_file(out_cfg)) {
            for (int bi = 0; bi < 3; ++bi) mp.z[bi] = prev.z[bi];
        }
        for (int bi = 0; bi < 3; ++bi)
            for (int stg = 0; stg < 4; ++stg)
                for (int pi = 0; pi < 6; ++pi) {
                    mp.a[bi][stg][pi] = static_cast<int16_t>(std::clamp<int>((int)std::round(out_a[bi][stg][pi] * 256.0), 128, 384));
                    mp.sigma[bi][stg][pi] = static_cast<int16_t>(std::clamp<int>((int)std::round(out_s[bi][stg][pi]), 5, 400));
                }
        if (mp.save_file(out_cfg)) {
            printf("SAVED runtime MPC profile -> %s (Z=%d,%d,%d)\n", out_cfg, mp.z[0], mp.z[1], mp.z[2]);
        } else {
            printf("ERROR saving MPC profile to %s\n", out_cfg);
            return 2;
        }
    }
    return 0;
}
