// Minimal line-protocol solver worker for isolated equal-time H2H A/B testing.
// Compiles cleanly against both frozen `main` and upgraded `feat/engine-v5` headers
// via -DENGINE_HEADER="...".
#ifdef USE_BASELINE_HEADER
#include "../bin/baseline/othello_engine_main.hpp"
#else
#include "../engine/othello_engine.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    setvbuf(stdout, nullptr, _IONBF, 0);

    OpeningBook book;
    bool has_book = false;
    std::unique_ptr<ParallelSolver> solver;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            break;
        } else if (cmd == "INIT") {
            std::string eval_path, book_path;
            iss >> eval_path >> book_path;
            int nb = 0;
            if (!eval_path.empty() && eval_path != "none") {
                nb = load_pattern_eval_file(eval_path.c_str());
            }
            has_book = false;
            if (!book_path.empty() && book_path != "none") {
                has_book = book.load(book_path.c_str());
            }
            solver = std::make_unique<ParallelSolver>();
            std::printf("READY boards=%d book=%d threads=%d tt_mb=%zu\n",
                        nb, has_book ? 1 : 0,
                        cpu_topo().effective_search_threads(),
                        (cpu_topo().shared_tt_buckets * sizeof(TTBucket)) >> 20);
        } else if (cmd == "CLEAR") {
#ifdef USE_BASELINE_HEADER
            solver = std::make_unique<ParallelSolver>();
#else
            if (solver) solver->clear_tt();
            else solver = std::make_unique<ParallelSolver>();
#endif
            std::printf("OK\n");
        } else if (cmd == "GO") {
            std::string b_hex, w_hex, blk_hex;
            int side = BLACK, time_ms = 500, allow_wdl = 1, use_book = 0;
            iss >> b_hex >> w_hex >> blk_hex >> side >> time_ms >> allow_wdl >> use_book;
            Board bd;
            bd.black = std::strtoull(b_hex.c_str(), nullptr, 16);
            bd.white = std::strtoull(w_hex.c_str(), nullptr, 16);
            bd.blocked = std::strtoull(blk_hex.c_str(), nullptr, 16);
            uint64_t leg = legal_for(bd, side);
            if (!leg) {
                std::printf("BEST -1 0 0 0 0.0 0 0 0\n");
                continue;
            }
            if (popcnt64(leg) == 1) {
                std::printf("BEST %d 0 0 0 0.0 0 0 0\n", ctz64(leg));
                continue;
            }
            uint64_t me = (side == BLACK) ? bd.black : bd.white;
            uint64_t opp = (side == BLACK) ? bd.white : bd.black;
            if (use_book && has_book) {
                int32_t bsc = 0;
                uint8_t bsq = book.probe(me, opp, bd.blocked, bsc);
                if (bsq < 64 && ((leg >> bsq) & 1ULL)) {
                    std::printf("BEST %d 0 0 0 %.2f 0 0 1\n", (int)bsq, (double)bsc);
                    continue;
                }
            }
            if (!solver) solver = std::make_unique<ParallelSolver>();
            uint64_t nodes = 0;
            auto t0 = Clock::now();
            auto res = solver->solve(bd, side, time_ms, &nodes, false, allow_wdl != 0);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            if (res.empty()) {
                std::printf("BEST %d 0 0 0 0.0 %llu %lld 0\n", ctz64(leg),
                            (unsigned long long)nodes, (long long)ms);
            } else {
                std::printf("BEST %d %d %d %d %.3f %llu %lld 0\n",
                            (int)res[0].sq, (int)res[0].depth,
                            res[0].is_exact ? 1 : 0, res[0].is_wdl ? 1 : 0,
                            (double)res[0].score, (unsigned long long)nodes, (long long)ms);
            }
        }
    }
    return 0;
}
