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

    std::vector<OpeningBook> books;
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
            std::string eval_path, book_spec;
            iss >> eval_path >> book_spec;
            int nb = 0;
            if (!eval_path.empty() && eval_path != "none") {
                nb = load_pattern_eval_file(eval_path.c_str());
            }
            books.clear();
            if (!book_spec.empty() && book_spec != "none") {
                std::stringstream bss(book_spec);
                std::string bp;
                while (std::getline(bss, bp, ',')) {
                    if (bp.empty() || bp == "none") continue;
                    OpeningBook bk;
                    if (bk.load(bp.c_str())) books.push_back(std::move(bk));
                }
            }
            solver = std::make_unique<ParallelSolver>();
            std::printf("READY boards=%d book=%zu threads=%d tt_mb=%zu\n",
                        nb, books.size(),
                        cpu_topo().effective_search_threads(),
                        (cpu_topo().shared_tt_buckets * sizeof(TTBucket)) >> 20);
        } else if (cmd == "SET_SHARP") {
            int on = 0;
            float cont = 0.35f;
            iss >> on;
            if (!(iss >> cont)) cont = on ? 0.35f : 0.0f;
#ifndef USE_BASELINE_HEADER
            if (!solver) solver = std::make_unique<ParallelSolver>();
            solver->set_midgame_trap(on != 0);
            solver->set_contempt(on ? cont : 0.0f);
#endif
            std::printf("OK\n");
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
            if (use_book && !books.empty()) {
                for (const auto& bk : books) {
                    int32_t bsc = 0;
                    uint8_t bsq = bk.probe(me, opp, bd.blocked, bsc);
                    if (bsq < 64 && ((leg >> bsq) & 1ULL)) {
                        std::printf("BEST %d 0 0 0 %.2f 0 0 1\n", (int)bsq, (double)bsc);
                        goto next_cmd;
                    }
                }
            }
            if (!solver) solver = std::make_unique<ParallelSolver>();
            {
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
            next_cmd:;
        }
    }
    return 0;
}
