// Standalone CLI for the Generalized Bitboard Reversi / Othello Algorithm Engine
// Build: g++ -O3 -march=native -std=c++17 -pthread engine/othello_cli.cpp -o bin/othello_cli
// Usage:
//   ./bin/othello_cli bench [models/eval_20xu_v5.bin]
//   ./bin/othello_cli bench-deep [models/eval_20xu_v5.bin]
//   ./bin/othello_cli solve <std|4hole|oct12|cross16> [time_ms=1000] [models/eval_20xu_v5.bin] [book1.bin,book2.bin]
//   ./bin/othello_cli selfplay <std|4hole|oct12|cross16> [time_ms=150] [models/eval_20xu_v5.bin] [book1.bin,book2.bin]
//   ./bin/othello_cli perft <std|4hole|oct12|cross16> <depth>

#include "othello_engine.hpp"
#include <iostream>
#include <sstream>

static const char* default_eval_path() {
    if (FILE* f = std::fopen("models/eval_20xu_v5.bin", "rb")) { std::fclose(f); return "models/eval_20xu_v5.bin"; }
    return "models/eval_20xu_v4_hybrid.bin";
}

static uint64_t parse_board_mask(const std::string& name) {
    if (name == "std" || name == "8x8") return 0ULL;
    if (name == "4hole" || name == "4-hole") return MASK_4HOLE;
    if (name == "oct12" || name == "octagon12") return MASK_OCT12;
    if (name == "cross16" || name == "cross-16") return MASK_CROSS16;
    return std::strtoull(name.c_str(), nullptr, 16);
}

static Board init_board(uint64_t blk) {
    Board b;
    b.black = (1ULL << 28) | (1ULL << 35);
    b.white = (1ULL << 27) | (1ULL << 36);
    b.blocked = blk;
    return b;
}

static void print_board(const Board& b) {
    std::printf("  a b c d e f g h\n");
    for (int r = 0; r < 8; ++r) {
        std::printf("%d ", r + 1);
        for (int c = 0; c < 8; ++c) {
            uint64_t bit = 1ULL << (r * 8 + c);
            char ch = '.';
            if (b.blocked & bit) ch = '#';
            else if (b.black & bit) ch = 'X';
            else if (b.white & bit) ch = 'O';
            std::printf("%c ", ch);
        }
        std::printf("\n");
    }
    std::printf("X(Black)=%d  O(White)=%d  Empty=%d  Blocked=%d\n",
                popcnt64(b.black), popcnt64(b.white), b.empty_count(), popcnt64(b.blocked));
}

static uint64_t perft(uint64_t me, uint64_t opp, uint64_t blk, int depth, bool passed = false) {
    if (depth == 0) return 1ULL;
    uint64_t lm = legal_moves_bb(me, opp, blk);
    if (!lm) {
        if (passed) return 1ULL;
        return perft(opp, me, blk, depth - 1, true);
    }
    uint64_t nodes = 0;
    for (uint64_t m = lm; m; m &= m - 1) {
        int sq = ctz64(m);
        uint64_t fl = compute_flips_bb(me, opp, sq);
        nodes += perft(opp ^ fl, me | (1ULL << sq) | fl, blk, depth - 1, false);
    }
    return nodes;
}

static Board gen_pos(uint64_t blk, int target_emp, uint32_t seed) {
    Board b = init_board(blk);
    std::mt19937 rng(seed);
    int side = BLACK;
    while (b.empty_count() > target_emp) {
        uint64_t leg = legal_for(b, side);
        if (!leg) {
            side = -side;
            leg = legal_for(b, side);
            if (!leg) break;
        }
        std::vector<int> ms;
        for (uint64_t m = leg; m; m &= m - 1) ms.push_back(ctz64(m));
        b = apply_move_board(b, side, ms[rng() % ms.size()]);
        side = -side;
    }
    return b;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage:\n"
                    "  othello_cli bench [eval_bin]\n"
                    "  othello_cli solve <std|4hole|oct12|cross16> [time_ms] [eval_bin] [book_bin]\n"
                    "  othello_cli selfplay <std|4hole|oct12|cross16> [time_ms] [eval_bin] [book_bin]\n"
                    "  othello_cli perft <std|4hole|oct12|cross16> <depth>\n");
        return 0;
    }
    std::string cmd = argv[1];

    if (cmd == "perft") {
        uint64_t blk = parse_board_mask(argc >= 3 ? argv[2] : "std");
        int depth = (argc >= 4) ? std::atoi(argv[3]) : 6;
        Board b = init_board(blk);
        auto t0 = Clock::now();
        uint64_t n = perft(b.black, b.white, b.blocked, depth);
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("perft(blk=0x%016llx, d=%d) = %llu nodes (%.3fs, %.2f MNPS)\n",
                    (unsigned long long)blk, depth, (unsigned long long)n, sec,
                    sec > 0 ? (n / 1e6 / sec) : 0.0);
        return 0;
    }

    if (cmd == "bench" || cmd == "bench-deep") {
        const char* eval_path = (argc >= 3) ? argv[2] : default_eval_path();
        int nb = load_pattern_eval_file(eval_path);
        std::printf("Loaded %s -> boards=%d | active_threads=%d | tt_buckets=%zu (%zu MB)\n",
                    eval_path, nb, cpu_topo().effective_search_threads(),
                    cpu_topo().shared_tt_buckets, (cpu_topo().shared_tt_buckets * sizeof(TTBucket)) >> 20);
        struct Case { const char* name; Board b; int budget; bool wdl; };
        std::vector<Case> cases;
        if (cmd == "bench") {
            cases = {
                {"4H_mid44",  gen_pos(MASK_4HOLE,   44, 101), 1200, false},
                {"Oct_mid38", gen_pos(MASK_OCT12,   38, 202), 1200, false},
                {"C16_mid34", gen_pos(MASK_CROSS16, 34, 303), 1200, false},
                {"4H_ex20",   gen_pos(MASK_4HOLE,   20, 404), 3500, true},
                {"Oct_ex20",  gen_pos(MASK_OCT12,   20, 505), 3500, true},
                {"C16_ex20",  gen_pos(MASK_CROSS16, 20, 606), 3500, true},
            };
        } else {
            cases = {
                {"4H_mid44",  gen_pos(MASK_4HOLE,   44, 101), 1000, false},
                {"Oct_mid38", gen_pos(MASK_OCT12,   38, 202), 1000, false},
                {"C16_mid34", gen_pos(MASK_CROSS16, 34, 303), 1000, false},
                {"4H_ex22",   gen_pos(MASK_4HOLE,   22, 707), 7000, true},
                {"Oct_ex22",  gen_pos(MASK_OCT12,   22, 808), 7000, true},
                {"C16_ex24",  gen_pos(MASK_CROSS16, 24, 909), 7000, true},
            };
        }
        ParallelSolver solver;
        uint64_t tot_nodes = 0;
        long long tot_ms = 0;
        for (const auto& c : cases) {
            int side = legal_for(c.b, BLACK) ? BLACK : WHITE;
            uint64_t nodes = 0;
            auto t0 = Clock::now();
            auto res = solver.solve(c.b, side, c.budget, &nodes, false, c.wdl);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            tot_nodes += nodes;
            tot_ms += ms;
            double mnps = ms > 0 ? (double)nodes / (ms * 1000.0) : 0.0;
            std::printf("  %-10s emp=%2d -> %-2s %s%-2d sc=%+5.1f ms=%4lld nodes=%9llu MNPS=%5.2f\n",
                        c.name, c.b.empty_count(),
                        res.empty() ? "--" : sq_to_coord(res[0].sq).c_str(),
                        res.empty() ? "?" : (res[0].is_wdl ? "W" : (res[0].is_exact ? "EX" : "D")),
                        res.empty() ? 0 : (int)res[0].depth,
                        res.empty() ? 0.0f : res[0].score,
                        (long long)ms, (unsigned long long)nodes, mnps);
        }
        std::printf("TOTAL: ms=%lld nodes=%llu avg_MNPS=%.2f\n",
                    tot_ms, (unsigned long long)tot_nodes,
                    tot_ms > 0 ? (double)tot_nodes / (tot_ms * 1000.0) : 0.0);
        return 0;
    }

    if (cmd == "solve" || cmd == "selfplay") {
        uint64_t blk = parse_board_mask(argc >= 3 ? argv[2] : "cross16");
        int time_ms = (argc >= 4) ? std::atoi(argv[3]) : (cmd == "solve" ? 1000 : 150);
        const char* eval_path = (argc >= 5) ? argv[4] : default_eval_path();
        std::string book_spec = (argc >= 6) ? argv[5] : "models/4hole_v5.bin,models/oct12_v5.bin,models/cross_v5.bin";
        int nb = load_pattern_eval_file(eval_path);
        std::vector<OpeningBook> books;
        size_t total_bk_entries = 0;
        if (book_spec != "none" && !book_spec.empty()) {
            std::stringstream ss(book_spec);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok.empty() || tok == "none") continue;
                OpeningBook bk;
                if (bk.load(tok.c_str())) {
                    total_bk_entries += bk.keys.size();
                    books.push_back(std::move(bk));
                }
            }
        }
        std::printf("Eval=%s (boards=%d) | Books=%zu (%zu entries)\n",
                    eval_path, nb, books.size(), total_bk_entries);

        Board b = init_board(blk);
        ParallelSolver solver;
        if (cmd == "solve") {
            print_board(b);
            uint64_t nodes = 0;
            auto t0 = Clock::now();
            auto res = solver.solve(b, BLACK, time_ms, &nodes, false, true);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            for (size_t i = 0; i < std::min<size_t>(5, res.size()); ++i) {
                std::printf("  #%zu %s %s%d score=%+.2f%s\n", i + 1, sq_to_coord(res[i].sq).c_str(),
                            res[i].is_wdl ? "WDL" : (res[i].is_exact ? "EX" : "D"), (int)res[i].depth,
                            res[i].score, res[i].is_bound ? " (bound)" : "");
            }
            std::printf("Solved in %lld ms | %llu nodes (%.2f MNPS)\n",
                        (long long)ms, (unsigned long long)nodes,
                        ms > 0 ? (double)nodes / (ms * 1000.0) : 0.0);
            return 0;
        }

        // Full selfplay game
        int side = BLACK, ply = 0;
        while (!is_game_over_board(b)) {
            uint64_t leg = legal_for(b, side);
            if (!leg) { side = -side; continue; }
            uint64_t me = (side == BLACK) ? b.black : b.white;
            uint64_t opp = (side == BLACK) ? b.white : b.black;
            uint8_t chosen = 255;
            const char* tag = "BK";
            float sc = 0.0f;
            int dep = 0;
            for (const auto& bk : books) {
                if (bk.loaded && bk.blocked == b.blocked) {
                    int32_t bsc = 0;
                    uint8_t bsq = bk.probe(me, opp, b.blocked, bsc);
                    if (bsq < 64 && ((leg >> bsq) & 1)) {
                        chosen = bsq;
                        sc = static_cast<float>(bsc);
                        break;
                    }
                }
            }
            if (chosen >= 64) {
                auto res = solver.solve(b, side, time_ms, nullptr, false, true);
                chosen = res[0].sq;
                sc = res[0].score;
                dep = res[0].depth;
                tag = res[0].is_wdl ? "WDL" : (res[0].is_exact ? "EX" : "D");
            }
            ++ply;
            std::printf("Ply %2d [%c] emp=%2d -> %s (%s%d sc=%+.1f)\n",
                        ply, side == BLACK ? 'X' : 'O', b.empty_count(),
                        sq_to_coord(chosen).c_str(), tag, dep, sc);
            b = apply_move_board(b, side, chosen);
            side = -side;
        }
        std::printf("\n=== FINAL BOARD ===\n");
        print_board(b);
        return 0;
    }

    std::printf("Unknown command: %s\n", cmd.c_str());
    return 1;
}
