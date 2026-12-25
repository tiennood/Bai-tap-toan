#include "../engine/othello_engine.hpp"
#include <cstdio>
#include <random>

static uint64_t ref_legal(uint64_t me, uint64_t opp, uint64_t blk) {
    uint64_t emp = ~(me | opp | blk), m = 0;
    for (int d = 0; d < 8; ++d) {
        uint64_t t = shift_dir(me, d) & opp;
        for (int k = 0; k < 5; ++k) t |= shift_dir(t, d) & opp;
        m |= shift_dir(t, d) & emp;
    }
    return m;
}
static uint64_t ref_flips(uint64_t me, uint64_t opp, int sq) {
    uint64_t mv = 1ULL << sq, fl = 0;
    for (int d = 0; d < 8; ++d) {
        uint64_t ray = 0, cur = shift_dir(mv, d);
        while (cur & opp) { ray |= cur; cur = shift_dir(cur, d); }
        if (cur & me) fl |= ray;
    }
    return fl;
}

int main(int argc, char** argv) {
    std::mt19937_64 rng(999999);
    uint64_t masks[4] = {0, MASK_4HOLE, MASK_OCT12, MASK_CROSS16};
    for (int i = 0; i < 1000000; ++i) {
        uint64_t blk = masks[i & 3];
        uint64_t a = rng() & ~blk, b = rng() & ~blk & ~a;
        if (legal_moves_bb(a, b, blk) != ref_legal(a, b, blk)) { printf("LEGAL MISMATCH at %d\n", i); return 1; }
        int sq = static_cast<int>(rng() & 63);
        if (compute_flips_bb(a, b, sq) != ref_flips(a, b, sq)) { printf("FLIPS MISMATCH at %d sq=%d\n", i, sq); return 2; }
    }
    printf("BIT-EXACT SIMD MOVES/FLIPS 1,000,000 POSITIONS: 0 MISMATCHES (PASS!)\n");

    const char* eval_path = (argc >= 2) ? argv[1] : "models/eval_20xu_v4_hybrid.bin";
    if (load_pattern_eval_file(eval_path) == 3) {
        Topology topos[3] = {
            Topology::build(MASK_4HOLE),
            Topology::build(MASK_OCT12),
            Topology::build(MASK_CROSS16)
        };
        const TrainedBoardEval* pes[3] = {
            g_pat_bank.find(MASK_4HOLE),
            g_pat_bank.find(MASK_OCT12),
            g_pat_bank.find(MASK_CROSS16)
        };
        int pext_active = 0;
        for (int bi = 0; bi < 3; ++bi) {
            for (int p = 0; p < pes[bi]->n_pats; ++p)
                for (int si = 0; si < pes[bi]->n_syms[p]; ++si)
                    if (pes[bi]->pext_ok[p][si]) ++pext_active;
        }
        for (int i = 0; i < 1000000; ++i) {
            int bi = i % 3;
            uint64_t blk = topos[bi].blocked;
            uint64_t a = rng() & ~blk, b = rng() & ~blk & ~a;
            uint64_t empty = ~(a | b | blk);
            int emp = popcnt64(empty);
            uint64_t mm = legal_moves_bb(a, b, blk);
            uint64_t om = legal_moves_bb(b, a, blk);
            int32_t v_fast = pes[bi]->eval_discs_x16(a, b, mm, om, topos[bi], empty, emp);
            int32_t v_ref  = pes[bi]->eval_discs_x16_scalar(a, b, mm, om, topos[bi], empty, emp);
            if (v_fast != v_ref) {
                printf("PEXT EVAL MISMATCH at %d bi=%d fast=%d ref=%d\n", i, bi, v_fast, v_ref);
                return 3;
            }
        }
        printf("BIT-EXACT BMI2 PEXT N-TUPLE 1,000,000 POSITIONS (luts=%d, bmi2=%d): 0 MISMATCHES (PASS!)\n",
               pext_active,
#if defined(__BMI2__)
               1
#else
               0
#endif
        );
    } else {
        printf("SKIP PEXT eval check (model not found at %s)\n", eval_path);
    }
    return 0;
}
