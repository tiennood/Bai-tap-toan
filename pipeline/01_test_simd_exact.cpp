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
int main() {
    std::mt19937_64 rng(999999);
    uint64_t masks[4] = {0, MASK_4HOLE, MASK_OCT12, MASK_CROSS16};
    for (int i = 0; i < 1000000; ++i) {
        uint64_t blk = masks[i & 3];
        uint64_t a = rng() & ~blk, b = rng() & ~blk & ~a;
        if (legal_moves_bb(a, b, blk) != ref_legal(a, b, blk)) { printf("LEGAL MISMATCH at %d\n", i); return 1; }
        int sq = static_cast<int>(rng() & 63);
        if (compute_flips_bb(a, b, sq) != ref_flips(a, b, sq)) { printf("FLIPS MISMATCH at %d sq=%d\n", i, sq); return 2; }
    }
    printf("BIT-EXACT 1,000,000 RANDOM POSITIONS: 0 MISMATCHES (PASS!)\n");
    return 0;
}
