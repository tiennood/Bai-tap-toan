#!/usr/bin/env python3
"""Isolated equal-time head-to-head arena between two Othello engine worker binaries.

Each engine runs in its own persistent OS process (zero shared globals/TT/thread contention).
Plays color-swapped pairs from completely unseen randomized openings, verifies move legality,
tracks exact endgame flips (ex_flip), average midgame depth, MNPS, and Elo (+/- 95% CI).
"""

import argparse
import math
import os
import random
import subprocess
import sys
import time

NOT_A = 0xFEFEFEFEFEFEFEFE
NOT_H = 0x7F7F7F7F7F7F7F7F
FULL64 = 0xFFFFFFFFFFFFFFFF

BOARDS = {
    "4hole":   ("4-Hole",     0x0042000000004200),
    "oct12":   ("Octagon-12", 0xC3810000000081C3),
    "cross16": ("Cross-16",   0xC3C300000000C3C3),
}

def shift_dir(bits: int, d: int) -> int:
    if d == 0: return ((bits & NOT_H) << 1) & FULL64
    if d == 1: return (bits & NOT_A) >> 1
    if d == 2: return (bits << 8) & FULL64
    if d == 3: return bits >> 8
    if d == 4: return ((bits & NOT_H) << 9) & FULL64
    if d == 5: return ((bits & NOT_A) << 7) & FULL64
    if d == 6: return (bits & NOT_H) >> 7
    return (bits & NOT_A) >> 9

def legal_moves(me: int, opp: int, blk: int) -> int:
    emp = (~(me | opp | blk)) & FULL64
    m = 0
    for d in range(8):
        t = shift_dir(me, d) & opp
        for _ in range(5):
            t |= shift_dir(t, d) & opp
        m |= shift_dir(t, d) & emp
    return m

def compute_flips(me: int, opp: int, sq: int) -> int:
    mv = 1 << sq
    fl = 0
    for d in range(8):
        ray = 0
        cur = shift_dir(mv, d)
        while cur & opp:
            ray |= cur
            cur = shift_dir(cur, d)
        if cur & me:
            fl |= ray
    return fl

def gen_openings(blk: int, n_pairs: int, plies: int, seed: int):
    rng = random.Random(seed)
    seen = set()
    ops = []
    while len(ops) < n_pairs:
        b = (1 << 28) | (1 << 35)
        w = (1 << 27) | (1 << 36)
        side = 1
        ok = True
        for _ in range(plies):
            me, op = (b, w) if side == 1 else (w, b)
            lm = legal_moves(me, op, blk)
            if lm == 0:
                side = -side
                me, op = op, me
                lm = legal_moves(me, op, blk)
                if lm == 0:
                    ok = False
                    break
            ms = [sq for sq in range(64) if (lm >> sq) & 1]
            sq = rng.choice(ms)
            fl = compute_flips(me, op, sq)
            if side == 1:
                b |= (1 << sq) | fl
                w ^= fl
            else:
                w |= (1 << sq) | fl
                b ^= fl
            side = -side
        if ok and (b, w, side) not in seen:
            seen.add((b, w, side))
            ops.append((b, w, side))
    return ops

class WorkerProc:
    def __init__(self, exe: str, eval_path: str, book_path: str, threads: int = 0, sharp: bool = False, contempt: float = 0.35):
        env = os.environ.copy()
        if threads > 0:
            env["OTHELLO_THREADS"] = str(threads)
        self.proc = subprocess.Popen(
            [exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.send(f"INIT {eval_path} {book_path}")
        line = self.recv()
        if not line.startswith("READY"):
            raise RuntimeError(f"Worker {exe} init failed: {line!r}")
        self.banner = line
        if sharp:
            self.send(f"SET_SHARP 1 {contempt:.3f}")
            r = self.recv()
            if r != "OK":
                raise RuntimeError(f"SET_SHARP failed: {r!r}")

    def send(self, msg: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(msg + "\n")
        self.proc.stdin.flush()

    def recv(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker EOF. stderr={err!r}")
        return line.strip()

    def clear(self):
        self.send("CLEAR")
        r = self.recv()
        if r != "OK":
            raise RuntimeError(f"CLEAR failed: {r!r}")

    def go(self, b: int, w: int, blk: int, side: int, time_ms: int, allow_wdl: int, use_book: int):
        self.send(f"GO {b:016x} {w:016x} {blk:016x} {side} {time_ms} {allow_wdl} {use_book}")
        parts = self.recv().split()
        if len(parts) != 9 or parts[0] != "BEST":
            raise RuntimeError(f"Bad BEST line: {parts!r}")
        return (
            int(parts[1]),   # sq
            int(parts[2]),   # depth
            int(parts[3]),   # is_exact
            int(parts[4]),   # is_wdl
            float(parts[5]), # score
            int(parts[6]),   # nodes
            int(parts[7]),   # ms
            int(parts[8]),   # is_book
        )

    def close(self):
        try:
            self.send("QUIT")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

def elo_and_ci(w: int, d: int, l: int):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0
    p = (w + 0.5 * d) / n
    p_clamped = max(0.002, min(0.998, p))
    elo = -400.0 * math.log10(1.0 / p_clamped - 1.0)
    var = (w * (1.0 - p) ** 2 + d * (0.5 - p) ** 2 + l * (0.0 - p) ** 2) / n
    se = math.sqrt(var / n)
    p_lo = max(0.002, min(0.998, p - 1.96 * se))
    p_hi = max(0.002, min(0.998, p + 1.96 * se))
    elo_lo = -400.0 * math.log10(1.0 / p_lo - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / p_hi - 1.0)
    return elo, 0.5 * (elo_hi - elo_lo)

def sprt_llr(w: int, d: int, l: int, elo0: float, elo1: float) -> float:
    """Standard Wald Trinomial SPRT Log-Likelihood Ratio (Fishtest / Cutechess formula)."""
    n = w + d + l
    if n == 0 or (w == 0 and l == 0):
        return 0.0
    p_w = max(1e-6, w / n)
    p_d = max(1e-6, d / n)
    p_l = max(1e-6, l / n)
    # Match empirical score variance to logistic expected score at elo0 vs elo1
    s = p_w + 0.5 * p_d
    var = p_w * (1.0 - s) ** 2 + p_d * (0.5 - s) ** 2 + p_l * (0.0 - s) ** 2
    if var < 1e-6:
        return 0.0
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    return n * (s1 - s0) * (2.0 * s - s0 - s1) / (2.0 * var)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engA", required=True, help="Candidate worker exe")
    ap.add_argument("--engB", required=True, help="Baseline worker exe")
    ap.add_argument("--evalA", default="models/eval_20xu_v4_hybrid.bin")
    ap.add_argument("--evalB", default="models/eval_20xu_v4_hybrid.bin")
    ap.add_argument("--bookA", default="none")
    ap.add_argument("--bookB", default="none")
    ap.add_argument("--boards", default="4hole,oct12,cross16")
    ap.add_argument("--pairs", type=int, default=10, help="Opening pairs per board (x2 games)")
    ap.add_argument("--plies", type=int, default=6, help="Random opening plies")
    ap.add_argument("--time-ms", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--use-book", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="Cap CPU threads per worker for cool laptop runs (0=auto)")
    ap.add_argument("--sharpA", action="store_true", help="Enable Sharp Anti-Draw Contempt + Root Trap-Gap on A")
    ap.add_argument("--sharpB", action="store_true", help="Enable Sharp Anti-Draw Contempt + Root Trap-Gap on B")
    ap.add_argument("--contemptA", type=float, default=0.35)
    ap.add_argument("--contemptB", type=float, default=0.35)
    ap.add_argument("--sprt", default="", help="Optional SPRT bounds 'elo0,elo1' (e.g. '0,40') for early stopping")
    args = ap.parse_args()

    sprt_bounds = None
    if args.sprt:
        parts = [float(x.strip()) for x in args.sprt.split(",")]
        if len(parts) == 2 and parts[1] > parts[0]:
            sprt_bounds = (parts[0], parts[1], -2.9444, 2.9444) # alpha=beta=0.05

    wA = WorkerProc(args.engA, args.evalA, args.bookA, args.threads, args.sharpA, args.contemptA)
    wB = WorkerProc(args.engB, args.evalB, args.bookB, args.threads, args.sharpB, args.contemptB)
    print(f"Engine A: {args.engA} | {wA.banner} | sharp={int(args.sharpA)}({args.contemptA:.2f})")
    print(f"Engine B: {args.engB} | {wB.banner} | sharp={int(args.sharpB)}({args.contemptB:.2f})")
    print(f"Time={args.time_ms}ms/move | Pairs/board={args.pairs} ({args.pairs*2} games/board) | Plies={args.plies} | Seed={args.seed} | Threads={args.threads or 'auto'} | SPRT={args.sprt or 'OFF'}")
    sys.stdout.flush()

    totW = totD = totL = 0
    totDisc = 0
    totExTotA = totExFlipA = 0
    totExTotB = totExFlipB = 0
    t_start = time.time()
    sprt_stopped = False

    try:
        board_keys = [k.strip() for k in args.boards.split(",")]
        # Interleave rounds across boards when SPRT is active so early stopping balances all 3 boards!
        if sprt_bounds:
            ops_by_b = {bk: gen_openings(BOARDS[bk][1], args.pairs, args.plies, args.seed + bi * 1009)
                        for bi, bk in enumerate(board_keys)}
            b_stats = {bk: [0, 0, 0, 0] for bk in board_keys} # W, D, L, disc
            for pi in range(args.pairs):
                for bk in board_keys:
                    bname, blk = BOARDS[bk]
                    b0, w0, side0 = ops_by_b[bk][pi]
                    for color_idx in range(2):
                        a_side = 1 if color_idx == 0 else -1
                        wA.clear(); wB.clear()
                        b, w, side = b0, w0, side0
                        a_saw_win = b_saw_win = False
                        while True:
                            lb = legal_moves(b, w, blk)
                            lw = legal_moves(w, b, blk)
                            if lb == 0 and lw == 0: break
                            leg = lb if side == 1 else lw
                            if leg == 0: side = -side; continue
                            a_turn = (side == a_side)
                            eng = wA if a_turn else wB
                            sq, dep, is_ex, is_wdl, sc, nodes, ms, is_bk = eng.go(b, w, blk, side, args.time_ms, 1, 1 if args.use_book else 0)
                            if sq < 0 or sq >= 64 or not ((leg >> sq) & 1):
                                raise RuntimeError(f"ILLEGAL MOVE sq={sq} by {'A' if a_turn else 'B'}!")
                            if a_turn and is_ex and sc > 0.5: a_saw_win = True
                            if not a_turn and is_ex and sc > 0.5: b_saw_win = True
                            me, op = (b, w) if side == 1 else (w, b)
                            fl = compute_flips(me, op, sq)
                            if side == 1: b |= (1 << sq) | fl; w ^= fl
                            else: w |= (1 << sq) | fl; b ^= fl
                            side = -side
                        diff = b.bit_count() - w.bit_count()
                        if a_side == -1: diff = -diff
                        if diff > 0: totW += 1; b_stats[bk][0] += 1
                        elif diff < 0: totL += 1; b_stats[bk][2] += 1
                        else: totD += 1; b_stats[bk][1] += 1
                        totDisc += diff; b_stats[bk][3] += diff
                        if a_saw_win:
                            totExTotA += 1
                            if diff <= 0: totExFlipA += 1
                        if b_saw_win:
                            totExTotB += 1
                            if diff >= 0: totExFlipB += 1
                totN = totW + totD + totL
                llr = sprt_llr(totW, totD, totL, sprt_bounds[0], sprt_bounds[1])
                elo_now, _ = elo_and_ci(totW, totD, totL)
                print(
                    f"  [SPRT round {pi+1}/{args.pairs} | {totN:3d}g] {totW}W-{totD}D-{totL}L "
                    f"(W={100*totW/totN:.1f}% D={100*totD/totN:.1f}%, {elo_now:+.1f} Elo, avg={totDisc/totN:+.2f}) "
                    f"| LLR={llr:+.2f} [{sprt_bounds[2]:.2f}, {sprt_bounds[3]:.2f}]"
                )
                sys.stdout.flush()
                if llr >= sprt_bounds[3]:
                    print(f"  >>> SPRT H1 ACCEPTED (LLR={llr:+.2f} >= +{sprt_bounds[3]:.2f}) — early stop!", flush=True)
                    sprt_stopped = True
                    break
                if llr <= sprt_bounds[2]:
                    print(f"  >>> SPRT H0 REJECTED (LLR={llr:+.2f} <= {sprt_bounds[2]:.2f}) — early stop!", flush=True)
                    sprt_stopped = True
                    break
            for bk in board_keys:
                w, d, l, ds = b_stats[bk]
                ng = w + d + l
                if ng:
                    elo, ci = elo_and_ci(w, d, l)
                    print(f"  {BOARDS[bk][0]:<11} | {w:2d}W-{d:2d}D-{l:2d}L (W={100*w/ng:4.1f}% D={100*d/ng:4.1f}%, {elo:+6.1f} Elo) avg={ds/ng:+5.2f}")
            board_keys = [] # skip sequential loop below

        for bi, bkey in enumerate(board_keys):
            bname, blk = BOARDS[bkey.strip()]
            ops = gen_openings(blk, args.pairs, args.plies, args.seed + bi * 1009)
            W = D = L = 0
            disc_sum = 0
            dsumA = dcntA = dsumB = dcntB = 0
            nodesA = msA = nodesB = msB = 0
            exTotA = exFlipA = exTotB = exFlipB = 0

            for pi, (b0, w0, side0) in enumerate(ops):
                t_pair = time.time()
                for color_idx in range(2):
                    a_side = 1 if color_idx == 0 else -1
                    wA.clear()
                    wB.clear()
                    b, w, side = b0, w0, side0
                    a_saw_win = b_saw_win = False

                    while True:
                        lb = legal_moves(b, w, blk)
                        lw = legal_moves(w, b, blk)
                        if lb == 0 and lw == 0:
                            break
                        leg = lb if side == 1 else lw
                        if leg == 0:
                            side = -side
                            continue
                        a_turn = (side == a_side)
                        eng = wA if a_turn else wB
                        use_bk = 1 if args.use_book else 0
                        sq, dep, is_ex, is_wdl, sc, nodes, ms, is_bk = eng.go(b, w, blk, side, args.time_ms, 1, use_bk)
                        if sq < 0 or sq >= 64 or not ((leg >> sq) & 1):
                            raise RuntimeError(f"ILLEGAL MOVE sq={sq} by {'A' if a_turn else 'B'}!")
                        if a_turn:
                            if not is_ex and dep > 0 and not is_bk:
                                dsumA += dep; dcntA += 1
                            nodesA += nodes; msA += ms
                            if is_ex and sc > 0.5:
                                a_saw_win = True
                        else:
                            if not is_ex and dep > 0 and not is_bk:
                                dsumB += dep; dcntB += 1
                            nodesB += nodes; msB += ms
                            if is_ex and sc > 0.5:
                                b_saw_win = True

                        me, op = (b, w) if side == 1 else (w, b)
                        fl = compute_flips(me, op, sq)
                        if side == 1:
                            b |= (1 << sq) | fl
                            w ^= fl
                        else:
                            w |= (1 << sq) | fl
                            b ^= fl
                        side = -side

                    diff = b.bit_count() - w.bit_count()
                    if a_side == -1:
                        diff = -diff
                    if diff > 0: W += 1
                    elif diff < 0: L += 1
                    else: D += 1
                    disc_sum += diff
                    if a_saw_win:
                        exTotA += 1
                        if diff <= 0: exFlipA += 1
                    if b_saw_win:
                        exTotB += 1
                        if diff >= 0: exFlipB += 1

                cur_n = W + D + L
                cur_dA = dsumA / dcntA if dcntA else 0.0
                cur_dB = dsumB / dcntB if dcntB else 0.0
                cur_mA = (nodesA / 1e6) / (msA / 1e3) if msA else 0.0
                cur_mB = (nodesB / 1e6) / (msB / 1e3) if msB else 0.0
                print(
                    f"    [{bname} pair {pi+1}/{len(ops)}] {W}W-{D}D-{L}L (avg={disc_sum/cur_n:+.1f}) "
                    f"| D:{cur_dA:.2f} vs {cur_dB:.2f} | MNPS:{cur_mA:.1f} vs {cur_mB:.1f} | {time.time()-t_pair:.1f}s"
                )
                sys.stdout.flush()

            n_g = W + D + L
            pct = 100.0 * (W + 0.5 * D) / n_g
            elo, ci = elo_and_ci(W, D, L)
            avgD_A = dsumA / dcntA if dcntA else 0.0
            avgD_B = dsumB / dcntB if dcntB else 0.0
            mnpsA = (nodesA / 1e6) / (msA / 1e3) if msA else 0.0
            mnpsB = (nodesB / 1e6) / (msB / 1e3) if msB else 0.0
            print(
                f"  {bname:<11} | {W:2d}W-{D:2d}D-{L:2d}L ({pct:5.1f}%, {elo:+6.1f} +/-{ci:4.1f} Elo) "
                f"avg={disc_sum/n_g:+5.2f} | D: {avgD_A:.2f} vs {avgD_B:.2f} ({avgD_A-avgD_B:+.2f}) | "
                f"MNPS: {mnpsA:.1f} vs {mnpsB:.1f} | ex_flip A={exFlipA}/{exTotA} B={exFlipB}/{exTotB}"
            )
            sys.stdout.flush()
            totW += W; totD += D; totL += L; totDisc += disc_sum
            totExTotA += exTotA; totExFlipA += exFlipA
            totExTotB += exTotB; totExFlipB += exFlipB
    finally:
        wA.close()
        wB.close()

    totN = totW + totD + totL
    pct = 100.0 * (totW + 0.5 * totD) / totN
    elo, ci = elo_and_ci(totW, totD, totL)
    print(
        f"TOTAL ({totN}g, {time.time()-t_start:.1f}s): {totW}W-{totD}D-{totL}L "
        f"({pct:.1f}%, {elo:+.1f} +/-{ci:.1f} Elo) avg={totDisc/totN:+.2f} | "
        f"ex_flip A={totExFlipA}/{totExTotA} B={totExFlipB}/{totExTotB}"
    )

if __name__ == "__main__":
    main()
