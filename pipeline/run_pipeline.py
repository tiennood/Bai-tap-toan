#!/usr/bin/env python3
"""Layer 3: Continuous Zero-Touch Hybrid CPU <-> GPU Evolution & Book Pipeline.

Architecture (3 strictly separated layers, each in its optimal language/hardware):
  Layer 1 (C++17 AVX2+BMI2, CPU): Bitboard search, Self-Play corpus producer (SHRD v1),
                                  Loss-Killer blunder surgery, MPC calibration/auto-Z,
                                  Opening Book DAG mining & multi-defense playoff, A/B Arena.
  Layer 2 (OpenCL C99, GPU):      RTX 3050 native GPU trainer (ntuple_train_v5.cl) running
                                  Joint 16-Phase Smooth-Interpolation AdamW + Inter-Phase
                                  Temporal Smoothness + Multi-Gen Replay Buffer blending.
                                  (Auto-falls back to CPU C++ trainer if no OpenCL GPU exists.)
  Layer 3 (Python 3, Coordinator): True overlapped CPU<->GPU double-buffering (Board i trains
                                  on GPU while CPU generates Board i+1), per-board cherry-pick
                                  merge, zero-touch runtime MPC tuning (models/mpc_v5.cfg),
                                  strict unseen promotion gates, 3-board opening book gating,
                                  and JSON telemetry logging (models/pipeline_history.json).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"
MODELS = ROOT / "models"
DATA = ROOT / "data" / "pipeline_runs"
HISTORY_PATH = MODELS / "pipeline_history.json"

IS_WIN = os.name == "nt"
EXE_EXT = ".exe" if IS_WIN else ""

BOARDS = [
    ("4-Hole",     "4hole",   "0042000000004200", "models/4hole_v5.bin"),
    ("Octagon-12", "oct12",   "C3810000000081C3", "models/oct12_v5.bin"),
    ("Cross-16",   "cross16", "C3C300000000C3C3", "models/cross_v5.bin"),
]


def exe_path(name: str) -> str:
    return str(BIN / f"{name}{EXE_EXT}")


def detect_cxx():
    if shutil.which("zig"):
        return ["zig", "c++"]
    if shutil.which("g++"):
        return ["g++"]
    if shutil.which("clang++"):
        return ["clang++"]
    raise RuntimeError("No C++17 compiler found (zig / g++ / clang++)")


def run_stream(cmd, label: str, allow_codes=(0,)) -> tuple[int, str]:
    print(f"\n>>> [{label}] {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    dt = time.time() - t0
    print(f"<<< [{label}] exit={rc} ({dt:.1f}s)", flush=True)
    if rc not in allow_codes:
        raise RuntimeError(f"Step {label} failed with exit code {rc}")
    return rc, "".join(lines)


def build_all():
    BIN.mkdir(parents=True, exist_ok=True)
    cxx = detect_cxx()
    flags = [
        "-O3", "-march=native", "-std=c++17", "-pthread",
        "-Wall", "-Wno-unused-function", "-Wno-unused-variable",
    ]
    targets = [
        ("engine/othello_cli.cpp", "othello_cli"),
        ("pipeline/01_test_simd_exact.cpp", "01_test_simd_exact"),
        ("pipeline/07_verify_engine.cpp", "07_verify_engine"),
        ("pipeline/07_h2h_worker.cpp", "h2h_worker"),
        ("pipeline/02_train_v5.cpp", "02_train_v5"),
        ("pipeline/02_gpu_trainer_v5.cpp", "02_gpu_trainer_v5"),
        ("pipeline/03_batch_loss_killer_v5.cpp", "03_batch_loss_killer_v5"),
        ("pipeline/05_calibrate_mpc_v4.cpp", "05_calibrate_mpc_v4"),
        ("pipeline/05_ab_mpc_v4.cpp", "05_ab_mpc_v4"),
        ("pipeline/06_fast_batch_doe.cpp", "06_fast_batch_doe"),
        ("pipeline/06_book_blunder_hunter.cpp", "06_book_blunder_hunter"),
    ]
    print(f"=== STAGE 0: BUILD ({' '.join(cxx)}) & EXACTNESS GATE ===", flush=True)
    for src, out in targets:
        out_p = BIN / f"{out}{EXE_EXT}"
        src_p = ROOT / src
        hdr_p = ROOT / "engine" / "othello_engine.hpp"
        # Incremental rebuild check
        if out_p.exists():
            mt = out_p.stat().st_mtime
            if mt >= src_p.stat().st_mtime and mt >= hdr_p.stat().st_mtime:
                continue
        run_stream(cxx + flags + [src, "-o", str(out_p)], f"build:{out}")


def verify_exactness(eval_model: str):
    run_stream([exe_path("01_test_simd_exact"), eval_model], "verify:simd+pext+stability")
    run_stream([exe_path("07_verify_engine"), eval_model], "verify:exact+wdl+salvage")


def parse_arena_total(text: str) -> dict:
    # Matches: TOTAL (30g, 200.0s): 17W-4D-9L (63.3%, +95.0 +/-...) avg=+2.00 | ex_flip A=0/17 B=0/9
    m = re.search(
        r"TOTAL\s*\((\d+)g,\s*([\d.]+)s\):\s*(\d+)W-\s*(\d+)D-\s*(\d+)L\s*\(\s*([\d.]+)%,\s*([+-]?[\d.]+)\s*\+/-\s*([\d.]+)\s*Elo\)\s*avg=\s*([+-]?[\d.]+)\s*\|\s*ex_flip\s*A=(\d+)/(\d+)\s*B=(\d+)/(\d+)",
        text,
    )
    if not m:
        return {"parsed": False}
    return {
        "parsed": True,
        "games": int(m.group(1)),
        "sec": float(m.group(2)),
        "W": int(m.group(3)),
        "D": int(m.group(4)),
        "L": int(m.group(5)),
        "pct": float(m.group(6)),
        "elo": float(m.group(7)),
        "ci": float(m.group(8)),
        "avg_disc": float(m.group(9)),
        "ex_flip_A": int(m.group(10)),
        "ex_tot_A": int(m.group(11)),
        "ex_flip_B": int(m.group(12)),
        "ex_tot_B": int(m.group(13)),
    }


def append_history(entry: dict):
    hist = []
    if HISTORY_PATH.exists():
        try:
            hist = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            hist = []
    hist.append(entry)
    HISTORY_PATH.write_text(json.dumps(hist, indent=2), encoding="utf-8")


def run_overlapped_cpu_gpu_generation(
    gen_idx: int,
    teacher_model: str,
    gen_dir: Path,
    prev_shard_dir: Path | None,
    args,
) -> tuple[str, str]:
    """Overlapped CPU Producer <-> GPU Consumer double-buffering across the 3 boards."""
    gen_dir.mkdir(parents=True, exist_ok=True)
    seed_off = args.seed_base + gen_idx * 10
    base_model = str(gen_dir / "eval_v5_base.bin")

    if args.no_gpu:
        run_stream(
            [
                exe_path("02_train_v5"),
                str(args.games), teacher_model, base_model,
                str(args.gen_depth), str(args.exact_at), str(seed_off),
            ],
            f"gen{gen_idx}:cpu-train",
        )
        return base_model, "CPU"

    gpu_procs: dict[int, tuple[subprocess.Popen, Path]] = {}
    board_outs = [str(gen_dir / f"board_{bi}.v5b") for bi in range(3)]
    gpu_unavailable = False

    for bi in range(3):
        bname = BOARDS[bi][0]
        gpu_sp_shard = gen_dir / f"board_{bi}_gpu.shard"
        gpu_sp_proc = None
        gpu_sp_log = gen_dir / f"gpu_selfplay_{bi}.log"

        # Wait for previous board's GPU train job first (so GPU is free for simultaneous wide self-play!)
        if (bi - 1) in gpu_procs:
            gp, glog = gpu_procs.pop(bi - 1)
            rc = gp.wait()
            gp._log_fp.close()
            txt = glog.read_text(encoding="utf-8", errors="replace")
            print(f"\n--- [GPU train board {bi-1} exit={rc}] ---\n{txt.strip()}\n", flush=True)
            if rc == 42:
                gpu_unavailable = True
            elif rc != 0:
                raise RuntimeError(f"GPU trainer failed on board {bi-1} (rc={rc})")

        # SIMULTANEOUS ZERO-IDLE DUAL-ENGINE EXECUTION:
        #   - GPU (RTX 3050): pumps D3_GPU games CONTINUOUSLY until CPU finishes (0s GPU idle time!)
        #   - CPU (16T AVX2+BMI2): runs deep tactical D7+EX16 self-play games AT THE EXACT SAME TIME!
        stop_flag = gen_dir / f"stop_gpu_{bi}.flag"
        if stop_flag.exists():
            stop_flag.unlink()
        if not gpu_unavailable and args.gpu_selfplay_games > 0:
            sp_cmd = [
                exe_path("02_gpu_trainer_v5"),
                "--gpu-selfplay", teacher_model, str(bi), str(args.gpu_selfplay_games), str(gpu_sp_shard),
                "--gpu-depth", str(args.gpu_selfplay_depth),
                "--until-stop", str(stop_flag),
                "--seed-off", str(seed_off),
            ]
            print(f"\n>>> [gen{gen_idx}:gpu-selfplay-{bname}] LAUNCHING ZERO-IDLE D{args.gpu_selfplay_depth}_GPU WORKER (cap={args.gpu_selfplay_games}) IN PARALLEL WITH CPU!", flush=True)
            lf_sp = open(gpu_sp_log, "w", encoding="utf-8")
            gpu_sp_proc = subprocess.Popen(sp_cmd, cwd=str(ROOT), stdout=lf_sp, stderr=subprocess.STDOUT)
            gpu_sp_proc._log_fp = lf_sp

        # CPU produces deep tactical shard for board `bi` simultaneously!
        run_stream(
            [
                exe_path("02_train_v5"),
                str(args.games), teacher_model, str(gen_dir / "unused.bin"),
                str(args.gen_depth), str(args.exact_at), str(seed_off),
                "--board", str(bi), "--no-fit", "--dump-shards", str(gen_dir),
            ],
            f"gen{gen_idx}:cpu-shard-{bname}",
        )

        # Signal GPU continuous self-play worker to finish its current ~0.3s chunk & flush shard!
        if gpu_sp_proc is not None:
            stop_flag.write_text("stop", encoding="utf-8")
            rc_sp = gpu_sp_proc.wait()
            gpu_sp_proc._log_fp.close()
            txt_sp = gpu_sp_log.read_text(encoding="utf-8", errors="replace")
            print(f"\n--- [GPU selfplay board {bi} exit={rc_sp}] ---\n{txt_sp.strip()}\n", flush=True)
            if rc_sp == 42:
                gpu_unavailable = True
            elif rc_sp != 0:
                raise RuntimeError(f"GPU selfplay failed on board {bi} (rc={rc_sp})")

        if not gpu_unavailable:
            shard_p = str(gen_dir / f"board_{bi}.shard")
            gcmd = [
                exe_path("02_gpu_trainer_v5"),
                "--shard", shard_p,
                "--out-board", board_outs[bi],
                "--init-model", teacher_model,
                "--epochs", str(args.gpu_epochs),
                "--batch", str(args.gpu_batch),
                "--lr", str(args.gpu_lr),
                "--ridge", str(args.gpu_ridge),
                "--tv", str(args.gpu_tv),
                "--shrink", str(args.gpu_shrink),
            ]
            if gpu_sp_shard.exists() and args.gpu_selfplay_weight > 0.0:
                gcmd += ["--replay", f"{gpu_sp_shard}:{args.gpu_selfplay_weight}"]
            if prev_shard_dir is not None:
                prev_sp = prev_shard_dir / f"board_{bi}.shard"
                if prev_sp.exists():
                    gcmd += ["--replay", f"{prev_sp}:{args.replay_weight}"]
            glog = gen_dir / f"gpu_board_{bi}.log"
            print(f"\n>>> [gen{gen_idx}:gpu-train-{bname}] LAUNCHED JOINT 16-PHASE ADAMW ON GPU!", flush=True)
            lf = open(glog, "w", encoding="utf-8")
            gp = subprocess.Popen(gcmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
            gp._log_fp = lf
            gpu_procs[bi] = (gp, glog)

    # Wait for final board's GPU job
    for bi, (gp, glog) in list(gpu_procs.items()):
        rc = gp.wait()
        gp._log_fp.close()
        txt = glog.read_text(encoding="utf-8", errors="replace")
        print(f"\n--- [GPU log board {bi} exit={rc}] ---\n{txt.strip()}\n", flush=True)
        if rc == 42:
            gpu_unavailable = True
        elif rc != 0:
            raise RuntimeError(f"GPU trainer failed on board {bi} (rc={rc})")

    if gpu_unavailable:
        print("[PIPELINE] OpenCL GPU unavailable -> falling back cleanly to CPU C++ trainer", flush=True)
        run_stream(
            [
                exe_path("02_train_v5"),
                str(args.games), teacher_model, base_model,
                str(args.gen_depth), str(args.exact_at), str(seed_off),
            ],
            f"gen{gen_idx}:cpu-fallback",
        )
        return base_model, "CPU-fallback"

    run_stream(
        [
            exe_path("02_gpu_trainer_v5"),
            "--assemble", board_outs[0], board_outs[1], board_outs[2],
            "--out", base_model,
            "--gate", teacher_model,
            "--seed-off", str(seed_off),
        ],
        f"gen{gen_idx}:gpu-assemble+gate",
    )
    return base_model, "GPU-OpenCL"


def run_evolution_generation(gen_idx: int, prev_shard_dir: Path | None, args) -> Path:
    champ_model = str(MODELS / "eval_20xu_v5.bin")
    champ_mpc = str(MODELS / "mpc_v5.cfg")
    gen_dir = DATA / f"gen{gen_idx}_{int(time.time())}"
    seed_off = args.seed_base + gen_idx * 10
    t_gen0 = time.time()

    print(f"\n================================================================================", flush=True)
    print(f"  CONTINUOUS EVOLUTION GENERATION {gen_idx} (Teacher={champ_model})", flush=True)
    print(f"================================================================================", flush=True)

    # 1. Overlapped CPU Producer <-> GPU Trainer
    base_model, trainer_mode = run_overlapped_cpu_gpu_generation(
        gen_idx, champ_model, gen_dir, prev_shard_dir, args
    )

    # 2. CPU Loss-Killer v5 Surgical Refinement (gauntlet vs current champion + D6-Heur)
    lk_model = str(gen_dir / "eval_v5_lk.bin")
    if args.lk_rounds > 0:
        run_stream(
            [
                exe_path("03_batch_loss_killer_v5"),
                str(args.lk_rounds), base_model, champ_model, lk_model, str(seed_off),
            ],
            f"gen{gen_idx}:loss-killer",
        )
    else:
        shutil.copy2(base_model, lk_model)

    # 3. GPU-Screened Linear Model Soup Merge (combines Gen-K + Champion linearly -> ZERO wasted generations!)
    merged_model = str(gen_dir / "eval_v5_merged.bin")
    rc_merge, merge_out = run_stream(
        [
            exe_path("02_gpu_trainer_v5"),
            "--soup-merge", lk_model, champ_model,
            "--out", merged_model,
            "--min-pct", str(args.merge_min_pct),
            "--seed-off", str(seed_off),
        ],
        f"gen{gen_idx}:gpu-soup-merge",
        allow_codes=(0, 10),
    )

    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": f"evolution_gen{gen_idx}",
        "trainer": trainer_mode,
        "games_per_board": args.games,
        "gen_depth": args.gen_depth,
        "exact_at": args.exact_at,
        "lk_rounds": args.lk_rounds,
        "boards_improved": rc_merge == 0,
        "promoted": False,
    }

    if rc_merge == 10:
        print(f"[GEN {gen_idx}] 0/3 boards beat champion >= {args.merge_min_pct:.1f}% -> keeping champion unchanged.", flush=True)
        entry["elapsed_s"] = round(time.time() - t_gen0, 1)
        append_history(entry)
        return gen_dir

    # 4. Zero-Touch MPC Recalibration & Auto-Z (writes sidecar <merged_model>.mpc!)
    cand_mpc = merged_model + ".mpc"
    if os.path.exists(champ_mpc):
        shutil.copy2(champ_mpc, cand_mpc)
    run_stream([exe_path("05_calibrate_mpc_v4"), merged_model, cand_mpc], f"gen{gen_idx}:mpc-calibrate")
    if args.mpc_pairs > 0:
        run_stream(
            [exe_path("05_ab_mpc_v4"), merged_model, cand_mpc, str(args.mpc_pairs)],
            f"gen{gen_idx}:mpc-auto-z",
        )

    # 5. Strict Equal-Time A/B Promotion Gate vs Current Champion!
    _, arena_out = run_stream(
        [
            sys.executable, "pipeline/07_ab_arena.py",
            "--engA", exe_path("h2h_worker"),
            "--engB", exe_path("h2h_worker"),
            "--evalA", merged_model,
            "--evalB", champ_model,
            "--pairs", str(args.gate_pairs),
            "--plies", "6",
            "--time-ms", str(args.gate_time_ms),
            "--seed", str(20268000 + gen_idx * 97),
        ],
        f"gen{gen_idx}:equal-time-gate",
    )
    stats = parse_arena_total(arena_out)
    entry["gate_vs_champ"] = stats

    if stats.get("parsed") and stats["ex_flip_A"] == 0 and (
        stats["pct"] >= 50.5 or (stats["pct"] >= 50.0 and stats["avg_disc"] > 0.25)
    ):
        backup = MODELS / f"eval_20xu_v5_prev_gen{gen_idx}.bin"
        shutil.copy2(champ_model, backup)
        shutil.copy2(merged_model, champ_model)
        shutil.copy2(cand_mpc, champ_mpc)
        entry["promoted"] = True
        print(
            f"\n>>> [GEN {gen_idx} PROMOTED!] {stats['W']}W-{stats['D']}D-{stats['L']}L "
            f"({stats['pct']:.1f}%, {stats['elo']:+.1f} Elo, avg={stats['avg_disc']:+.2f}) "
            f"-> updated {champ_model} + {champ_mpc}",
            flush=True,
        )
    else:
        print(f"\n--- [GEN {gen_idx} REJECTED] Equal-time gate did not clear bar -> rolled back to champion.", flush=True)

    entry["elapsed_s"] = round(time.time() - t_gen0, 1)
    append_history(entry)
    return gen_dir


def run_books_stage(args):
    eval_model = str(MODELS / "eval_20xu_v5.bin")
    work_dir = DATA / f"books_{int(time.time())}"
    work_dir.mkdir(parents=True, exist_ok=True)
    shipped = []

    print("\n================================================================================", flush=True)
    print(f"  STAGE 2: 3-BOARD OPENING BOOK MINING, SURGICAL PATCHING & 500ms GATING", flush=True)
    print("================================================================================", flush=True)

    for bname, bkey, mask_hex, final_rel in BOARDS:
        prefix = str(work_dir / f"{bkey}_raw")
        raw_pure = f"{prefix}_pure.bin"
        patched = str(work_dir / f"{bkey}_patched.bin")
        final_p = ROOT / final_rel

        run_stream(
            [
                exe_path("06_fast_batch_doe"),
                mask_hex, eval_model,
                str(args.doe_iters), str(args.doe_fast_d), str(args.doe_deep_d),
                str(args.doe_exact_at), str(args.doe_reverify),
                str(args.doe_patch_cycles), str(args.doe_patch_games),
                prefix,
            ],
            f"book-doe:{bname}",
        )
        run_stream(
            [
                exe_path("06_book_blunder_hunter"),
                mask_hex, eval_model, raw_pure, patched,
                str(args.hunter_probe_d), str(args.doe_exact_at), str(args.hunter_top_k),
            ],
            f"book-hunter:{bname}",
        )
        _, gate_out = run_stream(
            [
                sys.executable, "pipeline/07_ab_arena.py",
                "--engA", exe_path("h2h_worker"),
                "--engB", exe_path("h2h_worker"),
                "--evalA", eval_model,
                "--evalB", eval_model,
                "--bookA", patched,
                "--bookB", "none",
                "--boards", bkey,
                "--pairs", str(args.book_gate_pairs),
                "--plies", "2",
                "--time-ms", str(args.book_gate_ms),
                "--seed", str(20269100 + len(shipped) * 31),
                "--use-book",
            ],
            f"book-gate:{bname}-vs-nobook",
        )
        st = parse_arena_total(gate_out)
        passed = bool(
            st.get("parsed")
            and st["ex_flip_A"] == 0
            and (st["pct"] > 50.0 or (st["pct"] == 50.0 and st["avg_disc"] > 0.0))
        )
        if passed:
            shutil.copy2(patched, final_p)
            shipped.append(final_rel)
            print(f">>> [BOOK SHIPPED] {bname} -> {final_rel} ({st['W']}W-{st['D']}D-{st['L']}L, {st['pct']:.1f}%, avg={st['avg_disc']:+.2f})", flush=True)
        else:
            print(f"--- [BOOK REJECTED] {bname} failed vs NO-BOOK ({st}) -> NOT shipped.", flush=True)
        append_history({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": f"book_{bkey}",
            "gate_vs_nobook": st,
            "shipped": passed,
            "path": final_rel if passed else None,
        })
    return shipped


def main():
    ap = argparse.ArgumentParser(description="Continuous Hybrid CPU<->GPU Othello v5 Pipeline")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--games", type=int, default=32000)
    ap.add_argument("--gen-depth", type=int, default=7)
    ap.add_argument("--exact-at", type=int, default=16)
    ap.add_argument("--lk-rounds", type=int, default=3)
    ap.add_argument("--merge-min-pct", type=float, default=51.0)
    ap.add_argument("--gpu-epochs", type=int, default=20)
    ap.add_argument("--gpu-batch", type=int, default=8192)
    ap.add_argument("--gpu-lr", type=float, default=0.032)
    ap.add_argument("--gpu-ridge", type=float, default=0.0028)
    ap.add_argument("--gpu-tv", type=float, default=0.0055)
    ap.add_argument("--gpu-shrink", type=float, default=4.0)
    ap.add_argument("--gpu-selfplay-games", type=int, default=24576)
    ap.add_argument("--gpu-selfplay-depth", type=int, default=3)
    ap.add_argument("--gpu-selfplay-weight", type=float, default=0.22)
    ap.add_argument("--replay-weight", type=float, default=0.35)
    ap.add_argument("--replay-dir", default="")
    ap.add_argument("--mpc-pairs", type=int, default=25)
    ap.add_argument("--gate-pairs", type=int, default=5)
    ap.add_argument("--gate-time-ms", type=int, default=350)
    ap.add_argument("--seed-base", type=int, default=200)
    ap.add_argument("--books", action="store_true", help="Run 3-board opening book mining + patching + 500ms gate")
    ap.add_argument("--doe-iters", type=int, default=1200)
    ap.add_argument("--doe-fast-d", type=int, default=14)
    ap.add_argument("--doe-deep-d", type=int, default=17)
    ap.add_argument("--doe-exact-at", type=int, default=22)
    ap.add_argument("--doe-reverify", type=int, default=100)
    ap.add_argument("--doe-patch-cycles", type=int, default=2)
    ap.add_argument("--doe-patch-games", type=int, default=100)
    ap.add_argument("--hunter-probe-d", type=int, default=16)
    ap.add_argument("--hunter-top-k", type=int, default=40)
    ap.add_argument("--book-gate-pairs", type=int, default=8)
    ap.add_argument("--book-gate-ms", type=int, default=500)
    args = ap.parse_args()

    if not args.skip_build:
        build_all()
    if not args.skip_verify:
        verify_exactness(str(MODELS / "eval_20xu_v5.bin"))

    prev_shards = Path(args.replay_dir) if args.replay_dir else None
    for g in range(1, args.generations + 1):
        prev_shards = run_evolution_generation(g, prev_shards, args)

    if args.books:
        run_books_stage(args)


if __name__ == "__main__":
    main()
