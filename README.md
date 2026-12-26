# Bài tập toán — Thuật toán & Quy trình Liên tục CPU ↔ GPU cho Cờ Lật Tổng quát (`v5`)

Kho lưu trữ thuần thuật toán (không chứa UI/Android/tự động hóa) tổng hợp **lõi tìm kiếm C++17 Bitboard x86_64/ARM64** cùng **quy trình 3 tầng liên tục CPU ↔ GPU không chạm tay** để tạo, huấn luyện, hợp nhất mô hình (Linear Model Soup), hiệu chuẩn MPC động, đào/vá sách khai cuộc và chứng minh toán học trên 4 cấu trúc tô-pô bàn cờ.

---

## 1. Phạm vi bài toán toán học

Xét trò chơi tổng bằng không (Zero-Sum), hữu hạn, tất định trên lưới $8 \times 8$ với tập ô bị chặn đối xứng nhóm nhị diện $D_4$ (`blocked` bitmask 64-bit):

| Cấu trúc (Topology) | Mặt nạ `blocked` (Hex) | Ô chơi | Góc thực | Đặc trưng toán học |
|---|---|---:|---:|---|
| **Standard 8×8** | `0x0000000000000000` | 60 | 4 | Bài toán cổ điển (60 nước trống) |
| **4-Hole** | `0x0042000000004200` | 56 | 4 | 4 lỗ tại `b2, g2, b7, g7` triệt tiêu X-square truyền thống |
| **Octagon-12** | `0xC3810000000081C3` | 48 | 8 | 8 góc ngoài + 4 ô hõm (notch) `b2, g2, b7, g7` |
| **Cross-16** | `0xC3C300000000C3C3` | 44 | 8 | 4 cánh đối xứng độc lập, chẵn lẻ vùng (4-arm parity) quyết định tàn cuộc |

### Luật chơi & Trạng thái khởi đầu

- **Bố trí ban đầu (áp dụng đồng nhất cho cả 4 bàn):** 4 quân đặt chéo ở tâm bàn $8 \times 8$:
  - **Đen (`X`):** `e4`, `d5` — **luôn đi trước**.
  - **Trắng (`O`):** `d4`, `e5`.
  - **Ô bị chặn (`#`):** cố định suốt ván, không được đặt quân vào và **ngắt đường kẹp** (không kẹp xuyên qua ô `#`).

```text
  a b c d e f g h
1 . . . . . . . .
2 . . . . . . . .
3 . . . * . . . .   <- 4 nước đầu hợp lệ của Đen (X): d3, c4, f5, e6
4 . . * O X . . .      (tương đương toán học nhau qua phép đối xứng D4)
5 . . . X O * . .
6 . . . . * . . .
7 . . . . . . . .
8 . . . . . . . .
```

- **Luật đặt & lật quân:** Chỉ được đặt vào ô trống kẹp được **ít nhất 1 quân đối thủ liên tiếp** giữa quân mới đặt và 1 quân mình theo ít nhất 1 trong **8 hướng** (ngang, dọc, 2 đường chéo). Toàn bộ quân địch bị kẹp trên mọi hướng hợp lệ lật sang màu mình cùng lúc; quân không di chuyển, không bị xóa.
- **Bắt buộc đi & Mất lượt (Pass):** Còn nước hợp lệ thì bắt buộc phải đi. Không còn nước hợp lệ nào → mất lượt (`Pass`), đối thủ đi tiếp.
- **Kết thúc & Tính điểm:** Ván kết thúc khi cả 2 bên đều không còn nước hợp lệ (kín bàn hoặc 1 bên còn `0` quân). Bên nhiều quân hơn thắng (`score = |X| - |O|`), bằng quân là hòa.

---

## 2. Kiến trúc 3 tầng liên tục CPU ↔ GPU (`v5`)

```mermaid
flowchart LR
    L3["Tầng 3: Python Orchestrator\npipeline/run_pipeline.py"] --> CPU["Tầng 1: C++17 AVX2+BMI2 (CPU)\nSelf-Play D7+EX16 / Loss-Killer / Book DAG / Arena"]
    L3 --> GPU["Tầng 2: OpenCL C99 (GPU RTX)\nD3_GPU Self-Play / Joint 16ph AdamW / Model Soup"]
    CPU -- "SHRD v1 (24B/mẫu)" --> GPU
    GPU -- "OTHE v5 + Linear Soup" --> CPU
    CPU -- "Auto MPC (A, sigma, z*)" --> CFG["models/mpc_v5.cfg\n(nạp động, 0 biên dịch lại)"]
```

Chi tiết toán học, thiết kế 3 tầng, Full-Segment Exact Stability và Linear Model Soup xem tại [docs/QUY_TRINH_TAO_THUAT_TOAN.md](docs/QUY_TRINH_TAO_THUAT_TOAN.md).

---

## 3. Cấu trúc kho mã nguồn

```text
Bai-tap-toan/
├── README.md                              # Tổng quan, số liệu đo thực nghiệm & chạy nhanh
├── Makefile                               # Biên dịch & kiểm chứng toàn bộ bằng 1 lệnh
├── docs/
│   └── QUY_TRINH_TAO_THUAT_TOAN.md        # Tài liệu đầy đủ quy trình kiến tạo & nâng cấp v5
├── engine/
│   ├── othello_engine.hpp                 # Lõi C++17 độc lập (AVX2, BMI2 PEXT, 4-Way 256MB TT, Full-Segment Stability, Runtime MPC)
│   └── othello_cli.cpp                    # CLI chạy bench / bench-deep / solve / selfplay / perft (hỗ trợ đa sách)
├── models/
│   ├── eval_20xu_v5.bin                   # Trọng số OTHE v5 Gen-2 Soup Champion (36.0 MB, 12 mẫu x 16 pha nội suy mượt, sha256=4e1dd810b8de10b0)
│   ├── mpc_v5.cfg                         # Bảng Multi-ProbCut nạp động cho v5 (Z=240,210,210, sha256=169221f38152bd07)
│   ├── 4hole_v5.bin                       # Sách khai cuộc 4-Hole đã qua cổng 500ms (12,918 thế, sha256=9cc69aaa930b7979)
│   ├── oct12_v5.bin                       # Sách khai cuộc Octagon-12 D14/D17+EX22 (9,374 thế, +190.8 Elo vs bản D11/D14, sha256=3f193f42794f071a)
│   ├── cross_v5.bin                       # Sách khai cuộc Cross-16 D14/D17+EX22 qua cổng 500ms (7,674 thế, sha256=e4423a3f6b47f866)
│   ├── eval_20xu_v4_hybrid.bin            # Mô hình nền v4_hybrid đối chiếu (11.34 MB)
│   ├── cross.bin                          # Sách khai cuộc Cross-16 đời v4 đối chiếu (41,634 thế)
│   └── pipeline_history.json              # Nhật ký kiểm định JSON của pipeline
└── pipeline/
    ├── kernels/
    │   └── ntuple_train_v5.cl             # Kernel OpenCL C99 (Joint 16ph/Anchor AdamW, Folded short2 D3_GPU Self-Play & Match Arena)
    ├── run_pipeline.py                    # Tầng 3: Bộ điều phối liên tục CPU <-> GPU không chạm tay
    ├── 01_test_simd_exact.cpp             # Kiểm chứng bit-exact: 1M SIMD + 100k Full-Segment Stability + 1M BMI2 PEXT (stabilizer-folded i8/i16)
    ├── 01_dfpn_solver.cpp                 # Bộ giải df-pn (Proof-Number Search) song song
    ├── 02_train_v5.cpp                    # Tầng 1: CPU Producer (D7+EX16 PVS -> SHRD v1) & CPU Trainer OTHE v5
    ├── 02_gpu_trainer_v5.cpp              # Tầng 2: Host OpenCL nạp động (0 phụ thuộc SDK) + Warm-Start + Anchor Fine-Tune + GPU Linear Soup
    ├── 03_batch_loss_killer_v5.cpp        # Săn trận thua 16 luồng D9+EX16 + GPU Anchor-AdamW Fine-Tune + EMA Soup Fallback
    ├── 05_calibrate_mpc_v4.cpp            # Hồi quy (a, sigma) ghi trực tiếp ra models/mpc_v5.cfg
    ├── 05_ab_mpc_v4.cpp                   # A/B ngang giờ tự chọn z* ghi trực tiếp vào models/mpc_v5.cfg
    ├── 06_fast_batch_doe.cpp              # Đào sách khai cuộc Batch Minimax DOE (2GB TT, sửa chuẩn khóa hash_book)
    ├── 06_book_blunder_hunter.cpp         # Săn lỗ hổng sách & vá phẫu thuật đối xứng D4 qua Exact Playoff
    ├── 07_verify_engine.cpp               # Kiểm chứng toán học: dilate_8, EX12..16, WDL18..20, Partial Salvage, RAII/GENERIC
    ├── 07_h2h_worker.cpp                  # Worker độc lập đa tiến trình cho đấu trường ngang giờ
    ├── 07_ab_arena.py                     # Đấu trường ngang thời gian cô lập tiến trình (color-swapped, đếm ex_flip)
    └── (02_train_v4 / 03_batch_loss_killer_v4 / 04_pack_hybrid_v4 / 05_ab_stab_game / 07_proof_1k_v300 / 07_ladder_v300)
```

---

## 4. Kết quả kiểm chứng thực nghiệm (`feat/engine-v5` trên Intel i5-13500H 16T + RTX 3050 6GB)

| Hạng mục kiểm chứng | Kết quả đo được | Ghi chú |
|---|---|---|
| **Bit-exactness (`01_test_simd_exact`)** | **`0/1,000,000` SIMD**, **`0/1,000,000` BMI2 PEXT** (`v5` & `v4_hybrid`), **`0/100,000` Full-Segment Stability** | Stabilizer-folded `96→54..60` + L2 `i8/i16` không mất bit |
| **Exactness & WDL (`07_verify_engine`)** | **`PASS (total_err=0)`** (`0/90` EX12..16, `0/18` WDL18..20, `0` salvage/RAII) | `ex_flip = 0` trên mọi giải đấu |
| **Tốc độ tìm kiếm (`bench` / `bench-deep`)** | **`94.48 MNPS`** (`v5` 16T) / **`75.95 MNPS`** (`Search v6` 8T mát CPU, `+24.5%` so với `v5` 8T `60.98 MNPS`) | `Search v6` 8T: `Oct_mid38 D20 (+2 ply)`, `C16_mid34 D21 (+1 ply)`, `EX20` `135–166 MNPS` (`1.4–1.5×` nhanh hơn) |
| **Tốc độ GPU OpenCL (RTX 3050 6GB)** | **`847–1,283` ván/s** (`D3_GPU` self-play), **`2.87s`** (`3,072` ván Match), **`0.53s`** (GPU Loss-Killer 8ep) | Folded `short2` 1-load + branchless Kogge-Stone + Anchor-AdamW |
| **`OTHE v5` Gen-1 vs `v4_hybrid` (480 ván mù `D8+EX16`)** | **`298W-41D-141L` (`66.4%`, `+118.0 Elo`)** | `4H +129.4`, `Oct12 +112.3`, `C16 +112.3` Elo |
| **`OTHE v5` Gen-2 Soup vs Gen-1 (480 ván mù `D8+EX16`)** | **`261W-27D-192L` (`57.2%`, `+50.4 Elo` cộng thêm)** | Thắng **3/3 bàn**: `4H +63.7`, `Oct12 +45.9`, `C16 +41.5` Elo |
| **Bỏ `stable_discs` thừa ở lá trung cuộc `v5` (60 ván, `250ms`)** | **`32W-1D-27L` (`54.2%`, `+29.0 Elo`, `avg=+0.43`, `ex_flip=0/32`)** | Thắng/hòa 3/3 bàn + tăng `+3–5%` MNPS trung cuộc |
| **MPC v5 A/B ngang giờ (`80ms`, 150 ván/mức $z$)** | **`4H +164.1`**, **`Oct12 +70.4`**, **`C16 +56.1 Elo`** ở $z^*=\{2.40,2.10,2.10\}$ | Tự chọn theo từng bàn (`+1.89..+3.38 ply`) |
| **Cổng sách `500ms/nước` (`16` ván/bàn)** | **`4H`: `+43.7 Elo`**, **`Oct12` (`D14/D17+EX22`): `10W-4D-2L` (`+190.8 Elo` vs sách cũ)**, **`C16` (`D14/D17+EX22`): `10W-2D-4L` (`+137.0 Elo`)** | **3/3 bàn** sâu chuẩn `v5`, `ex_flip = 0` |
| **Đấu thực chiến mới vs `main` (`300ms`, `36` ván `plies=2`, seed `20261226`)** | **`27W-1D-8L` (`76.4%`, `+204.0 Elo`, `avg=+3.44`, `ex_flip=0/27`)** | `4H 9W-3L`, `Oct12 7W-5L`, `C16 11W-1D-0L` (**bất bại**); tổng giờ `112.6s` vs `596.0s` (`5.29×` nhanh hơn, `max<=917ms`) |
| **Grand Final H2H #1 (`500ms`, NO-BOOK, 30 ván vs `main`)** | **`16W-4D-10L` (`60.0%`, `+70.4 Elo`, `avg=+3.17`, `ex_flip=0/16`)** | Thắng **3/3 bàn**, sâu hơn `+1.08..+2.20 ply` (`60.7 / 121.8 / 125.6 MNPS`) |
| **Grand Final H2H #2 (`500ms`, đủ `3/3` sách, 30 ván vs `main`)** | **`17W-4D-9L` (`63.3%`, `+94.9 Elo`, `avg=+3.93`, `ex_flip=0/17`)** | `4H 7W-1D-2L (+190.8 Elo)`, `Oct12 5W-5L (+0.26 ply)`, `C16 5W-3D-2L (+107.5 Elo, +2.19 ply)` |
| **Search `v6` vs `v5` đóng băng (`250ms`, NO-BOOK, 60 ván `plies=4`, 8T)** | **`27W-8D-25L` (`51.7%`, `+11.6 Elo`, `avg=+0.50`, `ex_flip=0/27`)** | Dương quân, sâu hơn (`+0.24/+0.64/+0.53 ply`) và nhanh hơn (`+1.2%/+15.8%/+20.9%` MNPS) trên cả **3/3 bàn** (gộp 2 seed 120 ván: `57W-10D-53L`, `avg=+0.43`) |
| **Search `v6` + Sharp vs `main` (`250ms`, 8T, `3/3` sách, `plies=2`, `--sprt 0,150`)** | **`22W-6D-8L` (`69.4%`, `+142.6 Elo`, `avg=+5.14`, `LLR=+3.98`, `ex_flip=0/22`)** | **`SPRT H1 ACCEPTED`** — thắng sạch **3/3 bàn**: `4H 9W-0D-3L (+190.8 Elo, avg=+12.58)`, `Oct12 6W-3D-3L (+88.7 Elo)`, `C16 7W-3D-2L (+154.1 Elo)` |

> **Ghi nhận loại bỏ theo cổng ngang giờ (Ablation):** Đã kiểm định 7 biến thể Residual NNUE trên GPU (`OTN6 v1..v6`, `OTN7` Shared-PEXT 12-Pattern Vector Embedding, `OTN7-Lite`; `0/200k` bit-exact, `+13..18 Elo` ở độ sâu cố định `D7+EX14`) và Shallow ProbCut `d=3→0`, nhưng trên **190 ván ngang giờ (`200–250ms`, 8T)** Residual NNUE chỉ đạt **`87W-17D-86L` (`+1.8 Elo` — hòa thống kê)** do mất `-0.48..-0.72 ply` trước `OTHE v5` (`42 MNPS`), còn `d=3→0` làm tụt `Cross-16` và MNPS — đều đã được loại bỏ thay vì giữ mã thừa.

---

## 5. Biên dịch & Chạy nhanh

```bash
# 1. Biên dịch lõi + kiểm chứng toàn vẹn + benchmark (Linux/WSL/macOS; trên Windows dùng CXX="zig c++")
make all
make bench
make bench-deep

# 2. Chạy CLI giải thế cờ hoặc tự đấu (tự nạp models/eval_20xu_v5.bin + models/mpc_v5.cfg)
#    Tuỳ chọn mát CPU & ép thắng (chống hòa): OTHELLO_THREADS=8 OTHELLO_SHARP=1 OTHELLO_CONTEMPT=0.35
./bin/othello_cli perft cross16 6
./bin/othello_cli solve 4hole 1000 models/eval_20xu_v5.bin models/4hole_v5.bin,models/oct12_v5.bin,models/cross_v5.bin
./bin/othello_cli selfplay cross16 500 models/eval_20xu_v5.bin models/4hole_v5.bin,models/oct12_v5.bin,models/cross_v5.bin

# 3. Đấu trường A/B mát CPU (--threads 8) có SPRT dừng sớm & chế độ Sharp chống hòa
python3 pipeline/07_ab_arena.py --engA bin/h2h_worker --engB bin/baseline/h2h_worker_main \
  --evalA models/eval_20xu_v5.bin --evalB models/eval_20xu_v4_hybrid.bin \
  --bookA models/4hole_v5.bin,models/oct12_v5.bin,models/cross_v5.bin --bookB models/cross.bin \
  --pairs 10 --plies 2 --time-ms 250 --threads 8 --sharpA --contemptA 0.35 --use-book --sprt 0,120

# 4. Chạy vòng lặp tiến hóa liên tục CPU <-> GPU + tự hiệu chuẩn MPC + đào/gate sách 3 bàn
python3 pipeline/run_pipeline.py --generations 1 --games 24000 --gen-depth 7 --exact-at 16 --books
```

---

## 6. Đánh giá thẳng thắn: Điểm mạnh, Điểm yếu & Hạn chế

### Điểm mạnh
- **Tốc độ sát trần phần cứng CPU & GPU:** Bitboard 64-bit AVX2/NEON + BMI2 `_pext_u64` + bảng `OTHE v5` Stabilizer-Folded `i8/i16` nằm gọn L2 (`768 KB/pha`) đạt **`75.95 MNPS` (8T mát CPU)** / **`94.48 MNPS` (16T)**; tàn cuộc exact đạt **`135–175 MNPS`** nhờ `negamax_end_fast` (`depth <= 6`) + **Full-Segment Exact Stability**. Tầng GPU OpenCL (`0` SDK) tự đấu `847–1,283` ván/giây, huấn luyện Joint 16-Phase AdamW `~16s`, Loss-Killer `0.53s`, quét Linear Model Soup `3,072` ván trong `2.87s`.
- **Chính xác tuyệt đối ở tàn cuộc (`ex_flip == 0`):** `0/1,000,000` sai lệch SIMD & PEXT, `0/100,000` Full-Segment Stability, `0/90` EX12..16, `0/18` WDL18..20, **`ex_flip = 0`** xuyên suốt mọi giải đấu; có **Exact Swindle** tìm nước gây khó khi buộc hòa/thua.
- **Vượt trội thực chiến & kỷ luật thời gian:** Áp đảo `main` cũ (`6b70ea8`) **`+142.6 Elo`** (`22W-6D-8L`, `SPRT[0,150] H1 ACCEPTED`, thắng sạch **3/3 bàn**) ở `250ms 8T` và **`+204.0 Elo`** (`5.29×` nhanh hơn đồng hồ thực, triệt tiêu kẹt `7000ms`) ở `300ms`. Có chế độ **Sharp Anti-Draw (`--sharpA 0.35`)** chống hòa và giới hạn **`OTHELLO_THREADS=8`** giữ laptop mát.
- **Kỷ luật cổng ngang giờ:** Mọi thành phần (`OTHE v5`, `MPC`, `3/3` sách, `Search v6`) đều phải thắng tiến trình cô lập ngang giờ; loại bỏ thẳng tay các tính năng thua/hòa đồng hồ thực (7 biến thể Residual NNUE, `d=3→0` ProbCut).

### Điểm yếu
- **Biên lợi ích giảm dần trên bàn nhỏ (`Octagon-12`, `Cross-16`):** Ở `250–500ms`, bot đã đạt `D17–D21` trung cuộc và giải exact từ `EX20–EX23` (chỉ cách tối ưu `~0.2–0.5` quân), nên chênh lệch giữa `Search v6` và `v5` hẹp (`+11.6 Elo`, `avg=+0.50` trên 60 ván) và dễ phát sinh hòa ở khai cuộc đối xứng nếu tắt `--sharpA`.
- **Trần tuyến tính của N-Tuple & đánh đổi tốc độ NNUE:** `OTHE v5` là tổ hợp tuyến tính theo 12 mẫu cục bộ nên không trực tiếp biểu diễn tương tác phi tuyến xa toàn bàn. Tuy nhiên 7 biến thể Residual NNUE trên GPU (`OTN6 v1..v6`, `OTN7`, `OTN7-Lite`) dù tăng `+13..18 Elo` ở độ sâu cố định `D7` (và `+53.1 Elo` ở `D1`) vẫn bị mất `-0.48..-0.72 ply` khiến đấu ngang giờ 190 ván chỉ hòa **`+1.8 Elo`** (`87W-17D-86L`). Muốn bứt phá tiếp cần mạng phi tuyến lượng tử hóa sâu (INT8 AVX-512/VNNI hoặc GPU-batched MCTS) kèm hàng chục triệu mẫu `D10+`.
- **Độ phủ sách khai cuộc còn cục bộ:** 3 sách (`4-Hole` 12.9k, `Octagon-12` 9.4k, `Cross-16` 7.7k thế) tập trung quanh nhánh chính; gặp đối thủ chơi lệch lạ (anti-book) sớm ở ply 3–6 sẽ thoát sách và phải tính từ đầu.
- **Tính không tất định nhẹ ở trung cuộc:** Lazy SMP chia sẻ bảng băm `SharedTT` không khóa (`256 MB`) có thể đổi nhẹ nhánh cắt tỉa giữa các lần chạy (tàn cuộc exact vẫn bất biến toán học).

### Hạn chế
- **Không áp dụng được Retrograde Analysis thuần (Endgame Tablebase toàn bàn):** Khác Cờ Vua/Cờ Đam, Othello càng về cuối càng nhiều quân → lớp 0 ô trống phình to nhất (`Cross-16` $\sim 2^{48} \approx 2.8 \times 10^{14}$ trạng thái, chia $D_4$ vẫn $\sim 3.5 \times 10^{13}$ tốn hàng chục TB chỉ cho 1 lớp; `4-Hole` $\sim 2^{60}$), nước đi ngược (`un-flip`) không duy nhất sinh nhiều thế bất khả thi (unreachable), và 1 nước lật xuyên 8 ô không tách được bảng con độc lập. Giải chính xác thực tế chỉ khả thi bằng tìm kiếm xuôi (`Alpha-Beta/PVS + Exact Stability + df-pn`) từ khoảng `<= 25–27` ô trống.
- **Phạm vi trọng số `3/4` cấu trúc bàn:** `eval_20xu_v5.bin` và 3 sách chỉ huấn luyện cho **4-Hole, Octagon-12, Cross-16**. Bàn **Standard 8×8** hoặc mặt nạ `blocked` tùy ý (`GENERIC`) chạy bằng heuristic dự phòng (`evaluate_pos_fallback`, tắt MPC) nên yếu hơn các engine Othello 8×8 chuyên dụng (Edax/Egaroucid) nếu chưa huấn luyện riêng.
- **Yêu cầu phần cứng & kích thước mô hình:** Đạt tốc độ đỉnh trên CPU x86_64 có **AVX2 + BMI2 (`_pext_u64`)** (CPU thiếu BMI2 hoặc ARM64 chạy nhánh fallback chậm hơn) và GPU **OpenCL 1.2+** cho Tầng 2 huấn luyện. Tệp `eval_20xu_v5.bin` nặng `36.0 MB` không phù hợp thiết bị nhúng siêu ít RAM/ROM.
- **Độ rộng khoảng tin cậy thống kê:** Các cổng `36–60` ván (`±83..±116 Elo`) đủ khẳng định thắng áp đảo trước `main` (`SPRT H1 ACCEPTED`, `LLR=+3.98`), nhưng để đo chính xác chênh lệch nhỏ `~10–15 Elo` giữa các phiên bản sát trần (`v6` vs `v5`) cần hàng nghìn ván (`SPRT[0, 10]`).
