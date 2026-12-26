# Quy trình Kiến tạo & Tiến hóa Liên tục CPU ↔ GPU cho Thuật toán Cờ Lật (`v5`)

Tài liệu này mô tả đầy đủ kiến trúc 3 tầng, cơ sở toán học và quy trình kiểm chứng nghiêm ngặt để xây dựng bộ giải Generalized Othello/Reversi từ thao tác bit 64-bit đến giới hạn phần cứng x86_64 đa nhân kết hợp GPU OpenCL.

---

## Nguyên tắc cốt lõi (4 Định luật Bất biến)

1. **Tách biệt hoàn toàn miền huấn luyện và kiểm chứng (Zero-Overfit Gate):** Mọi mô hình và sách khai cuộc chỉ được thăng hạng khi thắng trên khai cuộc mù (unseen openings) theo cặp đổi màu Đen/Trắng cân bằng.
2. **Bảo toàn tính chính xác tuyệt đối ở tàn cuộc (`ex_flip == 0`):** Tuyệt đối không dùng Multi-ProbCut (MPC) trong tàn cuộc exact hoặc nút PV; trong trung cuộc chỉ áp dụng ETC ở nút scout ($\beta = \alpha + 1$) để không nhiễm bẩn PV.
3. **Đo ngang thời gian (Equal-Time A/B):** Mọi quyết định kiến trúc (mẫu 10-ô, số luồng, bảng băm, ngưỡng $z^*$, sách khai cuộc) phải chứng minh thắng lợi trên tiến trình độc lập ngang ngân sách thời gian (`500ms/nước`).
4. **Hợp nhất tri thức thay vì bỏ phí (Zero-Waste Linear Model Soup):** Không vứt bỏ thế hệ mới khi đứng một mình sát ngưỡng; khai thác tính tuyến tính của N-Tuple để pha trọng số $w_{\text{soup}} = (1-\alpha)w_{\text{champ}} + \alpha w_{\text{cand}}$ có cổng kiểm định kép GPU + CPU.

---

## Kiến trúc 3 tầng chuyên biệt theo phần cứng & ngôn ngữ

| Tầng | Ngôn ngữ & Phần cứng | Mã nguồn | Nhiệm vụ chuyên biệt |
|---|---|---|---|
| **Tầng 1 — Core Search & CPU Producer** | `C++17` (AVX2 + BMI2, 16 luồng CPU) | `engine/othello_engine.hpp`, `pipeline/02_train_v5.cpp`, `03_batch_loss_killer_v5.cpp`, `05_*`, `06_*`, `07_*` | Tìm kiếm Alpha-Beta/PVS/Lazy SMP, giải tàn cuộc chính xác `EX20–27`, tự đấu sâu `D7+EX16`, săn lỗi `D9+EX16`, đào & vá sách DAG, đấu trường ngang giờ |
| **Tầng 2 — GPU Compute & Optimizer** | `OpenCL C99` (`.cl`) + Host nạp động `OpenCL.dll` (`0` SDK) | `pipeline/kernels/ntuple_train_v5.cl`, `pipeline/02_gpu_trainer_v5.cpp` | Tự đấu song song `D3_GPU` không rảnh (`--until-stop`, `847–1,283` ván/s nhờ folded `short2` + branchless Kogge-Stone), huấn luyện **Joint 16-Phase Decoupled AdamW + Anchor-AdamW Loss-Killer (`0.53s`)**, Warm-Start (`--init-model`), quét **Linear Model Soup (`--soup-merge`)** (`3,072` ván trong `2.87s`) |
| **Tầng 3 — Continuous Orchestrator** | `Python 3` (stdlib thuần) | `pipeline/run_pipeline.py` | Biên dịch tăng dần → Cổng toán học → Chạy song song CPU Producer + GPU Worker → Loss-Killer → Soup Merge → Tự hiệu chuẩn `models/mpc_v5.cfg` → A/B Gate → Đào & Gate sách 3 bàn → Ghi `models/pipeline_history.json` |

---

## Giai đoạn 1: Bitboard 64-bit, Full-Segment Exact Stability & Bất biến Lõi

**Mã nguồn:** `engine/othello_engine.hpp`, `pipeline/01_test_simd_exact.cpp`, `pipeline/01_dfpn_solver.cpp`

- **Biểu diễn & SIMD:** `(me, opp, blocked)` 64-bit; `legal_moves_bb` và `compute_flips_bb` dùng Kogge-Stone 8 hướng không nhánh (AVX2 4 làn x86_64 / NEON 2 làn ARM64) đạt **`170+ MNPS`** trong tàn cuộc.
- **Full-Segment + Wall/Corner Exact Stability (`stable_discs_exact`):**
  - Ngoài lan truyền từ góc/tường, dùng Kogge-Stone 4 trục không nhánh chứng minh mọi quân nằm trên đoạn thẳng không bị chặn đã **kín ô trống** (`empty == 0` dọc trục) đều bất khả lật theo trục đó.
  - Siết chặt cả cận trên (`ub = total - 2*op_stab`) lẫn cận dưới (`lb = 2*my_stab - total`) ở `exact && depth >= 9`, giúp `C16_ex20` tăng tốc **`3.0×`** (`408ms → 136ms`, **`4.4–6.4×`** nhanh hơn `main`).
- **Cổng kiểm chứng (`01_test_simd_exact`):** `0/1,000,000` SIMD, `0/100,000` Full-Segment Stability vs oracle vét cạn 1D, `0/1,000,000` BMI2 PEXT.

---

## Giai đoạn 2: Hàm Đánh giá `OTHE v5` (12 Mẫu × 16 Pha Nội suy Mượt) & Tự đấu Song song CPU ↔ GPU

**Mã nguồn:** `pipeline/02_train_v5.cpp`, `pipeline/02_gpu_trainer_v5.cpp`, `pipeline/kernels/ntuple_train_v5.cl`

### 2.1 Kiến trúc `OTHE v5` & Tăng tốc phần cứng Stabilizer-Folded L2 BMI2 PEXT
- **12 mẫu đối xứng $D_4$ thiết kế riêng cho từng bàn** (`6` mẫu 10-ô + `6` mẫu 8-ô, đặc biệt có các mẫu 10-ô góc kép/ô hõm riêng cho `Octagon-12` và cánh `Cross-16`) $\times$ **16 pha nội suy tuyến tính mượt** (fixed-point 8-bit dùng bảng tra `emp_pos_x256[65]`, loại bỏ phép chia mỗi lá).
- **Stabilizer-Folded `i8/i16` L2-Resident `w_pairs` + BMI2 `_pext_u64`:** Gộp các đối xứng trùng mặt nạ 64-bit theo nhóm ổn định (`96 → 54..60` occurrences/lá, giảm `37.5–43.8%` lượt nạp), nén chính xác 100% không mất bit sang `int8_t` đôi (`768 KB/pha` nằm gọn L2 `1.25 MB`, giữ `int16_t` cho mẫu có $|w|>127$), đạt **`0/1,000,000`** sai lệch bit và đẩy tốc độ trung cuộc từ `37 → 60–63 MNPS` (`+63–69%`, `+1 ply`).
- **Tắt `stable_discs` thừa ở lá trung cuộc `v5`:** Do 12 mẫu `OTHE v5` đã học trực tiếp độ ổn định góc/cạnh, loại bỏ vòng lặp `stable_discs` trung cuộc (giữ nguyên `stable_discs_exact` ở tàn cuộc exact và `stab_w=6` cho `v3/v4`) tăng thêm `+3–5%` MNPS và thắng **`32W-1D-27L (+29.0 Elo, avg=+0.43)`** trên 60 ván A/B ngang giờ (`250ms`).

### 2.2 Huấn luyện Song song CPU ↔ GPU & Tối ưu Liên pha trên RTX 3050
- **CPU Producer (`02_train_v5`):** Tự đấu sâu **`D7+EX16`** có PVS + TT ordering ở gốc, xuất shard nhị phân phẳng `SHRD v1` (`24 B/mẫu`).
- **GPU Worker (`ntuple_train_v5.cl`):** Trong đúng thời gian CPU sinh dữ liệu, GPU RTX 3050 chạy liên tục tự đấu phủ rộng **`D3_GPU`** (`--until-stop`, **`847–1,283` ván/giây** sau khi fold `short2` 1-load + Kogge-Stone không nhánh, `0s` rảnh) phủ dày các trạng thái 10-ô hiếm (ablation giảm sạch `-0.108` disc `val_RMSE` trên tập holdout CPU `D7+EX16`).
- **Joint 16-Phase Decoupled AdamW + Inter-Phase Temporal Smoothness:** Tối ưu **trực tiếp** công thức nội suy suy luận $\hat{y} = (1-f)E_{ph_0} + f E_{ph_0+1}$ đồng thời trên cả 16 pha với phạt độ trơn liên pha $\lambda_{\text{tv}}\|w_{ph+1}-w_{ph}\|^2$, ép **100.000% phản đối xứng màu** ($w(\text{swap}(p)) = -w(p)$) và co rút Empirical-Bayes trên GPU (`~16s` cho `4–5M` mẫu).

---

## Giai đoạn 3: Loss-Killer v5 trên GPU, Warm-Start & Linear Model Soup (Không bỏ phí thế hệ)

**Mã nguồn:** `pipeline/03_batch_loss_killer_v5.cpp`, `pipeline/02_gpu_trainer_v5.cpp`

1. **Loss-Killer v5 (GPU Anchor-AdamW):** Đấu gauntlet `1,000` ván/bàn/vòng trước nhà vô địch & `D6-Heur`, phẫu thuật đối chiếu `D9+EX16` trên các nước sai lầm, đẩy bước tinh chỉnh phạt neo L2 (`--l2-anchor`, `--shrink 0`) thẳng sang GPU RTX 3050 (**`0.53s`** cho `92k×2` mẫu × 8 epoch, tự fallback CPU, giữ `5%` holdout sạch trên tập anchor) + **EMA 50/50 Soup Fallback**.
2. **GPU Warm-Start (`--init-model`):** Kế thừa trực tiếp trọng số nhà vô địch (bảo toàn bộ đếm lượt thăm trạng thái hiếm) giúp hạ `val_RMSE` của `Octagon-12` xuống kỷ lục **`3.703`** chỉ trong **`5.05s`** trên RTX 3050.
3. **GPU-Screened Linear Model Soup (`--soup-merge`):** Do `OTHE v5` tuyến tính tuyệt đối theo $w$, pha $w_{\text{soup}} = (1-\alpha)w_{\text{champ}} + \alpha w_{\text{cand}}$ tự động bảo toàn phản đối xứng và giảm phương sai với **0 chi phí suy luận**. GPU quét $\alpha \in \{0.20, 0.35, 0.55, 0.80, 1.00\}$ (`1,024` ván `D3_GPU`/mức) rồi kiểm định mù `160` ván CPU `D8+EX16` — đưa Gen-2 vượt Gen-1 trên **3/3 bàn (`261W-27D-192L`, `57.2%`, `+50.4 Elo`)** chồng lên **`+118.0 Elo`** của Gen-1 vs `v4_hybrid`.

---

## Giai đoạn 4: Runtime Multi-ProbCut (`models/mpc_v5.cfg`) & Tự chọn $z^*$ Không biên dịch lại

**Mã nguồn:** `pipeline/05_calibrate_mpc_v4.cpp`, `pipeline/05_ab_mpc_v4.cpp`, `models/mpc_v5.cfg`

- Mỗi `TrainedBoardEval` tự nạp bảng $(a, \sigma, z^*)$ từ `<model>.mpc` hoặc `models/mpc_v5.cfg` khi tải mô hình `OTHE v5`.
- Giữa Gen-1 và Gen-2, `MPC_SIGMA` giảm tiếp 15–25% (`Oct12 s2 d=9→3: 45→37`, `C16 s0 d=4→1: 26→20`).
- Kiểm định A/B ngang giờ (`80ms/nước`, 150 ván/mức $z$) sau khi làm sạch `stab_w=0` tự chọn $z^* = \{2.40, 2.10, 2.10\}$ vào `models/mpc_v5.cfg`: **`4-Hole +164.1 Elo`**, **`Octagon-12 +70.4 Elo (+3.38 ply)`**, **`Cross-16 +56.1 Elo (+3.26 ply)`** trước `MPC=OFF`.

---

## Giai đoạn 5: Đào Sách Khai cuộc 3 Bàn, Sửa khóa `hash_book` & Cổng `500ms/nước`

**Mã nguồn:** `pipeline/06_fast_batch_doe.cpp`, `pipeline/06_book_blunder_hunter.cpp`

- Vá lỗi nghiêm trọng của kho gốc (`01_dfpn_solver`, `06_fast_batch_doe`, `06_book_blunder_hunter` ghi nhầm khóa `hash_pos` thay vì `hash_book` làm tỷ lệ trúng sách = 0%).
- Đào Batch Minimax DOE (bật MPC trung cuộc, 2GB TT) + vá phẫu thuật đa phòng thủ qua Exact Playoff, rồi ép qua **cổng `500ms/nước` vs NO-BOOK (`--plies 2`, 16 ván/bàn)**:
  - **`4-Hole` → `models/4hole_v5.bin` (`12,918` thế):** **`9W-0D-7L` (`56.2%`, `+43.7 Elo`, `avg=+0.44`)** — **ĐẠT**.
  - **`Octagon-12` → `models/oct12_v5.bin` (`9,374` thế, đào sâu `D14/D17 + EX22`, `0` lỗi Blunder Hunter `D16`):** thắng **`10W-4D-2L` (`75.0%`, `+190.8 Elo`, `avg=+3.25`)** trước bản cũ `D11/D14` và hòa `5W-6D-5L` tiết kiệm `21%` đồng hồ trước NO-BOOK — **ĐẠT**.
  - **`Cross-16` → `models/cross_v5.bin` (`7,674` thế, đào sâu `D14/D17 + EX22`, vá `D16 + EX22`):** **`10W-2D-4L` (`68.8%`, `+137.0 Elo`, `avg=+0.88`, `ex_flip=0/10`)** — **ĐẠT** (thay thế bản nháp `D11/D14` bị loại trước đó).

---

## Giai đoạn 6: Lõi Tìm kiếm Song song PC/Server & Chứng minh Cuối cùng vs `main`

**Mã nguồn:** `engine/othello_engine.hpp`, `pipeline/07_verify_engine.cpp`, `pipeline/07_h2h_worker.cpp`, `pipeline/07_ab_arena.py`

- **Các nâng cấp lõi tìm kiếm so với `main` (`6b70ea8`):**
  1. **4-Way 64B Cache-Line Lock-Free `SharedTT` (`256 MB` mặc định trên PC)** + băm **128-bit 2-MUL `wyhash`** + TT prefetch.
  2. **Persistent Worker Thread Pool** (triệt tiêu chi phí tạo/hủy luồng mỗi nước; sửa kẹt spin-loop ở Phase 2b; mở rộng tuyến tính tới 16 luồng).
  3. **Sửa lỗi Partial-Iteration Salvage** (`apply_partial_salvage` không bao giờ để nước cũ bị bác bỏ quay lại vị trí #0) + **RAII `ScopedMpcZ`** + chặn MPC khi bàn `GENERIC`/không có mô hình.
  4. **ETC chính xác trong tàn cuộc (`depth >= 9`) & chỉ ở nút scout (`beta == alpha + 1`) trong trung cuộc**, **Single-Move Fastpath**, **History Heuristic**, **FFO + `op_cmob` + PEXT ordering**, **unrolled `eval_end1..4`** với `ADJ_MASK` và ưu tiên 1-lỗ lẻ, **Pure Minimax** mặc định trung cuộc, và **co giãn ngân sách tàn cuộc thích ứng (`endgame_ms` / `exact_limit` tỷ lệ theo `time_ms`)** triệt tiêu kẹt `7,000ms` khi đánh cờ nhanh (`<= 500ms`) trong khi giữ nguyên `EX25–27` khi phân tích sâu (`>= 2000ms`).
  5. **Nâng cấp Lõi Tìm kiếm `Search v6` (`+24` dòng thực trong `engine/othello_engine.hpp`):**
     - Tách `__attribute__((noinline))` `evaluate_pos_fallback` khỏi hot-path `evaluate_pos_with_pe` giảm tràn thanh ghi x64.
     - Mở rộng giải tàn cuộc không TT (`negamax_end_fast`) lên **`exact && depth <= 6`**, tăng tốc `EX20` **`1.4–1.5×`** (`135–166 MNPS` ở 8 luồng, `0` sai lệch).
     - Sắp xếp nước tầng trên kiểu Edax: hạ ngưỡng PEXT tàn cuộc `depth >= 13 → 11`; thêm `-evaluate_pos_with_pe` ở trung cuộc `depth >= 9..12` và shallow search `d=1` ở `depth >= 13`.
     - Mở **Recursive Multi-ProbCut (`rec_mpc = (d_s >= 4)`) kèm biên cộng dồn phương sai `+30`** (`z_eff + 30`), tránh vét cạn `D8..D12` trong các probe sâu `D14..D22`, đẩy 8T `bench` từ `60.98 → 75.95 MNPS (+24.5%)` (`Oct_mid38 D18→D20`, `C16_mid34 D20→D21`).
     - Hỗ trợ giới hạn luồng mát CPU `OTHELLO_THREADS` đồng nhất cả trong `05_calibrate_mpc_v4`.
- **Chứng minh cuối cùng ngang giờ (tiến trình cô lập vs `main` đóng băng `6b70ea8` + `eval_20xu_v4_hybrid.bin`):**
  - **H2H #1 (`500ms`, thuần NO-BOOK, 30 ván `plies=6`):** **`16W-4D-10L` (`60.0%`, `+70.4 Elo`, `avg=+3.17`, `ex_flip=0/16`)** — thắng cả **3/3 bàn**, sâu hơn `+1.08..+2.20 ply` trên cả 3 bàn (`4H 60.7 vs 36.7`, `Oct12 121.8 vs 71.5`, `C16 125.6 vs 73.1 MNPS`).
  - **H2H #2 (`500ms`, đủ `3/3` sách vs `main + cross.bin`, 30 ván `plies=2`):** **`17W-4D-9L` (`63.3%`, `+94.9 Elo`, `avg=+3.93`, `ex_flip=0/17`)**.
  - **H2H #3 (`300ms`, đo nghẽn thực chiến seed mù `20261226`, 36 ván `plies=2`):** **`27W-1D-8L` (`76.4%`, `+204.0 Elo`, `avg=+3.44`, `ex_flip=0/27`)** — `4H 9W-3L`, `Oct12 7W-5L`, `C16 11W-1D-0L` (bất bại), tổng thời gian thực bot mới chỉ **`112.6s`** so với `596.0s` của `main` (**`5.29×` nhanh hơn thực tế**, `max <= 917ms`, hết kẹt `7000ms`).
  - **Gate 1 — `Search v6` vs `v5` đóng băng (`250ms`, NO-BOOK, 60 ván `plies=4`, 8T):** **`27W-8D-25L` (`51.7%`, `+11.6 Elo`, `avg=+0.50`, `ex_flip=0/27`)** — dương quân, sâu hơn (`+0.24 / +0.64 / +0.53 ply`) và nhanh hơn (`+1.2% / +15.8% / +20.9%` MNPS) trên cả **3/3 bàn** (gộp 2 seed mù 120 ván: `57W-10D-53L`, `avg=+0.43`, `ex_flip=0/57`).
  - **Gate 2 — `Search v6` + `3/3` sách + `--sharpA 0.35` vs `main` (`250ms`, 8T, `plies=2`, `--sprt 0,150`):** **`22W-6D-8L` (`69.4%`, `+142.6 Elo`, `avg=+5.14`, `LLR=+3.98`, `SPRT H1 ACCEPTED`, `ex_flip=0/22`)** — thắng cả **3/3 bàn**: `4H 9W-0D-3L (+190.8 Elo, avg=+12.58)`, `Oct12 6W-3D-3L (+88.7 Elo)`, `C16 7W-3D-2L (+154.1 Elo)`.
- **Kiểm định bác bỏ (Ablation không phát hành):** 7 kiến trúc Residual NNUE trên GPU (`OTN6 v1..v6`, `OTN7` 12-Pattern Vector Embedding, `OTN7-Lite`) dù bit-exact (`0/200k`) và cộng `+13..18 Elo` ở độ sâu cố định `D7+EX14` nhưng chỉ đạt **`87W-17D-86L` (`+1.8 Elo` hòa thống kê)** qua **190 ván ngang giờ (`200–250ms`, 8T)** do hao `-0.48..-0.72 ply` tốc độ; tương tự, ProbCut nông `d=3→0` làm giảm MNPS và tụt `Cross-16`. Cả hai đều bị loại theo nguyên tắc chỉ phát hành thứ thắng trên đồng hồ thực.
