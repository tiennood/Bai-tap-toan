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
| **Tầng 2 — GPU Compute & Optimizer** | `OpenCL C99` (`.cl`) + Host nạp động `OpenCL.dll` (`0` SDK) | `pipeline/kernels/ntuple_train_v5.cl`, `pipeline/02_gpu_trainer_v5.cpp` | Tự đấu song song `D3_GPU` không rảnh (`--until-stop`, `476–822` ván/s), huấn luyện **Joint 16-Phase Decoupled AdamW + Temporal Smoothness** (~16s cho `4–5M` mẫu), Warm-Start (`--init-model`), quét **Linear Model Soup (`--soup-merge`)** trên 1,024 ván/mức $\alpha$ |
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

### 2.1 Kiến trúc `OTHE v5` & Tăng tốc phần cứng BMI2 PEXT
- **12 mẫu đối xứng $D_4$ thiết kế riêng cho từng bàn** (`6` mẫu 10-ô + `6` mẫu 8-ô, đặc biệt có các mẫu 10-ô góc kép/ô hõm riêng cho `Octagon-12` và cánh `Cross-16`) $\times$ **16 pha nội suy tuyến tính mượt** (fixed-point 8-bit).
- **Single-Pass Interleaved `w_pairs` + BMI2 `_pext_u64`:** Trích chỉ số cơ số 3 bằng `_pext_u64` + bảng tra `5+5 bit` nằm gọn trong L1d; đóng gói cặp pha kề `{w[ph], w[ph+1]}` thành 1 từ 32-bit để nội suy mượt chỉ tốn **1 lần truy cập cache line** thay vì 2.

### 2.2 Huấn luyện Song song CPU ↔ GPU & Tối ưu Liên pha trên RTX 3050
- **CPU Producer (`02_train_v5`):** Tự đấu sâu **`D7+EX16`** có PVS + TT ordering ở gốc, xuất shard nhị phân phẳng `SHRD v1` (`24 B/mẫu`).
- **GPU Worker (`ntuple_train_v5.cl`):** Trong đúng thời gian CPU sinh dữ liệu, GPU RTX 3050 chạy liên tục tự đấu phủ rộng **`D3_GPU`** (`--until-stop`, `476–822` ván/giây, `0s` rảnh) phủ dày các trạng thái 10-ô hiếm (ablation giảm sạch `-0.108` disc `val_RMSE` trên tập holdout CPU `D7+EX16`).
- **Joint 16-Phase Decoupled AdamW + Inter-Phase Temporal Smoothness:** Tối ưu **trực tiếp** công thức nội suy suy luận $\hat{y} = (1-f)E_{ph_0} + f E_{ph_0+1}$ đồng thời trên cả 16 pha với phạt độ trơn liên pha $\lambda_{\text{tv}}\|w_{ph+1}-w_{ph}\|^2$, ép **100.000% phản đối xứng màu** ($w(\text{swap}(p)) = -w(p)$) và co rút Empirical-Bayes trên GPU (`~16s` cho `4–5M` mẫu).

---

## Giai đoạn 3: Loss-Killer v5, Warm-Start & Linear Model Soup (Không bỏ phí thế hệ)

**Mã nguồn:** `pipeline/03_batch_loss_killer_v5.cpp`, `pipeline/02_gpu_trainer_v5.cpp`

1. **Loss-Killer v5:** Đấu gauntlet `1,000` ván/bàn/vòng trước nhà vô địch & `D6-Heur`, phẫu thuật đối chiếu `D9+EX16` trên các nước sai lầm, bổ sung **EMA 50/50 Soup Fallback** chống vứt bỏ vòng huấn luyện trượt sát ngưỡng.
2. **GPU Warm-Start (`--init-model`):** Kế thừa trực tiếp trọng số nhà vô địch (bảo toàn bộ đếm lượt thăm trạng thái hiếm) giúp hạ `val_RMSE` của `Octagon-12` xuống kỷ lục **`3.703`** chỉ trong **`5.05s`** trên RTX 3050.
3. **GPU-Screened Linear Model Soup (`--soup-merge`):** Do `OTHE v5` tuyến tính tuyệt đối theo $w$, pha $w_{\text{soup}} = (1-\alpha)w_{\text{champ}} + \alpha w_{\text{cand}}$ tự động bảo toàn phản đối xứng và giảm phương sai với **0 chi phí suy luận**. GPU quét $\alpha \in \{0.20, 0.35, 0.55, 0.80, 1.00\}$ (`1,024` ván `D3_GPU`/mức) rồi kiểm định mù `160` ván CPU `D8+EX16` — đưa Gen-2 vượt Gen-1 trên **3/3 bàn (`261W-27D-192L`, `57.2%`, `+50.4 Elo`)** chồng lên **`+118.0 Elo`** của Gen-1 vs `v4_hybrid`.

---

## Giai đoạn 4: Runtime Multi-ProbCut (`models/mpc_v5.cfg`) & Tự chọn $z^*$ Không biên dịch lại

**Mã nguồn:** `pipeline/05_calibrate_mpc_v4.cpp`, `pipeline/05_ab_mpc_v4.cpp`, `models/mpc_v5.cfg`

- Mỗi `TrainedBoardEval` tự nạp bảng $(a, \sigma, z^*)$ từ `<model>.mpc` hoặc `models/mpc_v5.cfg` khi tải mô hình `OTHE v5`.
- Giữa Gen-1 và Gen-2, `MPC_SIGMA` giảm tiếp 15–25% (`Oct12 s2 d=9→3: 45→37`, `C16 s0 d=4→1: 26→20`).
- Kiểm định A/B ngang giờ (`80ms/nước`, 360 ván) xác nhận $z^* = \{2.40, 2.40, 2.40\}$ đạt **`101W-19D-60L` (`61.4%`, `+80.6 Elo`)** trước `MPC=OFF`.

---

## Giai đoạn 5: Đào Sách Khai cuộc 3 Bàn, Sửa khóa `hash_book` & Cổng `500ms/nước`

**Mã nguồn:** `pipeline/06_fast_batch_doe.cpp`, `pipeline/06_book_blunder_hunter.cpp`

- Vá lỗi nghiêm trọng của kho gốc (`01_dfpn_solver`, `06_fast_batch_doe`, `06_book_blunder_hunter` ghi nhầm khóa `hash_pos` thay vì `hash_book` làm tỷ lệ trúng sách = 0%).
- Đào `D11/D14 + EX20` (bật MPC trung cuộc, 2GB TT) + vá phẫu thuật `D14 + EX20` qua playoff đa phòng thủ, rồi ép qua **cổng `500ms/nước` vs NO-BOOK (`--plies 2`, 16 ván/bàn)**:
  - **`4-Hole` → `models/4hole_v5.bin` (`12,918` thế):** **`9W-0D-7L` (`56.2%`, `+43.7 Elo`, `avg=+0.44`)** — **ĐẠT**.
  - **`Octagon-12` → `models/oct12_v5.bin` (`12,602` thế):** **`9W-2D-5L` (`62.5%`, `+88.7 Elo`, `avg=+1.00`)** — **ĐẠT**.
  - **`Cross-16` (`D11/D14` nháp):** `3W-7D-6L` (`40.6%`) vì ở `500ms` lõi `v5` tự tìm sâu tới `D16.73` (`120 MNPS`) — **LOẠI** đúng kỷ luật cổng chặn.

---

## Giai đoạn 6: Lõi Tìm kiếm Song song PC/Server & Chứng minh Cuối cùng vs `main`

**Mã nguồn:** `engine/othello_engine.hpp`, `pipeline/07_verify_engine.cpp`, `pipeline/07_h2h_worker.cpp`, `pipeline/07_ab_arena.py`

- **Các nâng cấp lõi tìm kiếm so với `main` (`6b70ea8`):**
  1. **4-Way 64B Cache-Line Lock-Free `SharedTT` (`256 MB` mặc định trên PC)** + băm **128-bit 2-MUL `wyhash`** + TT prefetch.
  2. **Persistent Worker Thread Pool** (triệt tiêu chi phí tạo/hủy luồng mỗi nước; sửa kẹt spin-loop ở Phase 2b; mở rộng tuyến tính tới 16 luồng).
  3. **Sửa lỗi Partial-Iteration Salvage** (`apply_partial_salvage` không bao giờ để nước cũ bị bác bỏ quay lại vị trí #0) + **RAII `ScopedMpcZ`** + chặn MPC khi bàn `GENERIC`/không có mô hình.
  4. **ETC chính xác trong tàn cuộc (`depth >= 9`) & chỉ ở nút scout (`beta == alpha + 1`) trong trung cuộc**, **Single-Move Fastpath**, **History Heuristic**, **FFO + `op_cmob` + PEXT ordering**, **unrolled `eval_end1..4`** với `ADJ_MASK` và ưu tiên 1-lỗ lẻ, **Pure Minimax** mặc định trung cuộc.
- **Chứng minh cuối cùng ngang giờ (`500ms/nước`, tiến trình cô lập vs `main` đóng băng `6b70ea8`):**
  - **H2H #1 (Thuần NO-BOOK, 30 ván `plies=6`):** **`16W-1D-13L` (`55.0%`, `+34.9 Elo`, `avg=+2.97`, `ex_flip=0/16`)**.
  - **H2H #2 (Thực chiến có sách đã qua cổng, 30 ván `plies=2`):** **`16W-5D-9L` (`61.7%`, `+82.6 Elo`, `avg=+2.43`, `ex_flip=0/16`)** — thắng cả **3/3 bàn** (`4-Hole 7W-1D-2L +190.8 Elo`, `Octagon-12 5W-1D-4L +34.9 Elo`, `Cross-16 4W-3D-3L +34.9 Elo / +1.62 ply`).
