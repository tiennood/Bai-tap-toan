# Quy trình 7 Giai đoạn Kiến tạo Thuật toán Tìm kiếm Trò chơi Hoàn hảo

Tài liệu này mô tả đầy đủ quy trình kỹ thuật và toán học để xây dựng một thuật toán cờ lật tổng quát (Generalized Reversi/Othello trên bàn cờ có ô bị chặn bất kỳ) từ nền tảng thao tác bit đến giới hạn vật lý của phần cứng đa nhân hiện đại.

---

## Nguyên tắc cốt lõi (4 Định luật Bất biến)

1. **Tách biệt hoàn toàn miền dữ liệu huấn luyện và miền kiểm chứng (Zero-Overfit Gate):** Mọi bản nâng cấp chỉ được chấp nhận khi thắng trên bộ khai cuộc mù (unseen openings) theo cặp đổi màu Đen/Trắng cân bằng.
2. **Bảo toàn tính chính xác tuyệt đối ở tàn cuộc (`ex_flip == 0`):** Không bao giờ dùng cắt tỉa xấp xỉ (như Multi-ProbCut) ở nhánh tàn cuộc chính xác hoặc nhánh chính PV; không bao giờ ghi điểm xấp xỉ vào slot exact của bảng băm chuyển vị (Transposition Table).
3. **Đo ngang thời gian (Equal-Time A/B), không chỉ đo cùng độ sâu:** Một hàm đánh giá nặng hơn có thể chính xác hơn ở cùng độ sâu nhưng yếu hơn ở cùng thời gian thực nếu làm tụt NPS. Mọi quyết định trọng số, độ lớn bảng mẫu hay ngưỡng cắt tỉa đều phải qua trận đấu ngang thời gian.
4. **Tối ưu đồng bộ Thuật toán + Kiến trúc Phần cứng:** Song song hóa phải xóa được điểm nghẽn đuôi (tail stall), bảo vệ cache L1/L2/L3 và né vùng bóp xung nhiệt (thermal throttling).

---

## Giai đoạn 1: Biểu diễn Trạng thái Bitboard 64-bit & Chứng minh Bất biến

**Mã nguồn:** `engine/othello_engine.hpp`, `pipeline/01_test_simd_exact.cpp`, `pipeline/01_dfpn_solver.cpp`

- Mỗi thế cờ được nén gọn vào đúng **3 thanh ghi 64-bit**: `(me, opp, blocked)`.
- Toàn bộ sinh nước đi hợp lệ (`legal_moves_bb`) và tính quân bị lật (`compute_flips_bb`) dùng thuật toán **Kogge-Stone song song 8 hướng**:
  - Trên x86_64: vector hóa 4 làn song song bằng **AVX2** (`_mm256_sllv_epi64` / `_mm256_srlv_epi64`).
  - Trên ARM64: vector hóa 2 làn bằng **ARM NEON** (`vshlq_u64` / `vtstq_u64`).
- Tính lân cận 8 hướng (`dilate_8`) nén từ 8 lệnh dịch có nhánh xuống còn **5 phép toán bit không nhánh**:
  $$h = x \lor ((x \land \text{NOT\_H}) \ll 1) \lor ((x \land \text{NOT\_A}) \gg 1), \quad \text{dilate}_8(x) = h \lor (h \ll 8) \lor (h \gg 8)$$
- **Cổng kiểm chứng:** `01_test_simd_exact.cpp` đối chiếu `100.000` trạng thái ngẫu nhiên giữa AVX2/NEON và bản tham chiếu scalar từng bit (yêu cầu `0` sai khác).
- Với các bàn hẹp (như `Cross-16` chỉ 44 ô trống), `01_dfpn_solver.cpp` cài đặt **df-pn (Depth-First Proof-Number Search)** chuẩn bị nền tảng chứng minh thắng/hòa tuyệt đối.

---

## Giai đoạn 2: Thiết kế Hàm Đánh giá N-Tuple (`OTHE v4`) & Tự đấu Quy mô lớn

**Mã nguồn:** `pipeline/02_train_v4.cpp`

### 2.1 Kiến trúc N-Tuple theo cấu trúc bàn & phân pha
Hàm đánh giá tuyến tính kết hợp **8 mẫu N-Tuple đối xứng $D_4$** với **7 đặc trưng toàn cục** (`mobility`, `potential_mobility`, `frontier`, `parity`, `corner_mobility`, `pass`, `bias`) trên **12 pha thời gian** theo số ô trống:
- **Mô hình `OTHE v4`:** `3` mẫu 10-ô ($3^{10} = 59.049$ trạng thái) + `5` mẫu 8-ô ($3^8 = 6.561$ trạng thái) $\times$ `12` pha.
- **Tập chỉ số cơ số 3 không rẽ nhánh (Branchless Gather):** Lợi dụng bất biến `me & opp == 0`, mỗi ô $s_k$ sinh đúng $0, 1, 2$ bằng công thức `((me >> s_k) & 1) + (((opp >> s_k) & 1) << 1)`, triệt tiêu hoàn toàn branch misprediction trên CPU siêu vô hướng.

### 2.2 Huấn luyện tự đấu sạch & Phản đối xứng màu tuyệt đối
- Sinh **24.000 ván tự đấu không nhiễu/bàn** (`~5,66 triệu` mẫu trạng thái), gán nhãn bằng **hiệu số quân thực cuối ván** (exact terminal disc differential) thay vì nhãn heuristic nhiễu.
- Tối ưu hóa bằng SGD/Ridge chuẩn hóa $L_2$, sau mỗi epoch ép **tính phản đối xứng màu tuyệt đối 100%**:
  $$w(\text{swap}(p)) = -w(p) \quad \forall p \in \{0, 1, 2\}^k$$
  Đảm bảo đánh giá luôn chuẩn tổng bằng không: $E(\text{me}, \text{opp}) = -E(\text{opp}, \text{me})$.

---

## Giai đoạn 3: Vòng lặp Triệt tiêu Trận thua Song song (`Batch Loss-Killer`)

**Mã nguồn:** `pipeline/03_batch_loss_killer_v4.cpp`

Sau khi có mô hình nền `eval_20xu_v4_base.bin`, thuật toán tự sửa điểm mù theo triết lý **Hard-Negative Mining có cổng chặn chống học vẹt**:
1. Cho mô hình hiện tại đấu song song **16 luồng** trên đấu trường 4 tầng đối thủ (từ heuristic sâu đến phiên bản vô địch tiền nhiệm).
2. Thu gom toàn bộ trạng thái nằm trên các **ván thua** và các nút sai lệch đánh giá lớn nhất.
3. Gán lại nhãn chuẩn bằng tìm kiếm sâu + tàn cuộc chính xác rồi cập nhật trọng số với hệ số học nhỏ và trộn dữ liệu nền để tránh quên kiến thức cũ (catastrophic forgetting).
4. **Cổng thăng hạng nghiêm ngặt (Strict Promotion Gate):** Chỉ lưu bản mới khi cải thiện tỷ lệ thắng trên **tập 160 ván mù hoàn toàn tách biệt** và thắng H2H trước nhà vô địch cũ.

---

## Giai đoạn 4: Đóng gói Mô hình Lai Tối ưu theo từng Bàn (`Hybrid Model Packing`)

**Mã nguồn:** `pipeline/04_pack_hybrid_v4.py`

Không giả định một kích thước mẫu duy nhất luôn thắng trên mọi bàn cờ:
- Trên `4-Hole` (56 ô) và `Cross-16` (44 ô): mẫu 10-ô `v4` tăng mạnh khả năng đọc thế góc/cánh.
- Trên `Octagon-12` (48 ô): kiểm nghiệm thực nghiệm cho thấy mẫu 8-ô `v3` nén gọn hơn trong cache L2 và tổng quát hóa tốt hơn ở thế đối xứng 8 góc.
- `04_pack_hybrid_v4.py` chứng minh ánh xạ pha `ph12 // 2 == ph6` khớp 100% và ghép thành tệp lai duy nhất **`models/eval_20xu_v4_hybrid.bin`** (`11,34 MB`).

---

## Giai đoạn 5: Hồi quy Multi-ProbCut (MPC) & Kiểm định Tham số A/B

**Mã nguồn:** `pipeline/05_calibrate_mpc_v4.cpp`, `pipeline/05_ab_mpc_v4.cpp`, `pipeline/05_ab_stab_game.cpp`

### 5.1 Hiệu chỉnh thống kê Multi-ProbCut (MPC)
Giữa điểm đánh giá ở độ sâu nông $v_{d'}$ và độ sâu sâu $v_d$ tồn tại quan hệ tuyến tính thống kê:
$$v_d = a \cdot v_{d'} + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$
(hệ số tự do $b = 0$ do tính phản đối xứng tuyệt đối của `OTHE v4`).

- `05_calibrate_mpc_v4.cpp` chạy trên 16 luồng để ước lượng hồi quy cặp $(a, \sigma)$ cho **3 bàn $\times$ 4 giai đoạn $\times$ 6 cặp độ sâu** $(4\to 1, 5\to 1, 6\to 2, 7\to 3, 8\to 4, d\to d-6)$.
- Khi tìm kiếm tại nút cửa sổ rỗng ($\beta = \alpha + 1$, **tuyệt đối không áp dụng ở PV và tàn cuộc exact**), cắt tỉa nếu:
  $$v_{d'} \ge \frac{\beta + z \cdot \sigma}{a} \implies \text{fail-high }(\beta), \qquad v_{d'} \le \frac{\alpha - z \cdot \sigma}{a} \implies \text{fail-low }(\alpha)$$
- `05_ab_mpc_v4.cpp` đấu A/B ngang giờ (`80ms/nước`, 360 ván) tìm ra ngưỡng tin cậy tối ưu riêng cho từng bàn:
  $$z^* = \{2.40\text{ (4-Hole)},\; 2.10\text{ (Octagon-12)},\; 2.40\text{ (Cross-16)}\}$$
  Mang lại **`+34.9 Elo` (`+0.83 ply`)** trên 4-Hole, **`+161.2 Elo` (`+1.67 ply`)** trên Octagon-12 và **`+64.4 Elo` (`+0.97 ply`)** trên Cross-16.

### 5.2 Tối ưu trọng số ổn định biên (`stab_w`)
- `05_ab_stab_game.cpp` kiểm nghiệm hệ số thưởng quân ổn định (exact stable discs): giảm từ `22 → 6` loại bỏ sự cộng trùng với N-Tuple, tăng **`+76 Elo` trên Cross-16** và **`+47 Elo` trên Octagon-12**.

---

## Giai đoạn 6: Đào Sách Khai cuộc (Batch Minimax DOE) & Săn Lỗ hổng Đối xứng $D_4$

**Mã nguồn:** `pipeline/06_fast_batch_doe.cpp`, `pipeline/06_book_blunder_hunter.cpp`

1. **Batch Minimax DOE (`06_fast_batch_doe.cpp`):** Mở rộng đồ thị khai cuộc (DAG) có chủ đích theo sai lệch đánh giá, giải sâu từng nút lá và truyền ngược giá trị Minimax về gốc, đóng gói sang định dạng nhị phân tìm kiếm nhị phân $O(\log N)$ `OTHB v1`.
2. **Săn lỗ hổng & Vá phẫu thuật (`06_book_blunder_hunter.cpp`):** Cho bộ giải sâu tự đối kháng trực diện với sách khai cuộc để tìm nhánh bị bẫy, tính lời giải chính xác cho nhánh lỗi rồi vá đồng bộ cả **8 phép biến đổi đối xứng $D_4$** (xoay/lật) vào `models/cross.bin` (`41.634` thế cờ).
3. **Kỷ luật loại bỏ sách yếu:** Chỉ giữ lại sách khi chứng minh thắng bản không sách (NO-BOOK) ở độ sâu thực tế của thiết bị mục tiêu (do đó giữ `cross.bin` cho Cross-16, loại bỏ sách nông của 4-Hole & Octagon-12).

---

## Giai đoạn 7: Kiến trúc Song song Giới hạn Vật lý & Chứng minh Đa tầng

**Mã nguồn:** `engine/othello_engine.hpp`, `pipeline/07_verify_engine.cpp`, `pipeline/07_proof_1k_v300.cpp`, `pipeline/07_ladder_v300.cpp`

### 7.1 Triệt tiêu nghẽn phần cứng & song song hóa (v3.2)
1. **True Lazy SMP thay cho Root-Split:** Root-Split bị nghẽn đuôi nghiêm trọng khi nước PV #0 chiếm 50–80% cây tìm kiếm (khiến các nhân còn lại nhàn rỗi tại `th.join()`). Lazy SMP cho toàn bộ nhân lớn cùng tìm kiếm chung gốc qua bảng băm lock-free với phân tán độ sâu (`md + 1/2`) và nhiễu nhẹ thứ tự nước đi không-TT; áp dụng cho **cả trung cuộc, WDL `[0,+1]/[-1,0]` và tàn cuộc Exact Margin**.
2. **Bảng băm 2-Way Lock-Free `SharedTT` (`128 MB`):** Mỗi bucket gồm 2 slot nằm gọn trong nửa cache line (`32 B`): `slot[0]` ưu tiên độ sâu/exact (chống nút nông `d=2` đè mất nhánh sâu `d=16..20`), `slot[1]` thay thế luôn (always-replace). Dùng khóa XOR lock-free an toàn tuyệt đối giữa các luồng.
3. **Aspiration Window & Partial-Iteration Salvage:** Cửa sổ kỳ vọng `±45` cắt ~25% nút PV khi điểm ổn định; nếu hết giờ giữa chừng ở độ sâu $d$ sau khi đã chứng minh được một nước mới mạnh hơn nước #0, hệ thống giữ lại nước mới thay vì vứt bỏ công sức.
4. **Hàng đợi ưu tiên tàn cuộc + Leaf-Fast 1..4 ô trống:** Tách riêng bộ giải thanh ghi không dùng TT cho `1..4` ô trống cuối (`~85%` tổng số nút tàn cuộc), lọc trước `empty & dilate_8(opp)`, kết hợp cắt tỉa cận trên bằng quân ổn định đối thủ (Exact Stability Upper Bound) và sắp xếp FFO (Fastest-First Ordering).
5. **Horizon-Trap Tiebreak có ràng buộc an toàn:** Trong dải hòa chặt ($\epsilon = 0$ ở tàn cuộc exact; $\epsilon \le 0.20..0.55$ quân ở trung cuộc), chọn nước tối đa hóa "vực sâu phản đòn" trước đối thủ nhìn nông $D1/D3$ (tắt TT khi mô phỏng đối thủ nông) mà **tuyệt đối không hy sinh giá trị Minimax**.
6. **Ghim nhân lớn Big+Prime & Điều tiết nhiệt (`CpuTopology`):** Trên SoC không đồng nhất (như `1×X4 + 5×A720 + 2×A520`), tự đọc `cpuinfo_max_freq` để ghim luồng tìm kiếm vào cụm nhân lớn/chính, tách luồng ponder sang các nhân lớn nguội hơn để nhân Prime hạ nhiệt giữa các lượt.

### 7.2 Bộ 3 Cổng Chứng minh Cuối cùng
- **`07_verify_engine.cpp`:** Chứng minh `dilate_8` bit-exact, `Exact Lazy SMP` đạt **`0` sai lệch** trước bộ giải đơn luồng vét cạn, và lọc gốc không làm hỏng bảng mẫu.
- **`07_proof_1k_v300.cpp`:** Chứng minh mù `1.140` ván qua 4 tầng (`Tier 1: 98.3%`, `Tier 2: 96.1%`, `Tier 3B Live H2H: +70.4 Elo`, `Tier 4 Live vs D6-Neural: 95.0%`, `ex_flip = 0`).
- **`07_ladder_v300.cpp`:** Thang đo `1.050` ván từ người mới (`L1`) tới boss ngang cơ (`L6`).
