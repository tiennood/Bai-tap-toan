# Bài tập toán — Thuật toán & Quy trình Kiến tạo Bộ giải Cờ Lật Tổng quát

Kho lưu trữ thuần thuật toán (không chứa UI/Android/tự động hóa) tổng hợp đầy đủ **lõi tính toán C++17 Bitboard** cùng **toàn bộ quy trình 7 giai đoạn** để tạo, huấn luyện, hiệu chỉnh, săn lỗi và chứng minh toán học một thuật toán tìm kiếm trò chơi hai người có thông tin hoàn hảo (Generalized Othello/Reversi trên 4 cấu trúc tô-pô bàn cờ).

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

## 2. Sơ đồ Quy trình 7 Giai đoạn tạo ra thuật toán

```mermaid
flowchart LR
    S1["1. Nền tảng Bitboard SIMD & Bất biến"] --> S2["2. Tự đấu 24k ván & Huấn luyện N-Tuple OTHE v4"]
    S2 --> S3["3. Vòng lặp Loss-Killer 16 luồng"]
    S3 --> S4["4. Đóng gói lai tối ưu theo từng bàn"]
    S4 --> S5["5. Hồi quy MPC & Kiểm định A/B Elo"]
    S5 --> S6["6. Đào sách DOE & Săn lỗ hổng đối xứng D4"]
    S6 --> S7["7. Lazy SMP, 2-Way TT & Chứng minh mù 1.140 ván"]
```

Chi tiết toán học, công thức hồi quy, chứng minh phản đối xứng màu và thiết kế song song xem tại [docs/QUY_TRINH_TAO_THUAT_TOAN.md](docs/QUY_TRINH_TAO_THUAT_TOAN.md).

---

## 3. Cấu trúc kho mã nguồn

```text
Bài tập toán/
├── README.md                          # Tổng quan & hướng dẫn chạy nhanh
├── Makefile                           # Biên dịch & kiểm chứng toàn bộ bằng 1 lệnh
├── docs/
│   └── QUY_TRINH_TAO_THUAT_TOAN.md    # Tài liệu quy trình 7 bước từ 0 → giới hạn vật lý
├── engine/
│   ├── othello_engine.hpp             # Lõi thuật toán C++17 độc lập (header-only, 0 phụ thuộc ngoài)
│   └── othello_cli.cpp                # CLI chạy solve / bench / perft / selfplay
├── models/
│   ├── eval_20xu_v4_hybrid.bin        # Trọng số N-Tuple lai tối ưu (11.34 MB, sha256=653b9688fee561ff)
│   └── cross.bin                      # Sách khai cuộc Cross-16 (41.634 thế, sha256=11d80927a74265ab)
└── pipeline/
    ├── 01_test_simd_exact.cpp         # Kiểm chứng bit-exact AVX2/NEON vs scalar
    ├── 01_dfpn_solver.cpp             # Bộ giải df-pn (Proof-Number Search) song song
    ├── 02_train_v4.cpp                # Tự đấu & huấn luyện N-Tuple OTHE v4 (10-sq/8-sq × 12 pha)
    ├── 03_batch_loss_killer_v4.cpp    # Săn trận thua song song 16 luồng & tái huấn luyện có cổng chặn
    ├── 04_pack_hybrid_v4.py           # Ghép mô hình lai tối ưu theo từng cấu trúc bàn
    ├── 05_calibrate_mpc_v4.cpp        # Hồi quy tuyến tính (a, sigma) cho Multi-ProbCut
    ├── 05_ab_mpc_v4.cpp               # Kiểm định A/B ngang giờ chọn ngưỡng tin cậy z*
    ├── 05_ab_stab_game.cpp            # Kiểm định A/B trọng số ổn định biên (stab_w)
    ├── 06_fast_batch_doe.cpp          # Đào sách khai cuộc Batch Minimax DOE
    ├── 06_book_blunder_hunter.cpp     # Săn lỗ hổng sách & vá phẫu thuật đối xứng D4
    ├── 07_verify_engine.cpp           # Kiểm chứng toàn vẹn: dilate_8, Exact Lazy SMP (0 exact flips)
    ├── 07_proof_1k_v300.cpp           # Chứng minh mù Zero-Overfit 1.140 ván đa tầng
    └── 07_ladder_v300.cpp             # Thang đo thực chiến 6 cấp độ đối thủ (L1 → L6)
```

---

## 4. Kết quả kiểm chứng thực nghiệm

| Hạng mục kiểm chứng | Kết quả đo được | Ghi chú |
|---|---|---|
| **Exactness (`ex_flip`)** | **`0 / 866` (`0.00%`)** + **`0 / 90`** Lazy SMP | Tuyệt đối không sai kết quả tàn cuộc |
| **Chứng minh mù Tier 1 (330 ván vs D4-Heur)** | **`323W-3D-4L` (`98.3%`)** | `4-Hole 110/110`, `Oct12 110/110` |
| **Chứng minh mù Tier 2 (330 ván vs D6-Heur)** | **`315W-4D-11L` (`96.1%`, `+24.13` quân)** | Giảm gần một nửa số ván thua so với đời cũ |
| **Thang 6 cấp độ (1.050 ván, L1–L3)** | **`569W-0D-1L` (`99.8%`)** | `L4: 96.8%`, `L5 (live): 95.0%`, `L6 (ngang cơ): 50.0%` |
| **Hiệu chỉnh MPC ngang giờ (`80ms`, 360 ván)** | `4H +34.9 Elo`, `Oct12 +161.2 Elo`, `Cross16 +64.4 Elo` | Chọn $z^* = \{2.40, 2.10, 2.40\}$ |
| **Lazy SMP + 2-Way 128MB TT (`v3.2` vs `v3.1`)** | **`48W-2D-40L` (`+31.0 Elo`, `+1.08 ply` @ `60ms`)** | Trên ARM64 SM8650: `+1..+3 ply`, `3.95×` tốc độ EX21, `54.2M NPS` |

---

## 5. Biên dịch & Chạy nhanh (Linux / WSL / macOS / ARM64)

```bash
# 1. Biên dịch CLI và chạy kiểm chứng toàn vẹn + benchmark
make all
make bench

# 2. Chạy giải một thế cờ hoặc tự đấu hoàn chỉnh trên từng bàn
./bin/othello_cli perft cross16 6
./bin/othello_cli solve cross16 1000 models/eval_20xu_v4_hybrid.bin models/cross.bin
./bin/othello_cli selfplay 4hole 150 models/eval_20xu_v4_hybrid.bin models/cross.bin
```
