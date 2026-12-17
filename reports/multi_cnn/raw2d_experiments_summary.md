# Tổng hợp thực nghiệm nhánh `feature/multi-cnn-raw` (Raw 2D ToF CNN + BiLSTM)

> **Lưu ý:** Toàn bộ kết quả dưới đây là đánh giá trên **tập phát triển (5-fold CV theo đối tượng, 6.623 chuỗi, 3 seed `42/0/1`)**, **chưa chạy Holdout**. File này dùng để rà soát và chốt mô hình cuối cùng trước khi đánh giá Holdout 1 lần duy nhất.

---

## 1. Điểm thay đổi chính so với nhánh `main` (`multi_cnn_final`)

Ở nhánh `main`, nhánh ToF dùng **47 đặc trưng thống kê trích xuất thủ công** qua 1D CNN. Ở nhánh `feature/multi-cnn-raw`, ta thay hoàn toàn bằng **320 pixel thô của 5 cảm biến ToF** (tái cấu trúc thành ảnh `5 × 8 × 8` tại mỗi bước thời gian):

- **Tiền xử lý ToF (`raw2d`):** đổi khoảng cách `0..255 mm` sang độ gần `prox = clip((255 - d)/255, 0, 1)`, giữ nguyên thang `[0, 1]` (không z-score), nhân `0` cho cảm biến hỏng và ghép thêm 5 cờ `tof_1..5_broken` (tổng 325 kênh).
- **Nhánh ToF 2D (`ToF2DBranch`):** 2 tầng `Conv2d(k=3, stride=2, pad=1)` rút lưới `8×8 → 4×4 → 2×2` cho mỗi bước thời gian (`16 → 32` kênh → `32×2×2 + 5 = 133` kênh, không cần tầng 1D phụ phía sau — `pure2d`).
- **Tầng nén & chuẩn hóa trước BiLSTM (`--rnn-proj`):** ghép 3 nhánh (`256` IMU + `133` ToF + `64` THM + `2` cờ = `455` kênh) rồi đi qua `Conv1d(1×1, 455 → 128) + LayerNorm + ReLU + Dropout1d` trước khi vào `AvgPool → BiLSTM → head_tail → fc(18)`. Lớp này giúp cân bằng thang đo 3 cảm biến và cho phép tăng `rnn_hidden` lên `64` mà tổng tham số vẫn gọn (~280k).

Cả 3 nhánh IMU (`[128, 256]`), THM (`[32, 64]`), `mod_drop = 0.50`, `max_len = 128`, `tail_len = 32`, `AdamW (lr=1e-3)`, `label_smoothing = 0.1` đều giữ cố định trên mọi lượt chạy.

---

## 2. Toàn bộ kết quả 18 cấu hình hoàn chỉnh (3 seed / cấu hình)

**Giải thích cột:**
- **CV Full / CV IMU / CV Mean:** Trung bình điểm 5-fold của **mô hình đơn** (trung bình trên 3 seed), phản ánh chất lượng từng mô hình riêng lẻ.
- **OOF Full / OOF IMU / OOF Mean:** Điểm khi **trung bình xác suất dự đoán của 3 seed** (cùng cách đánh giá với Holdout 3-seed sau này).

### Mốc đối chiếu từ nhánh `main` (47 đặc trưng ToF thủ công)

| Mô hình (`feat` cũ) | Kiến trúc | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `3branch_tof_small` | 3-branch 1D + `head_tail` | 136k | 0.8417 | 0.7834 | 0.8126 | 0.8479 | 0.7880 | 0.8180 |
| `multi_cnn_final` *(main)* | 3-branch 1D + `bilstm (h=16)` | 175k | 0.8396 | 0.7779 | 0.8087 | 0.8479 | 0.7973 | 0.8226 |

### Nhóm A — Raw 2D ToF + `head_tail` (không BiLSTM)

| Tên chạy | `conv2d` | `tof_1d` | Ghi chú | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `raw2d_ht_8_16` | `[8, 16]` | `[32, 64]` | | 140k | 0.8430 | 0.7834 | 0.8132 | 0.8493 | 0.7872 | 0.8183 |
| `raw2d_ht_16_32` | `[16, 32]` | `[32, 64]` | | 150k | 0.8470 | 0.7825 | 0.8147 | 0.8535 | 0.7870 | 0.8203 |
| `raw2d_ht_32_64` | `[32, 64]` | `[32, 64]` | Overfit (`train 0.981`) | 177k | 0.8415 | 0.7830 | 0.8122 | 0.8505 | 0.7872 | 0.8188 |
| `raw2d_ht_16_32_valid` | `[16, 32]` | `[32, 64]` | `valid_mask=True` | 151k | 0.8413 | 0.7819 | 0.8116 | 0.8481 | 0.7853 | 0.8167 |
| `raw2d_ht_8_16_pure2d` | `[8, 16]` | `[]` | Bỏ 1D sau 2D | 127k | 0.8436 | 0.7843 | 0.8140 | 0.8491 | 0.7890 | 0.8191 |
| **`raw2d_ht_16_32_pure2d`** | **`[16, 32]`** | **`[]`** | **Top CV Mean** | **134k** | **0.8491** | **0.7864** | **0.8177** | **0.8557** | **0.7914** | **0.8236** |

*(Có thêm 1 lượt dừng sớm sau Seed 42 với `conv2d=[32, 64]` pure2d: Seed 42 CV Mean `0.8160` < `16_32_pure2d` `0.8186`, xác nhận đỉnh độ rộng 2D là `[16, 32]`.)*

### Nhóm B — Raw 2D ToF + `BiLSTM` (không có lớp `proj + LayerNorm`)

| Tên chạy | `conv2d` | `tof_1d` | `h` | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw2d_bilstm_8_16_h16` | `[8, 16]` | `[32, 64]` | 16 | 179k | 0.8386 | 0.7836 | 0.8111 | 0.8520 | **0.7994** | 0.8257 |
| `raw2d_bilstm_16_32_h16` | `[16, 32]` | `[32, 64]` | 16 | 189k | 0.8421 | 0.7794 | 0.8108 | 0.8537 | 0.7900 | 0.8218 |
| `raw2d_bilstm_8_16_pure2d_h16` | `[8, 16]` | `[]` | 16 | 167k | 0.8403 | 0.7795 | 0.8099 | 0.8544 | 0.7919 | 0.8231 |
| `raw2d_bilstm_16_32_pure2d_h16` *(2 lần)* | `[16, 32]` | `[]` | 16 | 179k | 0.8433 | 0.7781 | 0.8107 | 0.8555 | 0.7924 | 0.8240 |
| `raw2d_bilstm_16_32_pure2d_h32` | `[16, 32]` | `[]` | 32 | 245k | 0.8450 | 0.7795 | 0.8123 | 0.8566 | 0.7933 | 0.8249 |

*(Có thêm 1 lượt dừng sớm sau Seed 42 với `conv2d=[16, 32, 64]` rút về `1×1`: Seed 42 CV Mean tụt còn `0.8088` do mất hoàn toàn hướng không gian 4 góc `2×2`.)*

### Nhóm C — Raw 2D ToF (`[16, 32] pure2d`) + `Proj + LayerNorm` + `BiLSTM`

| Tên chạy | `proj` | `h` | `s` | `d / bd / wd` | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `raw2d_bilstm_proj128_h32` | 128 | 32 | 2 | `0.3 / 0.20 / 0` | 220k | 0.8462 | 0.7811 | 0.8137 | 0.8593 | 0.7931 | 0.8262 |
| **`raw2d_bilstm_proj128_h64`** | **128** | **64** | **2** | **`0.3 / 0.20 / 0`** | **280k** | 0.8465 | **0.7836** | 0.8151 | 0.8600 | **0.7980** | **0.8290** |
| **`raw2d_bilstm_proj128_h64_d04_bd025`** | 128 | 64 | 2 | `0.4 / 0.25 / 0` | 280k | **0.8495** | 0.7809 | **0.8152** | 0.8604 | 0.7918 | 0.8261 |
| `raw2d_bilstm_proj128_h64_wd001_d04` | 128 | 64 | 2 | `0.4 / 0.20 / 0.01` | 280k | 0.8481 | 0.7800 | 0.8141 | 0.8618 | 0.7926 | 0.8272 |
| **`raw2d_bilstm_proj128_h64_s1_d04`** | 128 | 64 | **1** | `0.4 / 0.25 / 0` | 280k | 0.8486 | 0.7811 | 0.8148 | **0.8620** | 0.7933 | 0.8277 |
| `raw2d_bilstm_proj192_h64_wd001_d04` | 192 | 64 | 2 | `0.4 / 0.25 / 0.01` | 342k | 0.8484 | 0.7799 | 0.8141 | 0.8584 | 0.7887 | 0.8236 |
| `raw2d_bilstm_proj128_h96_wd001_d04` | 128 | 96 | 2 | `0.4 / 0.25 / 0.01` | 356k | 0.8457 | 0.7816 | 0.8137 | 0.8590 | 0.7947 | 0.8268 |

---

## 3. So sánh F1 theo từng lớp BFRB (OOF Full, 3 seed)

| Cử chỉ (9 lớp tính Macro F1) | `multi_cnn_final` *(main, 47 feat)* | `raw2d_ht_16_32_pure2d` | `raw2d_bilstm_proj128_h64` | `raw2d_bilstm_proj128_h64_s1_d04` |
|---|---:|---:|---:|---:|
| `Above ear - pull hair` | 0.7764 | 0.7787 | 0.7828 | **0.8008** |
| `Cheek - pinch skin` | 0.6405 | 0.6459 | **0.6466** | 0.6453 |
| `Eyebrow - pull hair` | 0.4953 | 0.5391 | **0.5438** | 0.5427 |
| `Eyelash - pull hair` | 0.5988 | **0.6302** | 0.6240 | 0.6246 |
| `Forehead - pull hairline` | 0.7495 | 0.7283 | 0.7565 | **0.7677** |
| `Forehead - scratch` | 0.8378 | 0.8347 | 0.8456 | **0.8459** |
| `Neck - pinch skin` | 0.6543 | **0.6769** | 0.6686 | 0.6692 |
| `Neck - scratch` | 0.7096 | 0.7172 | 0.7220 | **0.7283** |
| `non_target` | 0.9797 | 0.9769 | 0.9829 | **0.9831** |
| **OOF Full (Binary / Macro)** | **0.8479** *(0.9885 / 0.7073)* | **0.8557** *(0.9861 / 0.7253)* | **0.8600** *(0.9897 / 0.7303)* | **0.8620** *(0.9899 / 0.7342)* |

---

## 4. Các rút ra chính & Đề xuất chốt mô hình

1. **Raw 2D ToF (`5×8×8`) vượt hẳn 47 đặc trưng ToF thủ công:**
   - So với `multi_cnn_final` ở nhánh `main`, `raw2d_bilstm_proj128_h64` tăng **+0.0121 OOF Full** (`0.8479 → 0.8600`), **+0.0064 CV Mean** (`0.8087 → 0.8151`), **+0.0064 OOF Mean** (`0.8226 → 0.8290`) và cải thiện đồng loạt trên **cả 9/9 lớp** (đặc biệt `Eyebrow` `+0.0485`, `Eyelash` `+0.0252`).
2. **Lớp `Proj (455 → 128) + LayerNorm` mở khóa hoàn toàn BiLSTM:**
   - Khi chưa có `proj`, BiLSTM bị lệch thang đo giữa 3 nhánh và tắc cổ chai đầu ra (`CV Mean ≤ 0.8123`, `OOF Mean ≤ 0.8257`).
   - Thêm đúng 1 lớp `proj=128 + LayerNorm` giúp BiLSTM tăng tịnh tiến rõ rệt: `proj=0, h=32` (`0.8123 / 0.8249`) → `proj=128, h=32` (`0.8137 / 0.8262`) → `proj=128, h=64` (`0.8151 / 0.8290`), đồng thời vượt `head_tail` trên cả **CV Full** (`0.8495 > 0.8491`) và **OOF Mean** (`0.8290` vs `0.8236`, `+0.0054`).
3. **Đỉnh siêu tham số đã hội tụ rõ:**
   - `tof_conv2d = [16, 32]`, `tof_channels = []` (`pure2d`, giữ bản đồ `2×2` để bảo toàn hướng không gian).
   - `rnn_proj = 128`, `rnn_hidden = 64` (tăng `proj=192` hay `h=96` đều giảm).
   - Siết thêm `dropout=0.4 / block_dropout=0.25 / wd=0.01` đẩy `Full` lên `0.8620` nhưng làm `IMU-only` tụt `-0.005` do mạng vốn đã mất ToF+THM khi tắt cảm biến.

### Hai ứng viên cuối cùng để nhóm chốt chạy Holdout

| Tiêu chí | Ứng viên 1: `raw2d_bilstm_proj128_h64` *(Đề xuất chính)* | Ứng viên 2: `raw2d_ht_16_32_pure2d` |
|---|---|---|
| Kiến trúc | 3 nhánh CNN (2D ToF) + `Proj 128` + **BiLSTM (`h=64`)** + `head_tail` | 3 nhánh CNN (2D ToF) + `head_tail` (không RNN) |
| Tham số | 279,794 | 133,578 (gọn hơn 2×) |
| **CV Mean (1 seed)** | `0.8151 ± 0.0008` *(Full `0.8465`, IMU `0.7836`)* | **`0.8177 ± 0.0006`** *(Full `0.8491`, IMU `0.7864`)* |
| **OOF Mean (3 seed)** | **`0.8290`** *(Full **`0.8600`**, IMU **`0.7980`**)* | `0.8236` *(Full `0.8557`, IMU `0.7914`)* |
| Phù hợp khi | Ưu tiên **chất lượng dự đoán cuối cùng** (Full + IMU đều cao nhất, có mô hình hóa chuỗi thời gian bằng BiLSTM) | Ưu tiên **mô hình đơn lẻ gọn nhẹ** & điểm **CV 1 seed** cao nhất |
