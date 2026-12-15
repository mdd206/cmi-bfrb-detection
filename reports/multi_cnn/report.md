# Báo cáo: Mô hình Đa cảm biến 1D/2D CNN (IMU + 320 pixel ToF + THM) và Modality Dropout

## 1. Mục tiêu và thiết lập

- **Mục tiêu:**
  1. Kết hợp đồng thời 3 nhóm cảm biến trên thiết bị đeo cổ tay (**IMU**, **ToF**, **THM**) để cải thiện khả năng phân biệt 8 hành vi BFRB (vốn là điểm yếu của các mô hình chỉ dùng IMU).
  2. Thay vì nén lưới ToF thành các đặc trưng thống kê thủ công, đưa thẳng **320 pixel gốc (`5 × 8 × 8`) của 5 cảm biến ToF** qua một nhánh **2D CNN** để mô hình tự học cấu trúc không gian bàn tay – khuôn mặt.
  3. Dùng **Modality Dropout** để một mô hình duy nhất vẫn dự đoán tốt khi thiếu hoàn toàn ToF và THM (`IMU-only`).
- **Dữ liệu và tiền xử lý (`src/multi_cnn/prepare.py`):**
  - Đọc từ `data/processed/train.parquet` (sau `python src/preprocess.py`), ghép với `folds/folds.csv` theo `sequence_id` và sắp xếp theo `(sequence_id, sequence_counter)`.
  - Tập phát triển (`split == "train"`): **6.623 chuỗi của 65 người**, chia 5 fold theo `subject`.
  - Tập holdout (`split == "test"`): **1.528 chuỗi của 16 người**, khóa hoàn toàn trong lúc tinh chỉnh và chỉ chấm **1 lần duy nhất** sau khi chốt mô hình.
  - Mỗi chuỗi giữ `max_len = 128` bước cuối (95.1% chuỗi có độ dài `≤ 128` và pha `Gesture` luôn nằm ở cuối), đệm `0` bên trái kèm mặt nạ bước thực `mask` kích thước `(N, 1, 128)` và 2 cờ hiện diện `[has_tof, has_thm]` (bằng `0` nếu cả 5 cảm biến của nhóm đó hỏng suốt cửa sổ).
  - Ba nhóm đầu vào tách riêng:
    - **IMU (14 kênh, kế thừa `cnn1d_v2`):** `lin_acc_x/y/z`, `grav_x/y/z`, `angvel_x/y/z`, `angvel_mag`, `jerk_x/y/z`, `rot_missing` (đã lật trục cho người thuận tay trái). Chuẩn hóa z-score theo từng fold train.
    - **ToF gốc (320 pixel + 5 cờ `tof_1..5_broken`):** trong `train.parquet`, khoảng cách nằm trong `[0, 255] mm` (`255` là không thấy vật cản). Đổi trực tiếp sang độ gần `prox = clip((255 - d) / 255, 0, 1)` (`0` = trống/xa, `1` = sát bề mặt) và nhân `(1 - broken)` để cảm biến hỏng về đúng `0`. Giữ nguyên thang `[0, 1]`, không z-score để bảo toàn nghĩa vật lý của giá trị `0`.
    - **THM (16 kênh):** `5` độ lệch nhiệt so với đầu chuỗi `thm_1..5_delta`, `6` chênh lệch liên cảm biến (`mean/std/max/min`, `123_vs_45`, `diff`) và `5` cờ `thm_1..5_broken` (bỏ nhiệt độ tuyệt đối vì phụ thuộc phòng và cơ địa). Chuẩn hóa z-score theo từng fold train.
- **Quy ước huấn luyện và đánh giá (`src/multi_cnn/train.py`):**
  - `AdamW (lr = 1e-3, weight_decay = 0.0)`, `CrossEntropyLoss(label_smoothing = 0.1)`, `batch_size = 64`, tối đa `200` epoch, `early stopping` với `patience = 20`.
  - Chạy **3 seed (`42, 0, 1`)** cho mọi cấu hình (đồng bộ với `cnn1d_v2`).
  - Độ đo `competition_score = (Binary F1 + Macro F1_9classes) / 2` (`src/metric.py`). Mỗi lần chạy đánh giá trên 2 chế độ:
    - **`Full`:** đủ IMU + ToF + THM theo dữ liệu thực.
    - **`IMU-only`:** ép `has_tof = has_thm = 0` (tắt sạch nhánh ToF và THM) để kiểm tra khi mất cảm biến phụ.
    - **`Mean = (Full + IMU-only) / 2`:** tiêu chí chọn checkpoint tốt nhất và so sánh cấu hình.
  - Báo cáo song song **CV 1 seed** (`mean ± std` của 3 seed) và **OOF Ensemble 3 seed** (trung bình xác suất 3 seed trên `6.623` chuỗi dev).

---

## 2. Thiết kế kiến trúc 3 nhánh (`1D CNN + 2D CNN`)

Kiến trúc `ThreeBranchCNN` (`src/multi_cnn/models.py`) xử lý độc lập từng nhóm cảm biến trước khi gộp:

- **Nhánh IMU & nhánh THM (`ConvBranch`):** 2 lớp `Conv1d (kernel = 3)` kèm `ReLU * mask` và `Dropout1d(0.2)` (không dùng BatchNorm hay MaxPool, giống `cnn1d_v2`), kích thước kênh cố định `IMU [128, 256]` và `THM [32, 64]`.
- **Nhánh ToF 2D (`ToF2DBranch`):**
  - Tại mỗi bước thời gian `t`, xếp 320 pixel thành khung ảnh `(5, 8, 8)` (5 cảm biến × lưới 8×8) rồi đưa qua chuỗi lớp `Conv2d (kernel = 3×3, stride = 2, padding = 1)` để thu nhỏ không gian (`8×8 → 4×4 → 2×2`, hoặc `→ 1×1` với 3 lớp).
  - Trải phẳng đặc trưng không gian theo từng bước thời gian, nhân `mask` (ép vùng đệm trái về `0`), qua `Dropout1d(0.2)` và ghép thêm 5 cờ `tof_1..5_broken`.
  - Có thể đưa tiếp qua một tầng `Conv1d` thời gian (`tof_channels`) hoặc giữ thẳng đặc trưng 2D theo từng bước (`pure2d`, bỏ tầng `Conv1d`).
- **Modality Dropout:** trong dữ liệu gốc có `96 / 8.151` chuỗi (`1.18%`) mất đồng thời cả 5 cảm biến ToF và 5 cảm biến THM (`96/96` trùng nhau). Do đó khi train, với xác suất `mod_drop = 0.5` trên từng mẫu, ta tắt đồng thời cặp `(has_tof, has_thm)` về `0` (nhân thẳng đầu ra nhánh ToF và THM với `0`, không nhân bù `1 / (1 - p)` để giữ đúng thang giá trị lúc suy luận thật).
- **Hai kiểu gộp đầu ra:**
  - **`head_tail`:** tách riêng trung bình có mặt nạ trên phần đầu chuỗi (`Head`: đưa tay lên) và `32` bước cuối (`Tail`: thực hiện cử chỉ) của từng nhánh, ghép với 2 cờ `[has_tof, has_thm]` rồi đưa qua `Dropout(0.3)` → `Linear(→ 18)`.
  - **`bilstm`:** ghép đặc trưng 3 nhánh và 2 cờ theo từng bước thời gian → nén thời gian bằng Masked `AvgPool1d(pool_stride = 2)` → chạy `BiLSTM` 1 lớp (có `pack_padded_sequence` để không tính trên bước đệm) → `head_tail` → `Linear(→ 18)`.

---

## 3. Khung tham khảo nhanh (trên 47 đặc trưng ToF rút gọn)

Trước khi chuyển sang 2D CNN trên 320 pixel thô, một số mốc cơ bản đã được chạy thăm dò trên bộ 47 đặc trưng ToF thống kê rút gọn (`--tof-mode feat`) nhằm chốt các nguyên tắc khung chung và làm **mốc tham khảo** để đối chiếu:

| Mốc tham khảo (`--tof-mode feat`) | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean | Rút ra |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `early_fusion` (gộp chung 1 nhánh, `md=0`) | 137k | 0.8029 ± 0.0013 | 0.5972 ± 0.0046 | 0.7001 ± 0.0029 | 0.8091 | 0.6077 | 0.7084 | Gộp sớm làm hỏng IMU khi mất ToF/THM |
| `3branch_base` (tách 3 nhánh, `md=0`) | 162k | 0.8372 ± 0.0020 | 0.7061 ± 0.0050 | 0.7717 ± 0.0029 | 0.8411 | 0.7151 | 0.7781 | Tách 3 nhánh tăng mạnh cả Full lẫn IMU |
| `3branch_md0.25` (`md=0.25`) | 162k | 0.8400 ± 0.0010 | 0.7749 ± 0.0010 | 0.8075 ± 0.0008 | 0.8472 | 0.7780 | 0.8126 | IMU nhảy vọt khi bật Modality Dropout |
| `3branch_md0.50` (`md=0.50`) | 162k | 0.8398 ± 0.0018 | 0.7807 ± 0.0003 | 0.8103 ± 0.0008 | 0.8466 | 0.7860 | 0.8163 | Đỉnh `mod_drop = 0.50` (`0.60` tụt về `0.8150`) |
| `tof_small` (`ToF [32,64], head_tail`) | 136k | 0.8417 ± 0.0017 | 0.7835 ± 0.0019 | 0.8126 ± 0.0015 | 0.8479 | 0.7888 | 0.8184 | Mốc tham khảo CNN1D (`head_tail`) |
| `bilstm_s2_h16` (`ToF [32,64], BiLSTM h=16`) | 175k | 0.8396 ± 0.0024 | 0.7794 ± 0.0020 | 0.8095 ± 0.0021 | 0.8521 | 0.7955 | 0.8238 | Mốc tham khảo CNN1D + BiLSTM (`h=16` tối ưu) |

- **Các tham số khung cố định giữ sang phần `raw2d`:** kiến trúc `three_branch`, `mod_drop = 0.50`, `IMU [128, 256]`, `THM [32, 64]`, `kernel = 3`, `tail_len = 32` (`24` và `48` đều giảm rõ, `48` tụt tới `-0.0224`), `dropout = 0.3 / block_dropout = 0.2`, `weight_decay = 0.0` (`wd = 0.01` làm giảm `OOF Full`), và với BiLSTM dùng `pool_stride = 2, rnn_hidden = 16` (các mức `h = 64, 128` bị overfit sớm, còn `h = 12` bị quá hẹp).

---

## 4. Thực nghiệm 2D CNN trên ảnh ToF gốc 320 pixel (`--tof-mode raw2d`)

Toàn bộ các thử nghiệm dưới đây giữ cố định khung trên (`mod_drop = 0.50`, `IMU [128, 256]`, `THM [32, 64]`, `tail_len = 32`, 3 seed `42, 0, 1`) và chỉ thay đổi thiết kế nhánh `ToF2DBranch` cùng tầng gộp.

### 4.1. Nhánh ToF 2D với tầng gộp `head_tail`

Kiểm tra lần lượt 3 yếu tố trên `ToF2DBranch`: độ rộng `tof_conv2d`, có/không thêm kênh nhị phân `tof_valid_mask` (`prox > 0`), và có/không giữ tầng `Conv1d [32, 64]` phía sau (`pure2d`):

| Cấu hình (`head_tail`) | `tof_conv2d` | `tof_channels` | `valid_mask` | Params | CV Full | CV IMU | CV Mean | OOF Full (`bin / mac`) | OOF IMU (`bin / mac`) | OOF Mean | Nhận xét |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| *Tham khảo `feat` (`tof_small`)* | *—* | *[32, 64]* | *—* | *136k* | *0.8417 ± 0.0017* | *0.7835 ± 0.0019* | *0.8126 ± 0.0015* | *0.8479 (`0.9860 / 0.7099`)* | *0.7888 (`0.9755 / 0.6021`)* | *0.8184* | *Mốc 47 đặc trưng ToF* |
| `raw2d_ht_8_16` | `[8, 16]` | `[32, 64]` | False | 140k | 0.8430 ± 0.0015 | 0.7834 ± 0.0006 | 0.8132 ± 0.0010 | 0.8493 (`0.9847 / 0.7140`) | 0.7872 (`0.9749 / 0.5995`) | 0.8183 | Nhỉnh hơn mốc `feat` ở Full |
| `raw2d_ht_16_32` | `[16, 32]` | `[32, 64]` | False | 150k | 0.8470 ± 0.0029 | 0.7825 ± 0.0022 | 0.8147 ± 0.0024 | 0.8535 (`0.9839 / 0.7231`) | 0.7870 (`0.9761 / 0.5980`) | 0.8203 | `Full Macro` tăng mạnh `+0.013` |
| `raw2d_ht_32_64` | `[32, 64]` | `[32, 64]` | False | 177k | 0.8415 ± 0.0017 | 0.7830 ± 0.0022 | 0.8122 ± 0.0008 | 0.8505 (`0.9850 / 0.7160`) | 0.7872 (`0.9755 / 0.5989`) | 0.8188 | Quá rộng → overfit (`train 0.981`) |
| `raw2d_ht_16_32_valid` | `[16, 32]` | `[32, 64]` | True | 151k | 0.8413 ± 0.0030 | 0.7819 ± 0.0018 | 0.8116 ± 0.0021 | 0.8481 (`0.9854 / 0.7109`) | 0.7853 (`0.9766 / 0.5939`) | 0.8167 | Bỏ (kênh mask dư thừa, tụt CV) |
| `raw2d_ht_8_16_pure2d` | `[8, 16]` | `[]` | False | 127k | 0.8436 ± 0.0029 | 0.7843 ± 0.0004 | 0.8140 ± 0.0015 | 0.8491 (`0.9858 / 0.7125`) | 0.7890 (`0.9771 / 0.6009`) | 0.8191 | Bỏ Conv1d nhẹ & tốt hơn `8_16` |
| **`raw2d_ht_16_32_pure2d`** | **`[16, 32]`** | **`[]`** | **False** | **134k** | **0.8491 ± 0.0012** | **0.7864 ± 0.0023** | **0.8177 ± 0.0006** | **0.8557** (`0.9861 /` **0.7253**) | **0.7914** (`0.9761 / 0.6066`) | **0.8236** | **Tốt nhất về CV (chọn làm mốc chính)** |

- **Rút ra:**
  1. **Ảnh thô 8×8 vượt rõ 47 đặc trưng thủ công:** `raw2d_ht_16_32_pure2d` chỉ có **`133.578` tham số** (nhẹ hơn cả mốc `feat` `136.470`), nhưng tăng **`+0.0051` CV Mean** (`0.8126 → 0.8177`, độ lệch chuẩn 3 seed chỉ `±0.0006`) và tăng **`+0.0078` OOF Full** (`0.8479 → 0.8557`, riêng `Macro F1` tăng **`+0.0154`** lên `0.7253`).
  2. **Bỏ tầng `Conv1d` sau `Conv2d` (`pure2d`) tốt hơn giữ:** ở cả `8_16` và `16_32`, bỏ `Conv1d [32, 64]` đều tăng cả `CV Full`, `CV IMU` lẫn `OOF Mean` (với `16_32` tăng `+0.0030` CV Mean và giảm `val_loss` từ `1.2407` xuống `1.2251`). Do đặc trưng 2D của từng khung ảnh đã đủ sắc nét cho `head_tail_pool`, thêm 2 lớp Conv1d lại làm mờ bớt chi tiết không gian và dễ overfit hơn.
  3. **Đỉnh độ rộng 2D nằm ở `[16, 32]`:** mở rộng lên `[32, 64]` đều bị overfit — kể cả bản `raw2d_ht_32_64_pure2d` chạy thử trên Seed 42 cũng chỉ đạt `CV Mean 0.8160` (`train 0.9819`), thua Seed 42 của `16_32_pure2d` (`0.8186`) trong khi chạy chậm gấp 2.3× nên dừng sớm.
  4. **Không cần `tof_valid_mask`:** giá trị `0.0` trong `prox` đã phân biệt rõ pixel trống/hỏng với pixel có vật cản (`> 0`), thêm 5 kênh mask nhị phân chỉ làm tăng nhiễu (`CV Mean` giảm `-0.0031`).

### 4.2. Nhánh ToF 2D kết hợp tầng gộp `BiLSTM` (`pool_stride = 2`)

Thử ghép nhánh `ToF2DBranch` với `BiLSTM` 1 lớp để kiểm tra xem đọc trình tự hai chiều có vượt được `raw2d_ht_16_32_pure2d` không:

| Cấu hình (`bilstm, s = 2`) | `tof_conv2d` | `tof_channels` | `h` | Params | CV Full | CV IMU | CV Mean | OOF Full (`bin / mac`) | OOF IMU (`bin / mac`) | OOF Mean | Nhận xét |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| *Tham khảo `feat` (`bilstm_s2_h16`)* | *—* | *[32, 64]* | *16* | *175k* | *0.8396 ± 0.0024* | *0.7794 ± 0.0020* | *0.8095 ± 0.0021* | *0.8521 (`0.9896 / 0.7145`)* | *0.7955 (`0.9812 / 0.6098`)* | *0.8238* | *Mốc 47 đặc trưng ToF* |
| `raw2d_bilstm_8_16_h16` | `[8, 16]` | `[32, 64]` | 16 | 179k | 0.8386 ± 0.0015 | **0.7836 ± 0.0011** | 0.8111 ± 0.0013 | 0.8520 (`0.9875 / 0.7166`) | **0.7994** (`0.9802 /` **0.6187**) | **0.8257** | Cao nhất về `OOF IMU` và `OOF Mean` |
| `raw2d_bilstm_16_32_h16` | `[16, 32]` | `[32, 64]` | 16 | 189k | 0.8421 ± 0.0026 | 0.7794 ± 0.0016 | 0.8108 ± 0.0017 | 0.8537 (`0.9890 / 0.7183`) | 0.7900 (`0.9797 / 0.6003`) | 0.8218 | Kém cân bằng hơn `8_16` |
| `raw2d_bilstm_8_16_pure2d_h16` | `[8, 16]` | `[]` | 16 | 167k | 0.8403 ± 0.0027 | 0.7795 ± 0.0027 | 0.8099 ± 0.0005 | 0.8544 (**0.9898** `/ 0.7190`) | 0.7919 (`0.9808 / 0.6030`) | 0.8231 | `Full` tăng, `IMU` giảm so với có Conv1d |
| `raw2d_bilstm_16_32_pure2d_h16` | `[16, 32]` | `[]` | 16 | 179k | 0.8401 ± 0.0027 | 0.7794 ± 0.0015 | 0.8097 ± 0.0014 | 0.8535 (`0.9875 / 0.7195`) | 0.7925 (`0.9790 / 0.6059`) | 0.8230 | Cổ chai `h=16` hơi chật cho `455` kênh |
| **`raw2d_bilstm_16_32_pure2d_h32`** | **`[16, 32]`** | **`[]`** | **32** | **245k** | **0.8450 ± 0.0025** | 0.7795 ± 0.0017 | **0.8123 ± 0.0009** | **0.8566** (`0.9887 /` **0.7245**) | 0.7933 (**0.9811** `/ 0.6055`) | 0.8249 | **Cao nhất họ BiLSTM về CV & OOF Full** |

- **Rút ra:**
  - Tăng `rnn_hidden` từ `16` lên `32` trên `16_32_pure2d` (do đầu vào rộng `455` kênh) cải thiện rõ cả CV lẫn OOF, đạt `OOF Full = 0.8566` (cao nhất toàn bộ các lần chạy). Ngược lại, thử nén lưới `8×8 → 1×1` bằng 3 lớp `Conv2d [16, 32, 64]` trên Seed 42 chỉ đạt `CV Mean 0.8088` (thua `2×2` do mất hướng góc phần tư trên lưới không gian) nên dừng sớm.
  - Xét tổng thể giữa hai kiểu gộp: `BiLSTM` mạnh hơn về `Binary F1` (`~0.989–0.990`) và nhỉnh hơn khi ensemble 3 seed (`OOF Mean 0.8249–0.8257`), nhưng do ép toàn bộ đặc trưng 2D đi qua một cổ chai hồi quy nối tiếp nên dễ overfit trên tập 65 người (`train ~0.972`) và **kém rõ về `CV 1 seed`** (`0.8123` so với `0.8177` của `raw2d_ht_16_32_pure2d`).
  - Vì quy ước đánh giá của dự án lấy **CV 5 fold** làm tiêu chí chính, **`raw2d_ht_16_32_pure2d`** (`133.578` tham số, `CV Mean = 0.8177 ± 0.0006`, `CV Full = 0.8491`, `CV IMU = 0.7864`, `OOF Full = 0.8557`) hiện là ứng viên dẫn đầu, gọn nhẹ và ổn định nhất.

---

## 5. Phân tích quá trình học và phân tích lỗi trên OOF (`raw2d_ht_16_32_pure2d`)

### 5.1. Đường cong huấn luyện (Learning Curve)

![Đường cong huấn luyện 5 fold (Seed 42) — raw2d_ht_16_32_pure2d](./figures/raw2d_ht_16_32_pure2d_learning_curve_seed42.png)

- Ở cả 5 fold, `val_loss` giảm đều về quanh `1.19–1.25` rồi đi ngang phẳng, không bị bật tăng sau đáy nhờ kết hợp `label_smoothing = 0.1`, `mod_drop = 0.50` và nhánh ToF 2D gọn nhẹ (`5.376` tham số).
- Ba đường đánh giá `val Full` (`~0.85`), `val Mean` (`~0.82`) và `val IMU` (`~0.79`) tăng song song ổn định và hội tụ quanh epoch `75–130`.

### 5.2. So sánh ma trận nhầm lẫn và F1 từng lớp BFRB: `IMU-only` so với `Full`

![Confusion Matrix OOF (Full: IMU + 320 ToF + THM) — raw2d_ht_16_32_pure2d](./figures/raw2d_ht_16_32_pure2d_oof_vi.png)

![Confusion Matrix OOF (IMU-only: tắt ToF + THM) — raw2d_ht_16_32_pure2d](./figures/raw2d_ht_16_32_pure2d_imu_oof_vi.png)

#### Bảng Precision / Recall / F1 từng lớp trên OOF (`raw2d_ht_16_32_pure2d`, `6.623` chuỗi)

| Lớp hành vi | IMU-only P | IMU-only R | **IMU-only F1** | Full P | Full R | **Full F1** | **Tăng nhờ ToF+THM (`ΔF1`)** | Số mẫu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Forehead - scratch` (Trán - gãi) | 0.729 | 0.817 | 0.771 | 0.803 | 0.869 | **0.835** | `+0.064` | 520 |
| `Above ear - pull hair` (Trên tai - giật tóc) | 0.587 | 0.571 | 0.579 | 0.780 | 0.778 | **0.779** | **`+0.200`** | 518 |
| `Forehead - pull hairline` (Trán - giật chân tóc) | 0.562 | 0.627 | 0.593 | 0.708 | 0.750 | **0.728** | `+0.136` | 520 |
| `Neck - scratch` (Cổ - gãi) | 0.617 | 0.592 | 0.605 | 0.699 | 0.737 | **0.717** | `+0.113` | 520 |
| `Neck - pinch skin` (Cổ - véo da) | 0.515 | 0.483 | 0.499 | 0.677 | 0.677 | **0.677** | **`+0.178`** | 520 |
| `Cheek - pinch skin` (Má - véo da) | 0.489 | 0.480 | 0.484 | 0.650 | 0.642 | **0.646** | **`+0.162`** | 517 |
| `Eyelash - pull hair` (Lông mi - nhổ lông) | 0.574 | 0.562 | 0.568 | 0.652 | 0.610 | **0.630** | `+0.063` | 520 |
| `Eyebrow - pull hair` (Lông mày - nhổ lông) | 0.441 | 0.369 | 0.402 | 0.596 | 0.492 | **0.539** | `+0.137` | 518 |
| *Gộp 10 lớp `non_target` (Non-BFRB)* | *0.951* | *0.970* | *0.961* | *0.971* | *0.983* | ***0.977*** | *`+0.016`* | *2.470* |

#### Nhận xét lỗi và tác dụng của ảnh ToF 320 pixel
- **Phân tách mạnh các cặp lệch vùng cơ thể:**
  - `Above ear - pull hair` tăng mạnh nhất **`+0.200` F1** (`0.579 → 0.779`), kéo theo `Neck - pinch skin` (`+0.178`) và `Cheek - pinch skin` (`+0.162`).
  - Lỗi `Neck - pinch skin ↔ Above ear - pull hair` vốn có tới `76 + 72 = 148` lần ở chế độ `IMU-only` đã rơi hẳn khỏi nhóm 10 cặp nhầm lẫn lớn nhất khi có ToF 2D + THM.
- **Cải thiện rõ ở cụm khó nhất quanh vùng mắt:**
  - Hai lớp khó nhất (`Eyebrow - pull hair` đạt `0.539` và `Eyelash - pull hair` đạt `0.630`) cải thiện rõ nhờ lưới 8×8 giữ nguyên phân bố độ sâu không gian quanh vùng trán/mắt; cặp nhầm `Eyebrow ↔ Eyelash` giảm từ `101 + 90 = 191` lần (`IMU-only`) xuống `86 + 77 = 163` lần (`Full`).
- **Hai nhóm lỗi chính còn lại ở chế độ `Full`:**
  - `Eyebrow - pull hair` ↔ `Eyelash - pull hair` (`86` và `77` lần — cách nhau chỉ `1–2 cm`).
  - `Neck - scratch` ↔ `Neck - pinch skin` (`82` và `68` lần — cùng vị trí cổ, chỉ khác thao tác ngón tay gãi hay véo).

---

## 6. Tổng hợp mô hình dẫn đầu hiện tại và đối chiếu toàn dự án

### 6.1. Cấu hình dẫn đầu theo CV (`raw2d_ht_16_32_pure2d`)

- **Kiến trúc (`133.578` tham số):** `ThreeBranchCNN` với `IMU Conv1d [128, 256]` (`104.064` params), `ToF2DBranch Conv2d [16, 32]` trên ảnh `5×8×8` không qua Conv1d (`5.376` params, ra `133` kênh), `THM Conv1d [32, 64]` (`7.776` params), `mod_drop = 0.50`, gộp `head_tail` (`tail_len = 32`), `Dropout(0.3)` → `Linear(908 → 18)` (`16.362` params).

### 6.2. Đối chiếu trên CV / OOF với các mô hình chỉ dùng IMU của dự án

| Mô hình | Đầu vào | CV 1 seed (5 fold) | OOF Score (`bin / mac`) |
|---|---|---:|---|
| Logistic Regression (`logistic_imu_final`) | Bảng IMU (472 cột) | 0.7454 ± 0.0033 | 0.7452 (`0.9661 / 0.5243`) |
| Random Forest (`rf_imu_final`) | Bảng IMU (241 cột) | 0.7221 ± 0.0107 | 0.7223 (`0.9493 / 0.4952`) |
| HistGradientBoosting (`gb_imu_final`) | Bảng IMU (472 cột) | 0.7628 ± 0.0080 | 0.7632 (`0.9655 / 0.5610`) |
| CNN1D v1 (`report_imu.md`, 5 seed) | Chuỗi IMU (11 kênh) | 0.779 | 0.790 (`0.976 / 0.605`) |
| CNN1D v2 (`src/cnn1d_v2`, 3 seed) | Chuỗi IMU (14 kênh) | 0.7922 ± 0.0018 | 0.7957 (`0.9779 / 0.6135`) |
| **`raw2d_ht_16_32_pure2d` (`IMU-only`, 3 seed)** | **Tắt ToF + THM** | `0.7864 ± 0.0023` | `0.7914` (`0.9761 / 0.6066`) |
| **`raw2d_ht_16_32_pure2d` (`Full`, 3 seed)** | **IMU + 320 ToF + THM** | **`0.8491 ± 0.0012`** | **`0.8557`** (**`0.9861 / 0.7253`**) |

- Khi có đủ cảm biến, `raw2d_ht_16_32_pure2d` vượt mô hình tốt nhất chỉ dùng IMU (`CNN1D v2`) tới **`+0.0569` CV** (`0.7922 → 0.8491`), **`+0.0600` OOF Score** (`0.7957 → 0.8557`) và **`+0.1118` OOF Macro F1** (`0.6135 → 0.7253`).
- Khi tắt hoàn toàn ToF và THM, cùng một mô hình đó vẫn đạt `CV 0.7864` / `OOF 0.7914`, vượt xa các mô hình bảng (`Logistic`, `RF`, `HistGB`) và bám sát `CNN1D v2` chuyên biệt chỉ học IMU.

---

## 7. Lệnh chạy tái lập

```powershell
# 1. Tiền xử lý dữ liệu bước thời gian (IMU + 320 pixel ToF + THM)
python src/preprocess.py

# 2. Mô hình raw2d dẫn đầu theo CV (CV 5 fold, 3 seed)
python src/multi_cnn/train.py --tof-mode raw2d --tof-conv2d 16 32 --tof-channels --fusion head_tail --mod-drop 0.5 --name raw2d_ht_16_32_pure2d

# 3. Các bản raw2d + BiLSTM tốt nhất để đối chiếu (CV 5 fold, 3 seed)
python src/multi_cnn/train.py --tof-mode raw2d --tof-conv2d 16 32 --tof-channels --fusion bilstm --pool-stride 2 --rnn-hidden 32 --mod-drop 0.5 --name raw2d_bilstm_16_32_pure2d_h32
python src/multi_cnn/train.py --tof-mode raw2d --tof-conv2d 8 16 --tof-channels 32 64 --fusion bilstm --pool-stride 2 --rnn-hidden 16 --mod-drop 0.5 --name raw2d_bilstm_8_16_h16

# 4. Vẽ Confusion Matrix OOF (tiếng Việt) và Learning Curve
python src/cnn1d/plot_confusion.py outputs/multi_cnn/raw2d_ht_16_32_pure2d_20261214_215618_oof.csv --vi
python src/cnn1d/plot_confusion.py outputs/multi_cnn/raw2d_ht_16_32_pure2d_20261214_215618_imu_oof.csv --vi
python src/cnn1d/plot_learning_curve.py outputs/multi_cnn/raw2d_ht_16_32_pure2d_20261214_215618_history.csv --seed 42
```
