# Báo cáo: Mô hình Đa cảm biến 1D CNN – BiLSTM (IMU + ToF + THM) và Modality Dropout

## 1. Mục tiêu và thiết lập

- **Mục tiêu:**
  1. Kết hợp đồng thời cả 3 nhóm cảm biến trên thiết bị đeo cổ tay (**IMU**, **ToF**, **THM**) để giải quyết điểm nghẽn lớn nhất của các mô hình chỉ dùng IMU trước đó: phân biệt chi tiết 8 hành vi BFRB có tư thế và nhịp xoay cổ tay gần giống nhau (`Macro F1` quanh `0.52–0.61`).
  2. Huấn luyện **một mô hình đa cảm biến duy nhất** có khả năng duy trì độ chính xác cao ngay cả khi **mất hoàn toàn tín hiệu ToF và THM** lúc suy luận (`IMU-only`), thông qua cơ chế **Modality Dropout**.
- **Dữ liệu và đặc trưng theo bước thời gian (`src/multi_cnn/prepare.py`):**
  - Đọc từ `data/processed/train.parquet` (sau khi chạy `src/preprocess.py`), nối với `folds/folds.csv` theo `sequence_id` và sắp xếp theo `(sequence_id, sequence_counter)`.
  - Tập phát triển (`split == "train"`): **6.623 chuỗi của 65 người**, chia 5 fold theo `subject`.
  - Tập holdout (`split == "test"`): **1.528 chuỗi của 16 người**, khóa hoàn toàn trong suốt quá trình tinh chỉnh và chỉ chấm **1 lần duy nhất** ở bước cuối.
  - Khảo sát dữ liệu gốc cho thấy có `96 / 8.151` chuỗi (`1.18%`) bị hỏng toàn bộ 5 cảm biến ToF và đồng thời hỏng toàn bộ 5 cảm biến THM (`96/96` trùng khớp tuyệt đối), ngoài ra khoảng `5–6%` chuỗi bị mất lẻ từng cảm biến. Mỗi chuỗi được giữ `max_len = 128` bước cuối (vì pha `Gesture` luôn nằm ở cuối chuỗi, `95.1%` chuỗi có độ dài `≤ 128`), đệm 0 ở bên trái kèm mặt nạ bước thực `mask` kích thước `(N, 1, 128)` và 2 cờ hiện diện cảm biến `[has_tof, has_thm]` (bằng `0` khi cả 5 cảm biến của nhóm đó đều hỏng trên toàn cửa sổ).
  - Tách riêng 3 nhóm kênh đầu vào (tổng **77 kênh**):
    - **IMU (14 kênh, giống `cnn1d_v2`):** `lin_acc_x/y/z`, `grav_x/y/z`, `angvel_x/y/z`, `angvel_mag`, `jerk_x/y/z` (sai phân bậc nhất của `lin_acc`), `rot_missing` (đã đối xứng trục cho người thuận tay trái).
    - **ToF (47 kênh):** `35` thống kê không gian trên lưới 8×8 của từng cảm biến `tof_1..5` (`active, mean, std, min, max, lr_diff, tb_diff`), `7` đặc trưng liên cảm biến (`tof_active_mean/std`, `tof_mean/min_dist_all`, `tof_5_vs_1234_active`, `tof_5_vs_3_mean`, `tof_min_dist_diff`) và `5` cờ `tof_1..5_broken`.
    - **THM (16 kênh):** `5` độ lệch nhiệt so với đầu chuỗi `thm_1..5_delta`, `6` đặc trưng chênh lệch liên cảm biến (`thm_delta_mean/std/max/min`, `thm_123_vs_45_delta`, `thm_delta_diff`) và `5` cờ `thm_1..5_broken` (loại bỏ nhiệt độ tuyệt đối `thm_1..5` vì phụ thuộc nhiệt độ phòng và cơ địa từng người).
  - Chuẩn hóa z-score riêng từng kênh chỉ dựa trên thống kê (`nanmean`, `nanstd`) của 4 fold train, sau đó gán các vị trí đệm `NaN` về `0` để không rò rỉ dữ liệu.
- **Quy ước huấn luyện và đánh giá (`src/multi_cnn/train.py`):**
  - Tối ưu bằng `AdamW (lr = 1e-3)`, `CrossEntropyLoss(label_smoothing = 0.1)`, `batch_size = 64`, tối đa `200` epoch, dừng sớm `patience = 20`.
  - Mọi cấu hình đều chạy trên **3 seed (`42, 0, 1`)**, đồng bộ hoàn toàn với `src/cnn1d_v2/train.py`.
  - Độ đo `competition_score = (Binary F1 + Macro F1_9classes) / 2` (`src/metric.py`). Mỗi mô hình được chấm trên **2 chế độ đầu vào**:
    - **`Full`:** dùng đủ IMU + ToF + THM theo dữ liệu thực.
    - **`IMU-only`:** ép `has_tof = 0` và `has_thm = 0` (tắt toàn bộ nhánh ToF và THM về 0) để đo trực tiếp độ bền khi mất cảm biến phụ.
    - **`Mean = (Full + IMU-only) / 2`:** điểm cân bằng cả hai kịch bản (cũng là tiêu chí chọn checkpoint tốt nhất khi bật `mod_drop > 0`).
  - Mỗi bảng báo cáo song song **CV 1 seed** (`mean ± std` qua 3 seed, phản ánh độ ổn định của từng seed đơn lẻ) và **OOF Ensemble 3 seed** (trung bình xác suất 3 seed trên `6.623` chuỗi dev, khớp với cách dự đoán thực tế trên Holdout).

---

## 2. Kiến trúc gộp cảm biến và Modality Dropout

### 2.1. Gộp sớm 1 nhánh (`Early Fusion`) so với Tách 3 nhánh CNN riêng (`Three-Branch`)

- **Giả thuyết:** 3 nhóm cảm biến có bản chất vật lý và mật độ kênh rất lệch nhau (14 kênh động học IMU, 47 kênh khoảng cách ToF, 16 kênh biến thiên nhiệt THM). Nếu nối thẳng thành 77 kênh đưa vào chung 1 nhánh Conv1d (`early_fusion`), ngay từ tầng tích chập đầu tiên mỗi bộ lọc đã cộng trộn trọng số của cả 3 cảm biến; khi mất ToF và THM (bằng 0), phân phối tổng kích hoạt trước `ReLU` bị lệch mạnh làm hỏng luôn biểu diễn IMU. Tách 3 nhánh `ConvBranch` riêng biệt (`Conv1d + ReLU * mask + Dropout1d`, không dùng BatchNorm hay MaxPool giống `cnn1d_v2`) rồi mới gộp sau `head_tail_pool` (`tail_len = 32`) kèm 2 bit cờ `[has_tof, has_thm]` sẽ giữ độc lập đường truyền đặc trưng của từng cảm biến.

| Kiến trúc (`mod_drop = 0.0`) | Kênh các nhánh | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean | Quyết định |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `early_fusion` (1 nhánh chung) | `[128, 256]` | 137k | 0.8029 ± 0.0013 | 0.5972 ± 0.0046 | 0.7001 ± 0.0029 | 0.8091 | 0.6077 | 0.7084 | Bỏ |
| **`3branch_base`** (3 nhánh riêng) | `IMU [128,256], ToF [64,128], THM [32,64]` | **162k** | **0.8372 ± 0.0020** | **0.7061 ± 0.0050** | **0.7717 ± 0.0029** | **0.8411** | **0.7151** | **0.7781** | **Giữ (thắng 15/15 fold)** |

- **Kết quả & rút ra:** Tách 3 nhánh thắng tuyệt đối cả `15/15` cặp `fold × seed`, tăng `+0.0320` ở OOF Full (`Macro F1` vọt từ `0.6412` lên `0.6981`) và tăng `+0.1074` ở OOF IMU ngay cả khi chưa hề bật Modality Dropout. Tuy vậy, khi chưa có Modality Dropout, tầng phân loại cuối `fc` vẫn ỷ lại vào nhánh ToF/THM nên điểm `OOF IMU = 0.7151` còn thấp hơn nhiều so với mô hình CNN chỉ học IMU (`0.7957`).

### 2.2. Quét xác suất Modality Dropout (`mod_drop`)

- **Thiết kế:** Trong lúc train, với xác suất `p = mod_drop` trên từng mẫu, ta tắt đồng thời cả cặp `(has_tof, has_thm)` về `0` (khớp với quy luật mất đồng thời `96/96` chuỗi trong dữ liệu thực). Khác với Dropout thông thường trên nơ-ron, ở đây **không nhân bù hệ số `1 / (1 - p)`** cho nhánh còn bật, vì lúc suy luận thật cờ hiện diện chỉ nhận giá trị nhị phân `{0, 1}`.

| `mod_drop` (trên `3branch_base`) | CV Full | CV IMU | CV Mean | OOF Full (`bin / mac`) | OOF IMU (`bin / mac`) | OOF Mean | Quyết định |
|---:|---:|---:|---:|---|---|---:|---|
| `0.00` *(nền)* | 0.8372 ± 0.0020 | 0.7061 ± 0.0050 | 0.7717 ± 0.0029 | 0.8411 (`0.9841 / 0.6981`) | 0.7151 (`0.9558 / 0.4744`) | 0.7781 | Nền |
| `0.25` | 0.8400 ± 0.0010 | 0.7749 ± 0.0010 | 0.8075 ± 0.0008 | **0.8472** (`0.9856 / 0.7088`) | 0.7780 (`0.9752 / 0.5807`) | 0.8126 | Tăng mạnh |
| `0.40` | **0.8402 ± 0.0040** | 0.7780 ± 0.0046 | 0.8091 ± 0.0043 | 0.8456 (`0.9856 / 0.7056`) | 0.7816 (`0.9733 / 0.5900`) | 0.8136 | Tiếp tục tăng |
| **`0.50`** | 0.8398 ± 0.0018 | 0.7807 ± 0.0003 | **0.8103 ± 0.0008** | 0.8466 (`0.9850 / 0.7081`) | **0.7860** (`0.9742 / 0.5979`) | **0.8163** | **Chốt `0.50`** |
| `0.60` | 0.8386 ± 0.0010 | **0.7809 ± 0.0016** | 0.8097 ± 0.0013 | 0.8446 (`0.9861 / 0.7032`) | 0.7853 (`0.9768 / 0.5938`) | 0.8150 | Bỏ (qua đỉnh) |

- **Kết quả & rút ra:**
  - Modality Dropout không gây đánh đổi làm hại chế độ đủ cảm biến mà còn đóng vai trò **điều chuẩn chống phụ thuộc chéo**: tại `mod_drop = 0.50`, `OOF IMU` tăng vọt **`+0.0709`** (`0.7151 → 0.7860`, `Macro F1` tăng từ `0.4744` lên `0.5979`), đồng thời **`OOF Full` cũng tăng thêm `+0.0055`** (`0.8411 → 0.8466`) do nhánh xương sống IMU buộc phải học đặc trưng vững chắc hơn.
  - Nâng tiếp lên `0.60` khiến hai nhánh ToF và THM chỉ được nhìn dữ liệu ở 40% số mẫu, làm `OOF Full` giảm về `0.8446` và `OOF IMU` cũng không tăng thêm → khóa `mod_drop = 0.50`.

---

## 3. Cân bằng sức chứa các nhánh CNN và kiểm tra siêu tham số

### 3.1. Độ rộng nhánh ToF và nhánh THM (`mod_drop = 0.50`, `IMU [128, 256]`)

- **Quan sát & giả thuyết:** Ở `3branch_md0.50`, điểm train đạt `0.9725` cao hơn nhiều so với val (`~0.810`). Dù nhánh ToF có tới 47 kênh đầu vào, đây không phải tín hiệu thô độc lập mà là các thống kê tóm tắt trên 5 lưới 8×8 nên tương quan nội tại rất lớn; ngoài ra ToF chỉ được cập nhật có ích trên 50% số lượt học. Do đó cấp quá nhiều bộ lọc cho ToF sẽ dễ học thuộc nhiễu theo từng người, trong khi thu gọn thành một "cổ chai" vừa đủ sẽ buộc nhánh ToF chỉ giữ thông tin vị trí cốt lõi.

| Thay đổi độ rộng kênh | Kênh `(IMU / ToF / THM)` | Params | Train | `val_loss` | CV Mean | OOF Full | OOF IMU | OOF Mean | Quyết định |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tof_vsmall` | `[128,256] / [16,32] / [32,64]` | 128k | 0.9428 | 1.2607 | 0.8097 ± 0.0007 | 0.8446 | 0.7859 | 0.8153 | Bỏ (quá hẹp) |
| **`tof_small`** | **`[128,256] / [32,64] / [32,64]`** | **136k** | **0.9545** | **1.2434** | **0.8126 ± 0.0015** | **0.8479** | **0.7888** | **0.8184** | **Giữ (đỉnh 2 lớp)** |
| `md0.50` *(nền cũ)* | `[128,256] / [64,128] / [32,64]` | 162k | 0.9725 | 1.2592 | 0.8103 ± 0.0008 | 0.8466 | 0.7860 | 0.8163 | Nền trước đó |
| `tof_wide` | `[128,256] / [128,256] / [32,64]` | 249k | 0.9847 | 1.2919 | 0.8089 ± 0.0002 | 0.8421 | 0.7856 | 0.8139 | Bỏ (overfit nặng) |
| `tof_thm_small` | `[128,256] / [32,64] / [16,32]` | 130k | 0.9524 | 1.2449 | 0.8107 ± 0.0014 | 0.8458 | 0.7855 | 0.8156 | Bỏ |
| `tof_small_thm_wide` | `[128,256] / [32,64] / [64,128]` | 159k | 0.9633 | 1.2486 | 0.8130 ± 0.0022 | 0.8434 | 0.7888 | 0.8161 | Bỏ (`OOF Full -0.0045`) |

- **Rút ra:** Cấu hình `ToF [32, 64]` và `THM [32, 64]` (`tof_small`, `136.470` tham số) tạo tỷ lệ đặc trưng `IMU : ToF : THM = 4 : 1 : 1` hợp lý, giảm `val_loss` xuống thấp nhất nhóm CNN thuần (`1.2434`), thắng nền `md0.50` trên `10/15` fold ở Mean (`11/15` fold ở Full) và nâng đồng thời cả `OOF Full` (`0.8479`) lẫn `OOF IMU` (`0.7888`). Mở rộng ToF lên `[128, 256]` làm `train` vọt lên `0.9847`, `val_loss` xấu đi rõ (`1.2919`) và `OOF Full` tụt `-0.0058`.

### 3.2. Độ sâu CNN và các siêu tham số quanh `tof_small`

Giữ cố định nền `tof_small` (`[128,256] / [32,64] / [32,64]`, `mod_drop = 0.50`) và kiểm tra lần lượt từng yếu tố một:

| Thay đổi so với `tof_small` | Params | CV Full | CV IMU | CV Mean | OOF Full | OOF IMU | OOF Mean | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Nền `tof_small`** (`2 lớp, k=3, tail=32, drop=0.3/0.2, wd=0`) | **136k** | 0.8417 ± 0.0017 | 0.7835 ± 0.0019 | 0.8126 ± 0.0015 | 0.8479 | 0.7888 | **0.8184** | **Giữ làm nền 2 lớp** |
| Tăng lên **3 lớp** (`[128,128,256] / [32,32,64] / [32,32,64]`) | 192k | 0.8411 ± 0.0015 | **0.7850 ± 0.0013** | 0.8130 ± 0.0010 | **0.8483** | **0.7910** | **0.8196** | Tăng nhẹ, nhưng +56k params |
| `tof_kernel = thm_kernel = 5` — *thất bại* | 149k | 0.8402 ± 0.0018 | 0.7830 ± 0.0009 | 0.8116 ± 0.0014 | 0.8477 | 0.7872 | 0.8174 | Bỏ (giữ `k = 3`) |
| `tof_kernel = thm_kernel = 7` — *thất bại* | 161k | 0.8411 ± 0.0025 | 0.7788 ± 0.0023 | 0.8099 ± 0.0004 | 0.8473 | 0.7839 | 0.8156 | Bỏ |
| `tail_len = 24` — *thất bại* | 136k | 0.8413 ± 0.0019 | 0.7800 ± 0.0006 | 0.8106 ± 0.0011 | 0.8464 | 0.7846 | 0.8155 | Bỏ (cắt hụt pha Gesture) |
| `tail_len = 48` — *thất bại nặng* | 136k | 0.8271 ± 0.0020 | 0.7568 ± 0.0017 | 0.7920 ± 0.0006 | 0.8300 | 0.7620 | 0.7960 | Bỏ (`-0.0224`, lấn vào pha đưa tay) |
| `dropout = 0.2, block_dropout = 0.1` — *thất bại* | 136k | 0.8370 ± 0.0010 | 0.7801 ± 0.0016 | 0.8086 ± 0.0012 | 0.8431 | 0.7841 | 0.8136 | Bỏ (overfit hơn) |
| `dropout = 0.4, block_dropout = 0.3` — *thất bại* | 136k | **0.8439 ± 0.0014** | 0.7823 ± 0.0032 | **0.8131 ± 0.0014** | 0.8477 | 0.7825 | 0.8151 | Bỏ (`OOF IMU -0.0063`) |
| `weight_decay = 0.01` — *thất bại* | 136k | 0.8401 ± 0.0018 | 0.7848 ± 0.0019 | 0.8124 ± 0.0013 | 0.8435 | 0.7876 | 0.8155 | Bỏ (`OOF Full -0.0044`) |

- **Rút ra:**
  - `tail_len = 32` khớp đúng độ dài thực của pha `Gesture` (trung vị `31` bước trong EDA): kéo lên `48` bước làm trung bình đoạn `Tail` bị pha loãng bởi chuyển động đưa tay lên mặt (`Transition`), kéo điểm tụt mạnh `-0.0224`.
  - `weight_decay = 0.01` trong `AdamW` kéo co trọng số ở 100% các bước cập nhật trên mọi nhánh, trong khi hai nhánh nhỏ ToF/THM chỉ có tín hiệu ở 50% mẫu do `mod_drop = 0.50`, dẫn tới phạt quá mức lên nhánh phụ và làm giảm `OOF Full`.
  - Bản 3 lớp chỉ nhích nhẹ `CV Mean +0.0004` (`9/15` fold) nhưng tốn thêm `56k` tham số, nên ta giữ khung CNN 2 lớp gọn nhẹ (`tof_small`) để ghép tầng thời gian BiLSTM ở bước tiếp theo.

---

## 4. Tầng gộp thời gian: Head–Tail Pooling so với BiLSTM

### 4.1. Thiết kế tầng gộp BiLSTM và chọn bước nén thời gian (`pool_stride`)

Ở chế độ `head_tail` thuần, mỗi nhánh CNN lấy trung bình có mặt nạ riêng trên nửa đầu (`Head`) và 32 bước cuối (`Tail`), nên mô hình chưa học trực tiếp trình tự chuyển tiếp chi tiết theo thời gian giữa 3 cảm biến. Khi chuyển sang `--fusion bilstm` (`src/multi_cnn/models.py`):
1. Tại mỗi bước thời gian `t`, ghép đặc trưng đầu ra của 3 nhánh CNN cùng 2 kênh cờ cảm biến trải dọc theo `mask` thành vector `256 + 64 + 64 + 2 = 386` kênh.
2. Nén trục thời gian bằng **Masked `AvgPool1d(pool_stride)`** (chỉ chia cho số bước thực có `mask = 1`) để giảm nhiễu bước lẻ và tăng tốc cho RNN.
3. Dịch các bước thực từ cuối chuỗi về đầu chuỗi để chạy `pack_padded_sequence` qua **BiLSTM 1 lớp** (đảm bảo trạng thái ẩn hai chiều không đọc qua vùng đệm 0), sau đó dịch trả lại vị trí cũ và tổng hợp bằng `head_tail_pool(tail_len // pool_stride)`.

Thử nghiệm bước nén `pool_stride` và các cách hãm overfit truyền thống trên BiLSTM (`rnn_hidden = 64` và `128`):

| Cấu hình BiLSTM | `stride` | `hidden` | Params | Best ep | Train | CV Mean | OOF Full (`bin / mac`) | OOF IMU (`bin / mac`) | OOF Mean | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| `bilstm_s1_h128` | 1 | 128 | 660k | 43 | 0.9734 | 0.8056 ± 0.0001 | 0.8473 (`0.9899 / 0.7046`) | 0.7879 (`0.9809 / 0.5950`) | 0.8176 | Chậm, overfit sớm |
| `bilstm_s2_h128` | 2 | 128 | 660k | 45 | 0.9759 | 0.8041 ± 0.0007 | **0.8496** (`0.9893 / 0.7099`) | 0.7877 (`0.9824 / 0.5930`) | 0.8186 | `stride=2` tốt & nhanh hơn `1` |
| `bilstm_s2_h64` | **2** | 64 | 359k | 53 | 0.9711 | 0.8065 ± 0.0018 | 0.8486 (`0.9894 / 0.7078`) | 0.7887 (`0.9823 / 0.5952`) | 0.8187 | Cân bằng hơn `h128` |
| `bilstm_s4_h64` | 4 | 64 | 359k | 50 | 0.9754 | 0.8058 ± 0.0010 | 0.8484 (`0.9901 / 0.7067`) | 0.7871 (`0.9814 / 0.5927`) | 0.8177 | Nén 4× làm giảm IMU |
| `bilstm_s2_h64_wd0.001` | 2 | 64 | 359k | 46 | 0.9617 | 0.8065 ± 0.0019 | 0.8470 (`0.9873 / 0.7067`) | 0.7905 (`0.9808 / 0.6003`) | 0.8188 | Đi ngang (`Full` giảm, `IMU` tăng) |
| `bilstm_s2_h64_wd0.01` | 2 | 64 | 359k | 48 | 0.9654 | 0.8059 ± 0.0009 | 0.8451 (`0.9892 / 0.7011`) | **0.7910** (`0.9807 / 0.6012`) | 0.8180 | Tụt `OOF Full -0.0035` |
| `bilstm_s2_h128_wd0.01` | 2 | 128 | 660k | 42 | 0.9776 | 0.8039 ± 0.0013 | 0.8459 (`0.9898 / 0.7021`) | 0.7862 (`0.9822 / 0.5902`) | 0.8161 | Tụt `OOF Full -0.0037` |
| `bilstm_s2_h64_drop_high` (`0.4/0.3`) | 2 | 64 | 359k | 64 | 0.9604 | **0.8076 ± 0.0004** | 0.8449 (`0.9900 / 0.6998`) | 0.7912 (`0.9819 / 0.6006`) | 0.8181 | Tụt `OOF Full -0.0037` |

- **Phát hiện quan trọng:**
  - `pool_stride = 2` (nén 128 bước xuống 64 bước) là điểm cân bằng tốt nhất: nhanh hơn và chính xác hơn `stride = 1`, đồng thời không làm mất chi tiết chuyển động như `stride = 4`.
  - BiLSTM nâng **Binary F1** lên rất rõ (`0.989–0.990` ở Full và `0.981–0.982` ở IMU-only, so với `0.9860 / 0.9755` của `head_tail`), chứng tỏ đọc diễn biến hai chiều toàn chuỗi giúp nhận diện cực chắc một chuỗi có phải hành vi BFRB hay không.
  - Tuy nhiên, ở `rnn_hidden = 64` và `128`, mô hình hội tụ quá nhanh (`best epoch ~43–53`, `train > 0.971`), khiến `CV Mean` từng seed thấp hơn `head_tail`. Dùng `weight_decay` hay tăng `dropout` toàn mạng không giải quyết được gốc rễ vì chúng làm yếu luôn hai nhánh CNN phụ ToF/THM (`Full Macro F1` rơi xuống `~0.700–0.702`).

### 4.2. Thu gọn kích thước ẩn `rnn_hidden` — giải quyết đúng nút thắt tham số của BiLSTM

- **Giả thuyết:** Vì đầu vào của BiLSTM rộng tới `386` kênh (`8 × (386 + h) × h` tham số), ở `h = 128` riêng lớp BiLSTM ngốn `527k / 660k` tham số (`80%` toàn mạng), và ở `h = 64` vẫn chiếm `231k / 359k` (`65%`). Khi dữ liệu train chỉ có 65 người (~5.300 chuỗi/fold), dung lượng hồi quy quá lớn làm BiLSTM ghi nhớ đặc trưng riêng của người trong tập train. Giảm trực tiếp `rnn_hidden` sẽ cắt đúng lượng tham số dư thừa ở BiLSTM, tạo cổ chai buộc tầng hồi quy chỉ giữ quy luật chuyển động chung mà **giữ nguyên 100% năng lực trích xuất của 3 nhánh CNN**.

| Cấu hình (`pool_stride = 2`) | `rnn_hidden` | Params | Best ep | `val_loss` | CV Full | CV IMU | CV Mean | OOF Full (`bin / mac`) | OOF IMU (`bin / mac`) | OOF Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `tof_small` (`head_tail` đối chiếu) | — | 136k | 91 | 1.2434 | **0.8417 ± 0.0017** | **0.7835 ± 0.0019** | **0.8126 ± 0.0015** | 0.8479 (`0.9860 / 0.7099`) | 0.7888 (`0.9755 / 0.6021`) | 0.8184 |
| `bilstm_s2_h128` | 128 | 660k | 45 | 1.2683 | 0.8357 ± 0.0024 | 0.7726 ± 0.0025 | 0.8041 ± 0.0007 | 0.8496 (`0.9893 / 0.7099`) | 0.7877 (`0.9824 / 0.5930`) | 0.8186 |
| `bilstm_s2_h64` | 64 | 359k | 53 | 1.2506 | 0.8369 ± 0.0022 | 0.7761 ± 0.0013 | 0.8065 ± 0.0018 | 0.8486 (`0.9894 / 0.7078`) | 0.7887 (`0.9823 / 0.5952`) | 0.8187 |
| `bilstm_s2_h32` | 32 | 232k | 64 | 1.2358 | 0.8382 ± 0.0024 | 0.7822 ± 0.0014 | 0.8102 ± 0.0019 | 0.8488 (`0.9873 / 0.7102`) | 0.7946 (`0.9812 / 0.6081`) | 0.8217 |
| **`bilstm_s2_h16`** | **16** | **175k** | **79** | **1.2280** | 0.8396 ± 0.0024 | 0.7794 ± 0.0020 | 0.8095 ± 0.0021 | **0.8521** (`0.9896 / 0.7145`) | **0.7955** (`0.9812 / 0.6098`) | **0.8238** |
| `bilstm_s2_h12` | 12 | 162k | 82 | 1.2484 | 0.8365 ± 0.0003 | 0.7787 ± 0.0008 | 0.8076 ± 0.0004 | 0.8493 (`0.9876 / 0.7110`) | 0.7940 (`0.9797 / 0.6083`) | 0.8217 |

- **Kết quả & lý do chốt `rnn_hidden = 16`:**
  - Đường cong theo `rnn_hidden` có đỉnh lồi rất rõ tại **`h = 16`** (`175.474` tham số, trong đó BiLSTM chỉ còn ~52k tham số): `val_loss` giảm liên tục từ `1.2683` xuống mức thấp nhất toàn bộ quá trình tinh chỉnh (`1.2280`), `OOF Full` lần đầu vượt mốc `0.85` (**`0.8521`**, `Macro F1 = 0.7145`), và `OOF IMU-only` đạt **`0.7955`** — ngang bằng mô hình `cnn1d_v2` chuyên biệt chỉ học IMU (`0.7957`) dù là một mô hình đa cảm biến duy nhất.
  - Thu hẹp tiếp xuống `h = 12` (vector trước `fc` chỉ còn `48` chiều cho 18 lớp) làm `val_loss` tăng ngược lên `1.2484` và mọi chỉ số CV lẫn OOF đều giảm.
  - Kiểm tra thêm độ nhất quán theo từng fold của bộ **3-seed ensemble** (đúng cơ chế dự đoán thực tế khi đem chấm Holdout): `bilstm_s2_h16` đạt **`0.8235 ± 0.0073`**, **thắng `tof_small` (`head_tail`, `0.8182 ± 0.0074`) tuyệt đối trên cả `5/5` fold** (`+0.0054` OOF Mean) với `val_loss` thấp hơn `-0.0154`. Vì vậy ta khóa cấu hình **`3-branch CNN + BiLSTM (pool_stride = 2, rnn_hidden = 16)`** làm mô hình cuối cùng `multi_cnn_final`.

---

## 5. Phân tích quá trình học và phân tích lỗi trên OOF (`multi_cnn_final`)

### 5.1. Đường cong huấn luyện (Learning Curve)

![Đường cong huấn luyện 5 fold (Seed 42) — multi_cnn_final](./figures/multi_cnn_final_learning_curve_seed42.png)

- Ở cả 5 fold, `val_loss` giảm mượt về vùng `1.20–1.25` sau khoảng 35–50 epoch rồi **đi ngang phẳng**, không có hiện tượng bật tăng ngược sau đáy nhờ kết hợp `label_smoothing = 0.1`, `mod_drop = 0.50` và cổ chai BiLSTM `h = 16`.
- Trong ~35 epoch đầu, `train (drop)` có loss cao hơn và score thấp hơn `val (Full)` do lúc train mô hình bị tắt ngẫu nhiên 50% ToF+THM cùng `Dropout1d(0.2)` và `Dropout(0.3)`. Cả ba đường đánh giá `val Full` (`~0.84`), `val Mean` (`~0.81`) và `val IMU` (`~0.78`) đều tăng song song và hội tụ ổn định quanh epoch `60–105`.

### 5.2. So sánh ma trận nhầm lẫn và F1 từng lớp BFRB: `IMU-only` so với `Full`

Hai ma trận nhầm lẫn chuẩn hóa theo hàng trên toàn bộ `6.623` chuỗi OOF của `multi_cnn_final` khi **đủ cảm biến (`Full`)** và khi **tắt hoàn toàn ToF + THM (`IMU-only`)**:

![Confusion Matrix OOF (Full: IMU + ToF + THM) — multi_cnn_final](./figures/multi_cnn_final_oof_vi.png)

![Confusion Matrix OOF (IMU-only: tắt ToF + THM) — multi_cnn_final](./figures/multi_cnn_final_imu_oof_vi.png)

#### Bảng Precision / Recall / F1 từng lớp trên OOF (`multi_cnn_final`, `6.623` chuỗi)

| Lớp hành vi | IMU-only P | IMU-only R | **IMU-only F1** | Full P | Full R | **Full F1** | **Tăng nhờ ToF+THM (`ΔF1`)** | Số mẫu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Forehead - scratch` (Trán - gãi) | 0.740 | 0.821 | 0.779 | 0.809 | 0.869 | **0.838** | `+0.059` | 520 |
| `Above ear - pull hair` (Trên tai - giật tóc) | 0.596 | 0.583 | 0.589 | 0.779 | 0.774 | **0.776** | **`+0.187`** | 518 |
| `Forehead - pull hairline` (Trán - giật chân tóc) | 0.606 | 0.587 | 0.596 | 0.763 | 0.737 | **0.750** | **`+0.153`** | 520 |
| `Neck - scratch` (Cổ - gãi) | 0.603 | 0.612 | 0.607 | 0.710 | 0.710 | **0.710** | `+0.102` | 520 |
| `Neck - pinch skin` (Cổ - véo da) | 0.488 | 0.477 | 0.483 | 0.630 | 0.681 | **0.654** | **`+0.172`** | 520 |
| `Cheek - pinch skin` (Má - véo da) | 0.487 | 0.499 | 0.493 | 0.633 | 0.648 | **0.641** | **`+0.148`** | 517 |
| `Eyelash - pull hair` (Lông mi - nhổ lông) | 0.578 | 0.564 | 0.571 | 0.616 | 0.583 | **0.599** | `+0.028` | 520 |
| `Eyebrow - pull hair` (Lông mày - nhổ lông) | 0.417 | 0.348 | 0.379 | 0.537 | 0.460 | **0.495** | `+0.116` | 518 |
| *Gộp 10 lớp `non_target` (Non-BFRB)* | *0.957* | *0.981* | *0.968* | *0.974* | *0.986* | ***0.980*** | *`+0.011`* | *2.470* |

#### Thay đổi ở các cặp nhầm lẫn lớn nhất (`IMU-only` → `Full`)
- **Các cặp khác vùng không gian (cổ – tai – má – trán) giảm lỗi rõ rệt nhờ ToF + THM:**
  - `Neck - pinch skin` → `Above ear - pull hair`: giảm một nửa từ **85** lần (`16.3%`) xuống **43** lần (`8.3%`); chiều ngược lại `Above ear` → `Neck - pinch` giảm từ **78** lần (`15.1%`) xuống **31** lần (`6.0%`).
  - `Neck - pinch skin` → `Cheek - pinch skin`: giảm từ **72** lần (`13.8%`) xuống **42** lần (`8.1%`).
  - `Eyebrow - pull hair` → `Cheek - pinch skin`: giảm từ **71** lần (`13.7%`) xuống **45** lần (`8.7%`).
- **Hai cụm lỗi còn lại ở chế độ `Full` đều là các cặp trùng hoặc sát vị trí vật lý:**
  - `Eyebrow - pull hair` ↔ `Eyelash - pull hair`: **108** lần chiều đi (`20.8%`) và **90** lần chiều về (`17.3%`) — lông mày và lông mi chỉ cách nhau `1–2 cm` nên khoảng cách ToF từ cổ tay tới mặt và bức xạ nhiệt gần như trùng nhau.
  - `Neck - scratch` ↔ `Neck - pinch skin`: **89** lần chiều đi (`17.1%`) và **60** lần chiều về (`11.5%`) — cùng đặt tay tại vùng cổ, chỉ khác thao tác ngón tay gãi hay véo mà cảm biến đeo ở cổ tay khó tách triệt để.

---

## 6. Kết quả cuối cùng, đánh giá Holdout và đối chiếu toàn dự án

### 6.1. Kết quả chốt của `multi_cnn_final` (chấm Holdout 1 lần duy nhất)

- **Cấu hình khóa cuối (`multi_cnn_final`):** `ThreeBranchCNN` 2 lớp (`IMU [128, 256]`, `ToF [32, 64]`, `THM [32, 64]`, `kernel = 3`, `block_dropout = 0.2`), `mod_drop = 0.50`, gộp bằng `BiLSTM` (`pool_stride = 2`, `rnn_hidden = 16`), `head_tail_pool` (`tail_len = 32`), `dropout = 0.3`, `label_smoothing = 0.1`, `weight_decay = 0.0`, 3 seed (`42, 0, 1`), tổng **`175.474` tham số**.

| Tập đánh giá | **Full (IMU + ToF + THM)** | **IMU-only (tắt ToF + THM)** | **Mean** |
|---|---|---|---|
| **CV 1 seed** *(trung bình ± std của 3 seed)* | `0.8408 ± 0.0009` | `0.7799 ± 0.0030` | `0.8103 ± 0.0016` |
| **OOF Ensemble 3 seed** *(65 người, 6.623 chuỗi)* | **`0.8518`** (`bin 0.9878, mac 0.7158`) | **`0.7940`** (`bin 0.9808, mac 0.6072`) | **`0.8229`** |
| **Holdout 3 seed** *(16 người, 1.528 chuỗi, 15 model)* | **`0.8924`** (`bin 0.9995, mac 0.7854`) | **`0.8269`** (`bin 0.9917, mac 0.6622`) | **`0.8597`** |

*(Ghi chú về tái lập: chênh lệch rất nhỏ `0.0009` giữa lượt quét `bilstm_s2_h16` `OOF Mean 0.8238` và lượt chạy chốt `multi_cnn_final` `OOF Mean 0.8229` đến từ thứ tự cộng dấu phẩy động song song của cuDNN trên GPU; `CV Mean` ở lượt chốt thậm chí nhỉnh hơn `0.8103 ± 0.0016` so với `0.8095 ± 0.0021` và đạt `val_loss` thấp nhất `1.2244`.)*

- Trên `1.528` chuỗi của 16 người Holdout chưa từng gặp:
  - Ở chế độ **Full**, mô hình đạt **`0.8924`**, trong đó `Binary F1 = 0.9995` (**chỉ nhầm đúng `1 / 1.528` chuỗi** giữa BFRB và Non-BFRB!) và `Macro F1 = 0.7854`.
  - Ở chế độ **IMU-only**, cùng mô hình đó đạt **`0.8269`** (`Binary F1 = 0.9917`, `Macro F1 = 0.6622`).
  - So trực tiếp trên cùng tập Holdout, việc bổ sung ToF + THM nâng tổng điểm thêm **`+0.0655`** và nâng `Macro F1` thêm **`+0.1232`**, xác nhận trọn vẹn giả thuyết đặt ra từ các báo cáo IMU trước đó.

### 6.2. Đối chiếu với các mô hình trước trong dự án

| Mô hình | Đầu vào khi đánh giá | CV 1 seed (5 fold) | OOF Score (`bin / mac`) | Holdout Score (`bin / mac`) |
|---|---|---:|---|---|
| Logistic Regression (`logistic_imu_final`) | Bảng IMU (472 cột) | 0.7454 ± 0.0033 | 0.7452 (`0.9661 / 0.5243`) | 0.7913 (`0.9864 / 0.5961`) |
| Random Forest (`rf_imu_final`) | Bảng IMU (241 cột) | 0.7221 ± 0.0107 | 0.7223 (`0.9493 / 0.4952`) | 0.7641 (`0.9701 / 0.5582`) |
| HistGradientBoosting (`gb_imu_final`) | Bảng IMU (472 cột) | 0.7628 ± 0.0080 | 0.7632 (`0.9655 / 0.5610`) | 0.8141 (`0.9876 / 0.6407`) |
| CNN1D v1 (`report_imu.md`, 5 seed = 25 model) | Chuỗi IMU (11 kênh) | 0.779 | 0.790 (`0.976 / 0.605`) | 0.829 (`0.994 / 0.665`) |
| CNN1D v2 (`src/cnn1d_v2`, 3 seed = 15 model) | Chuỗi IMU (14 kênh) | 0.7922 ± 0.0018 | 0.7957 (`0.9779 / 0.6135`) | — |
| **`Multi-CNN + BiLSTM` (`multi_cnn_final`, 3 seed)** | **Khi mất ToF+THM (`IMU-only`)** | `0.7799 ± 0.0030` | **`0.7940`** (`0.9808 / 0.6072`) | **`0.8269`** (`0.9917 / 0.6622`) |
| **`Multi-CNN + BiLSTM` (`multi_cnn_final`, 3 seed)** | **Đủ cảm biến (`Full`)** | **`0.8408 ± 0.0009`** | **`0.8518`** (**`0.9878 / 0.7158`**) | **`0.8924`** (**`0.9995 / 0.7854`**) |

- **Nhận xét tổng kết:**
  1. Tương tự các mô hình trước của nhóm, điểm Holdout cao hơn OOF khoảng `+0.03–0.04` ở cả hai chế độ do nhóm 16 người Holdout dễ hơn mức trung bình của 65 người dev và được lấy trung bình qua 15 mô hình (`5 fold × 3 seed`); vì vậy **OOF trên 65 người (`0.8518` Full / `0.7940` IMU-only)** vẫn là thước đo chính để so sánh.
  2. Khi mất hoàn toàn ToF và THM, `multi_cnn_final` (`0.7940` OOF, `0.8269` Holdout) vượt xa Logistic (`+0.0488` OOF) và HistGB (`+0.0308` OOF), đồng thời bám sát mô hình `CNN1D` chuyên biệt chỉ học IMU (`0.7957` OOF, `0.829` Holdout 5-seed) mà không cần duy trì hai mô hình riêng cho hai kịch bản cảm biến.
  3. Khi có đủ 3 nhóm cảm biến, `multi_cnn_final` vượt mô hình tốt nhất chỉ dùng IMU (`CNN1D v2`) tới **`+0.0561` OOF Score** và **`+0.1023` OOF Macro F1** (`0.6135 → 0.7158`).
  4. *Ghi nhận thêm cho hướng kết hợp đa mô hình:* hai kiến trúc `head_tail` thuần (mạnh đặc trưng cục bộ) và `BiLSTM` (mạnh ngữ cảnh chuỗi toàn cục) có sai số bổ trợ nhau rõ rệt — thử nghiệm trung bình xác suất 50/50 trên OOF giữa `tof_small` (`head_tail`) và nhánh `BiLSTM` đẩy `OOF Full` lên tới `0.857+` và `OOF IMU-only` lên `0.798+`, rất thuận lợi để ghép ensemble cấp dự án cùng `HistGB` và `CNN1D` qua các file `_oof_probs.npy` / `_test_probs.npy` đã xuất sẵn.

---

## 7. Lệnh chạy tái lập

```powershell
# 1. Tiền xử lý đặc trưng bước thời gian (IMU + ToF + THM)
python src/preprocess.py

# 2. Mô hình 3 nhánh nền chưa Modality Dropout (CV 5 fold, 3 seed)
python src/multi_cnn/train.py --name 3branch_base

# 3. Mốc CNN 2 lớp gọn tối ưu với Modality Dropout 0.5 (head_tail)
python src/multi_cnn/train.py --tof-channels 32 64 --mod-drop 0.5 --name 3branch_md0.50_tof_small

# 4. Cấu hình chốt cuối (3-branch CNN + BiLSTM s2_h16) và chấm Holdout 1 lần duy nhất
python src/multi_cnn/train.py --fusion bilstm --tof-channels 32 64 --mod-drop 0.5 --pool-stride 2 --rnn-hidden 16 --holdout --name multi_cnn_final

# 5. Vẽ Confusion Matrix OOF (tiếng Việt) và Learning Curve từ kết quả chốt
python src/cnn1d/plot_confusion.py outputs/multi_cnn/multi_cnn_final_20261213_162314_oof.csv --vi
python src/cnn1d/plot_confusion.py outputs/multi_cnn/multi_cnn_final_20261213_162314_imu_oof.csv --vi
python src/cnn1d/plot_learning_curve.py outputs/multi_cnn/multi_cnn_final_20261213_162314_history.csv --seed 42
```
