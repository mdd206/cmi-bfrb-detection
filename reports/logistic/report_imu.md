# Báo cáo: Logistic Regression trên bảng đặc trưng IMU

## 1. Mục tiêu và thiết lập

- **Mục tiêu:** Huấn luyện và tinh chỉnh mô hình Logistic Regression trên bảng đặc trưng IMU (`data/processed/imu_tabular.parquet`) theo cùng quy ước đánh giá của dự án, dùng làm mốc đại diện cho nhóm mô hình tuyến tính.
- **Dữ liệu:**
  - Nối `data/processed/imu_tabular.parquet` với `folds/folds.csv` theo `sequence_id`.
  - Tập phát triển (`split == "train"`): **6.623 chuỗi của 65 người**, chia 5 fold theo `subject` (~5.300 chuỗi huấn luyện mỗi fold).
  - Tập holdout (`split == "test"`): **1.528 chuỗi của 16 người**, giữ nguyên không dùng trong lúc tinh chỉnh và chỉ chấm **1 lần duy nhất** sau khi chốt cấu hình.
  - Bộ đầy đủ `all` có **472 cột** tính từ 29 kênh IMU (`lin_acc`, `grav`, `angvel`, `acc_*`, `rot_w/x/y/z`, góc Euler `rot_roll/pitch/yaw/ang_vel`), gồm 6 nhóm: siêu dữ liệu chuỗi (`seq_len`, `rot_missing`: 2 cột), thống kê toàn chuỗi `full_*` (232 cột), thống kê 32 bước cuối `tail32_*` (168 cột), thống kê 16 bước cuối `tail16_*` (22 cột), hiệu trung bình cuối − đầu `delta_tail_head_*` (14 cột), và nhóm động lực/tương quan trên `tail32` (`zcr`, `fft`, `eratio`, `corr`: 34 cột).
  - Không dùng các cột chỉ có ở tập train (`phase`, `behavior`, `orientation`, `sequence_type`).
- **Mô hình và đánh giá:**
  - `LogisticRegression` đa lớp (18 lớp `gesture`, solver `lbfgs`, phạt L2 mặc định với tham số `C`).
  - Mọi bước tiền xử lý đều đặt trong `make_pipeline` (`src/logistic/train.py`), chỉ `fit` trên 4 fold train và `transform` sang fold val/test để tránh rò rỉ dữ liệu.
  - Độ đo `competition_score` (`src/metric.py`): trung bình của Binary F1 (BFRB vs non-BFRB) và Macro F1 trên 9 lớp (8 lớp BFRB + 1 lớp `non_target` gộp 10 cử chỉ còn lại).
  - Đầu ra lưu tại `outputs/logistic/` gồm `_oof.csv`, `_oof_probs.npy`, `_test_probs.npy`, `_summary.csv`, `.log`.

---

## 2. Mô hình nền, chỉnh `C` và thử `class_weight`

### 2.1. Quét `C` với `StandardScaler` (bộ `all`, 472 cột)

Ở cấu hình nền `StandardScaler + LogisticRegression(C = 1.0)`, điểm train là `0.8795` trong khi CV val chỉ đạt `0.7312` (chênh `0.1483`). Mô hình overfit rõ do 472 cột thống kê có nhiều cột tương quan mạnh với nhau, tạo ra ~8.500 trọng số trên ~5.300 mẫu train mỗi fold.

Giảm `C` để tăng phạt L2 xem có giảm overfit được không:

| `C` | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train | Chênh (`train - val`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 *(nền)* | 0.7312 ± 0.0071 | 0.7312 | 0.9624 | 0.5000 | 0.8795 | 0.1483 |
| 0.5 | 0.7323 ± 0.0085 | 0.7324 | 0.9626 | 0.5023 | 0.8698 | 0.1375 |
| 0.3 | 0.7353 ± 0.0093 | 0.7353 | 0.9627 | 0.5078 | 0.8620 | 0.1267 |
| **0.1** | **0.7357 ± 0.0074** | **0.7359** | **0.9639** | **0.5079** | **0.8434** | **0.1077** |
| 0.08 | 0.7356 ± 0.0082 | 0.7357 | 0.9635 | 0.5080 | 0.8396 | 0.1040 |
| 0.05 | 0.7352 ± 0.0104 | 0.7353 | 0.9640 | 0.5067 | 0.8312 | 0.0960 |
| 0.01 | 0.7326 ± 0.0098 | 0.7325 | 0.9601 | 0.5049 | 0.7963 | 0.0637 |

- Giảm `C` từ `1.0` xuống `0.1` giúp giảm overfit và kéo CV lên `0.7357` (`+0.0045`, chủ yếu ở Macro F1: `0.5000 → 0.5079`).
- Giảm sâu hơn (`0.05`, `0.01`) thì cả train lẫn val đều tụt → với `StandardScaler`, chỉnh `C` chỉ lên được tối đa quanh `0.736`.

### 2.2. Thử `class_weight="balanced"` (tại `StandardScaler, C = 0.1`) — *thất bại*

Do số lượng mẫu giữa 18 lớp không đều, thử đặt `class_weight="balanced"` để xem có kéo thêm Macro F1 không:

| `class_weight` | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train | Quyết định |
|---|---:|---:|---:|---:|---:|---|
| `none` | **0.7357 ± 0.0074** | **0.7359** | **0.9639** | **0.5079** | 0.8434 | **Giữ** |
| `balanced` | 0.7336 ± 0.0093 | 0.7338 | 0.9610 | 0.5066 | 0.8366 | **Bỏ (`-0.0021`)** |

- Các lớp ít mẫu nhất trong 18 lớp lại nằm ở nhóm non-BFRB. `balanced` tăng trọng số cho các lớp non-BFRB hiếm này lên ~3–4 lần khiến mô hình dự đoán lệch về non-BFRB, làm giảm Binary F1 (`0.9639 → 0.9610`), trong khi độ đo cuối cùng lại gộp toàn bộ 10 lớp non-BFRB vào chung 1 lớp `non_target`.

---

## 3. Tiền xử lý thang đo và phân phối lệch

### 3.1. Quan sát dữ liệu

Kiểm tra 472 cột trên tập dev (`6.623` chuỗi) cho thấy hai vấn đề ảnh hưởng trực tiếp tới mô hình tuyến tính:
- **Chênh thang đo lớn:** `seq_len` từ `29` đến `671`, `full_max_acc_mag` tới `47.78`, trong khi `zcr` nằm trong `[0, 1]` và `corr` trong `[-1, 1]`.
- **Nhiều cột lệch phải mạnh:** có **88/472 cột có `|skew| > 3`**, lớn nhất là **`32.59`** (`seq_len` trung vị `59` nhưng cực đại `671`; `full_max_acc_mag` trung vị `13.14` nhưng cực đại `47.78`).

`StandardScaler` chỉ trừ trung bình và chia độ lệch chuẩn nên vẫn giữ nguyên đuôi lệch dài. Thử so sánh 4 cách tiền xử lý: không chuẩn hóa (`none`), `StandardScaler`, `RobustScaler`, và `QuantileTransformer(output_distribution="normal") + StandardScaler`. Vì mỗi cách đổi thang đo khác nhau, cả `RobustScaler` và `QuantileTransformer` đều được quét đủ lưới `C` để so sánh ở mức tốt nhất của từng phương pháp.

### 3.2. Kết quả quét `C`

#### `RobustScaler` (bộ `all`, 472 cột)
| `C` | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.7295 ± 0.0086 | 0.7295 | 0.9592 | 0.4999 | 0.8786 |
| 0.3 | 0.7328 ± 0.0105 | 0.7329 | 0.9615 | 0.5044 | 0.8616 |
| 0.1 | 0.7352 ± 0.0110 | 0.7353 | 0.9631 | 0.5076 | 0.8431 |
| **0.05** | **0.7355 ± 0.0124** | **0.7356** | 0.9617 | **0.5095** | 0.8308 |
| 0.03 | 0.7328 ± 0.0118 | 0.7329 | 0.9599 | 0.5059 | 0.8197 |
| 0.01 | 0.7285 ± 0.0099 | 0.7285 | 0.9583 | 0.4987 | 0.7922 |
| 0.003 | 0.7109 ± 0.0130 | 0.7107 | 0.9497 | 0.4718 | 0.7568 |

#### `QuantileTransformer(normal) + StandardScaler` (bộ `all`, 472 cột)
| `C` | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.7353 ± 0.0048 | 0.7352 | 0.9660 | 0.5045 | 0.9065 |
| 0.3 | 0.7417 ± 0.0021 | 0.7416 | **0.9665** | 0.5167 | 0.8886 |
| 0.1 | 0.7423 ± 0.0028 | 0.7423 | 0.9658 | 0.5189 | 0.8688 |
| **0.05** | **0.7451 ± 0.0033** | **0.7450** | **0.9661** | **0.5239** | **0.8551** |
| 0.03 | 0.7439 ± 0.0039 | 0.7438 | 0.9649 | 0.5228 | 0.8427 |
| 0.01 | 0.7410 ± 0.0065 | 0.7408 | 0.9634 | 0.5182 | 0.8158 |

#### Tổng hợp mức tốt nhất của 4 cách tiền xử lý
| `--preprocess` | `C` tốt nhất | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `none` *(thất bại)* | 0.1 | 0.7122 ± 0.0075 | 0.7118 | 0.9559 | 0.4678 | Không hội tụ sau 2.000 vòng (`ConvergenceWarning`), chạy chậm ~20 lần |
| `robust` *(thất bại)* | 0.05 | 0.7355 ± 0.0124 | 0.7356 | 0.9617 | 0.5095 | Đỉnh dịch sang `0.05` nhưng vẫn ngang `standard`, std giữa các fold cao nhất |
| `standard` | 0.1 | 0.7357 ± 0.0074 | 0.7359 | 0.9639 | 0.5079 | Chạm trần quanh `0.736` |
| **`quantile`** | **0.05** | **0.7451 ± 0.0033** | **0.7450** | **0.9661** | **0.5239** | **Cao hơn ở mọi mức `C`, std giảm hơn một nửa** |

- **Nhận xét:**
  - Không chuẩn hóa (`none`) làm bài toán tối ưu mất cân đối thang đo, L-BFGS không hội tụ và điểm tụt `-0.0235`.
  - `RobustScaler` chia cho IQR nên không nén được đuôi phân phối lệch phải; thậm chí các giá trị ngoại lai còn lớn hơn tương đối, làm kết quả dao động mạnh hơn giữa các fold (`std 0.0124`).
  - `QuantileTransformer(normal) + StandardScaler` đưa các cột lệch mạnh về gần phân phối chuẩn, kéo CV lên **`0.7451 ± 0.0033`** tại `C = 0.05` (`+0.0139` so với nền `0.7312`, Macro F1 tăng `+0.0239`). Vùng đỉnh quanh `C = 0.03 – 0.05` khá phẳng (`0.7439 – 0.7451`) và ổn định giữa 5 fold.

---

## 4. Ablation nhóm đặc trưng

Dùng cùng các tập đặc trưng định nghĩa trong `select_features` (`src/tree/train.py`) với `--preprocess quantile` để xem nhóm nào có ích và nhóm nào dư thừa đối với Logistic Regression.

### 4.1. Thử bỏ `rot`, góc Euler và rút gọn về `cnn_like_11`

Vì số cột thay đổi khá nhiều (từ 472 xuống 440, 424, 376 và 241), mỗi bộ đều được kiểm tra lại trên nhiều mức `C` để tránh đánh giá thiếu công bằng do chọn sai `C`:

| `--feature-set` | Số cột | Các `C` đã thử | `C` tốt nhất | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train | Chênh vs `all` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`all`** | **472** | `0.01 → 1.0` | **0.05** | **0.7451 ± 0.0033** | **0.7450** | **0.9661** | **0.5239** | 0.8551 | — |
| `no_rot` *(bỏ `rot_w/x/y/z`)* | 440 | `0.05, 0.08, 0.1, 0.2` | 0.1 | **0.7450 ± 0.0037** | 0.7448 | 0.9659 | 0.5238 | 0.8583 | `-0.0001` |
| `no_rot_euler` *(bỏ `rot` + Euler)* | 376 | `0.01, 0.02, 0.03, 0.05, 0.1, 0.2` | 0.02 | 0.7433 ± 0.0079 | 0.7431 | 0.9641 | 0.5220 | 0.8138 | `-0.0018` |
| `no_rot_euler_yaw_only` *(bỏ `rot` + `yaw`)* | 424 | `0.05, 0.1` | 0.05 | 0.7420 ± 0.0060 | 0.7419 | 0.9656 | 0.5183 | 0.8388 | `-0.0031` |
| `cnn_like_11` *(11 kênh cốt lõi)* | 241 | `0.05, 0.1` | 0.05 | 0.7356 ± 0.0064 | 0.7358 | 0.9604 | 0.5113 | 0.8051 | **`-0.0095`** |

*(Chi tiết thêm: `no_rot` tại `C = 0.05` đạt `0.7441`, `C = 0.08` đạt `0.7441`, `C = 0.2` đạt `0.7425`. `no_rot_euler` tại `C = 0.2 / 0.1 / 0.05 / 0.03 / 0.02 / 0.01` lần lượt là `0.7405 / 0.7417 / 0.7422 / 0.7423 / 0.7433 / 0.7389`. `cnn_like_11` tại `C = 0.1` giảm còn `0.7336`.)*

- **Nhận xét:**
  - Bỏ 32 cột quaternion thô (`no_rot`) ở `C = 0.1` cho điểm gần như bằng hệt `all` (`0.7450` vs `0.7451`).
  - Bỏ thêm nhóm góc Euler (`no_rot_euler`) dù đã tìm đúng đỉnh ở `C = 0.02` vẫn thấp hơn `all` (`0.7433`) và std giữa 5 fold tăng hơn gấp đôi (`0.0033 → 0.0079`).
  - Rút gọn về `cnn_like_11` làm CV tụt mạnh `-0.0095`: mô hình tuyến tính không tự tạo được các biến đổi phi tuyến như góc nghiêng `acc_pitch/roll` hay độ giật `acc_jerk`, nên cần giữ lại các đặc trưng đã tính sẵn này.

### 4.2. Đo mức đóng góp của từng nhóm đặc trưng còn lại

Trên nền `no_rot_euler` (376 cột — đã bỏ cả `rot` lẫn `rot_ang_vel` để không có cột thay thế khi kiểm tra `no_angvel`), lần lượt bỏ từng nhóm và chạy ở cả **2 mức `C = 0.02`** (đỉnh của `no_rot_euler`) và **`C = 0.05`** (đỉnh của `all`):

| `--feature-set` | Số cột | CV ở `C = 0.02` *(vs `0.7433`)* | CV ở `C = 0.05` *(vs `0.7422`)* |
|---|---:|---:|---:|
| `no_rot_euler` *(nền)* | 376 | **0.7433 ± 0.0079** *(—)* | **0.7422 ± 0.0063** *(—)* |
| `full_only` *(bỏ `tail32`, `tail16`, `delta`, `dyn`)* | 170 | 0.6858 ± 0.0083 (`-0.0575`) | 0.6874 ± 0.0101 (`-0.0548`) |
| `no_angvel` *(bỏ `angvel_*`)* | 286 | 0.6966 ± 0.0065 (`-0.0467`) | 0.7004 ± 0.0058 (`-0.0418`) |
| `no_corr` *(bỏ 16 cột `corr` và `eratio`)* | 360 | 0.7281 ± 0.0062 (`-0.0152`) | 0.7292 ± 0.0050 (`-0.0130`) |
| `no_jerk_acc` *(bỏ `acc_jerk/mag/dyn_mag/roll` và `lin_acc_mag`)* | 275 | 0.7370 ± 0.0080 (`-0.0063`) | 0.7344 ± 0.0055 (`-0.0078`) |
| `no_spectral` *(bỏ 18 cột `fft` và `zcr`)* | 358 | 0.7390 ± 0.0045 (`-0.0043`) | 0.7408 ± 0.0051 (`-0.0014`) |

- **Nhận xét:**
  - Ở cả `C = 0.02` lẫn `C = 0.05`, không nhóm nào bỏ đi mà điểm tăng; thứ tự đóng góp giống hệt nhau: **`tail` > `angvel` > `corr/eratio` > `jerk/acc_mag` > `spectral`**.
  - Bỏ thống kê đoạn cuối (`full_only`) làm điểm tụt mạnh nhất (`-0.055` đến `-0.058`, Macro F1 rơi về `0.435`), vì pha cử chỉ luôn nằm ở cuối chuỗi.
  - Bỏ `angvel` tụt nặng thứ hai (`-0.042` đến `-0.047`), cho thấy tốc độ xoay cổ tay là tín hiệu chính để tách các BFRB.
  - Bỏ chỉ 16 cột `corr` và `eratio` làm giảm `-0.013` đến `-0.015` trên cả 5 fold: do Logistic Regression chỉ tính tổng tuyến tính $w^T x + b$, không tự kết hợp chéo giữa hai trục được, nên các cột tương quan và tỷ trọng năng lượng trục giúp ích rõ rệt.

---

## 5. Kiểm tra lại `class_weight` và phân tích lỗi OOF

### 5.1. Kiểm tra `class_weight="balanced"` trên cấu hình tốt nhất (`all, quantile, C = 0.05`) — *thất bại*

| Cấu hình (`all, quantile, C = 0.05`) | CV val (5 fold) | OOF | Binary F1 | Macro F1 | Train | Quyết định |
|---|---:|---:|---:|---:|---:|---|
| **`class_weight="none"`** | **0.7451 ± 0.0033** | **0.7450** | **0.9661** | **0.5239** | 0.8551 | **Giữ** |
| `class_weight="balanced"` | 0.7435 ± 0.0036 | 0.7434 | 0.9638 | 0.5230 | 0.8457 | **Bỏ (`-0.0016`)** |

Kết quả tương tự lúc thử trên `StandardScaler`: `balanced` làm giảm điểm ở 4/5 fold và giảm Binary F1 (`0.9661 → 0.9638`).

### 5.2. Phân tích lỗi trên OOF

![Confusion Matrix OOF — Logistic Regression (all, quantile, C = 0.05)](./logistic_confusion.png)

#### Kết quả từng lớp BFRB trên OOF (`logistic_imu_final`: `all, quantile, C = 0.05`)

| Lớp BFRB | Precision | Recall | F1 | Số mẫu |
|---|---:|---:|---:|---:|
| `Forehead - scratch` (Trán - gãi) | 0.643 | 0.742 | 0.689 | 520 |
| `Forehead - pull hairline` (Trán - giật chân tóc) | 0.537 | 0.537 | 0.537 | 520 |
| `Eyelash - pull hair` (Lông mi - nhổ lông) | 0.512 | 0.535 | 0.523 | 520 |
| `Above ear - pull hair` (Trên tai - giật tóc) | 0.490 | 0.544 | 0.516 | 518 |
| `Neck - scratch` (Cổ - gãi) | 0.470 | 0.467 | 0.469 | 520 |
| `Neck - pinch skin` (Cổ - véo da) | 0.385 | 0.344 | 0.363 | 520 |
| `Cheek - pinch skin` (Má - véo da) | 0.372 | 0.348 | 0.360 | 517 |
| `Eyebrow - pull hair` (Lông mày - nhổ lông) | 0.361 | 0.286 | 0.319 | 518 |

#### Các cặp nhầm lẫn nhiều nhất (trên 4.153 mẫu BFRB)
- `Neck - pinch skin` → `Above ear - pull hair`: **110** lần (21%)
- `Eyebrow - pull hair` ↔ `Eyelash - pull hair`: **109** lần chiều đi (21%) và **82** lần chiều ngược lại (16%)
- `Neck - pinch skin` → `Neck - scratch`: **78** lần (15%)
- `Eyebrow - pull hair` → `Cheek - pinch skin`: **70** lần (14%)
- `Neck - pinch skin` → `Cheek - pinch skin`: **68** lần (13%)

#### Nhận xét
- **Tách BFRB và non-BFRB rất tốt (`Binary F1 = 0.9661`):** hai góc phần tư chéo giữa BFRB và non-BFRB trên ma trận gần như bằng `0.00–0.02`.
- **Lỗi tập trung ở việc phân biệt giữa 8 lớp BFRB (`Macro F1 = 0.524`):** các cử chỉ có nhịp gãi/giật rõ như `Trán - gãi` (`74%`) hay `Trên tai` (`54%`) được nhận diện tốt, còn 3 cử chỉ véo da / nhổ lông gần nhau về tư thế cổ tay (`Lông mày` `29%`, `Cổ - véo da` `34%`, `Má - véo da` `35%`) hay bị nhầm sang nhau.
- Với riêng cảm biến IMU, việc tách các vị trí sát nhau trên mặt và cổ là khó về mặt vật lý; ở giai đoạn sau, ghép thêm đặc trưng ToF và nhiệt độ (đo khoảng cách từ tay tới vùng mặt/cổ) kỳ vọng sẽ cải thiện trực tiếp nhóm lỗi này.

---

## 6. Kết quả cuối cùng và đánh giá Holdout

Cấu hình được khóa trước khi chấm holdout (`split == "test"`, 16 người, 1.528 chuỗi, dự đoán bằng trung bình xác suất của 5 mô hình fold):
- **Cấu hình chốt (`logistic_imu_final`):** `--feature-set all --preprocess quantile --C 0.05 --class-weight none --seed 42`
- Lý do chọn `all (C = 0.05)` thay vì `no_rot (C = 0.1)`: CV nhỉnh hơn nhẹ (`0.7451` vs `0.7450`), độ lệch chuẩn giữa 5 fold thấp hơn (`0.0033` vs `0.0037`), vùng đỉnh quanh `C = 0.03 – 0.05` phẳng và giữ đầy đủ 472 cột.

| Mốc thử nghiệm | Cấu hình | CV val (5 fold) | OOF Score | OOF Binary F1 | OOF Macro F1 | Holdout Score | Holdout Binary F1 | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mô hình nền | `all`, `standard`, `C = 1.0` | 0.7312 ± 0.0071 | 0.7312 | 0.9624 | 0.5000 | — | — | — |
| Sau chỉnh L2 | `all`, `standard`, `C = 0.1` | 0.7357 ± 0.0074 | 0.7359 | 0.9639 | 0.5079 | — | — | — |
| **Chốt cuối (`logistic_imu_final`)** | **`all`, `quantile`, `C = 0.05`** | **0.7454 ± 0.0033** | **0.7452** | **0.9661** | **0.5243** | **0.7913** | **0.9864** | **0.5961** |

- Trên tập holdout 16 người chưa từng thấy, mô hình đạt **0.7913** (`Binary F1 = 0.9864`, `Macro F1 = 0.5961`). *(Chênh lệch rất nhỏ giữa lượt quét CV `0.7451` và lượt chạy chốt `0.7454` chỉ do thứ tự cộng số thực đa luồng OpenBLAS của L-BFGS.)*
- Điểm holdout cao hơn OOF `+0.0461` do tập 16 người holdout nhìn chung dễ hơn trung bình 65 người dev và được hưởng lợi từ trung bình xác suất 5 mô hình fold; vì vậy khi so sánh với các mô hình khác vẫn lấy CV/OOF làm chính.
- Hai file xác suất `logistic_imu_final_<timestamp>_oof_probs.npy` và `_test_probs.npy` đã lưu đúng chuẩn, sẵn sàng ghép ensemble cùng các họ mô hình khác.

---

## 7. Lệnh chạy tái lập

```powershell
# 1. Mô hình nền (CV 5 fold)
python src/logistic/train.py --feature-set all --preprocess standard --C 1.0 --name base_std_c1

# 2. Cấu hình chốt cuối và chấm holdout 1 lần duy nhất
python src/logistic/train.py --feature-set all --preprocess quantile --C 0.05 --holdout --name logistic_imu_final

# 3. Vẽ Confusion Matrix OOF (tiếng Việt; thay <timestamp> bằng hậu tố file vừa sinh ở bước 2)
python src/cnn1d/plot_confusion.py outputs/logistic/logistic_imu_final_<timestamp>_oof.csv --vi
```
