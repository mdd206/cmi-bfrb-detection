# Báo cáo: Bảng đặc trưng IMU và Mô hình cây (Random Forest & Gradient Boosting)

## 1. Mục tiêu

- Xây dựng **bảng đặc trưng IMU cấp độ chuỗi** (`data/processed/imu_tabular.parquet`, mỗi `sequence_id` một dòng) phục vụ cho mô hình cây của Dũng và mô hình tuyến tính (Logistic) của Huy.
- Huấn luyện và tối ưu hai nhóm mô hình cây **Random Forest** (`RandomForestClassifier`) và **Gradient Boosting** (`HistGradientBoostingClassifier`) trên **cùng dữ liệu IMU** và cùng quy ước đánh giá với CNN1D (mốc CV 1 seed: **0,779**).

## 2. Quy ước đánh giá

- **Chia tập:** dùng đúng `folds/folds.csv` (`split == "train"`: 65 người, 5 fold theo `subject`; `split == "test"`: 16 người holdout).
- **Độ đo:** `src/metric.py` (`competition_score` = trung bình Binary F1 và Macro F1 9 lớp).
- **Không dùng các cột chỉ có ở tập train:** bỏ hoàn toàn `phase`, `behavior`, `orientation`, `sequence_type`.
- **Chỉ chọn đặc trưng và siêu tham số theo CV 5 fold.** Cấu hình cuối cùng của mỗi mô hình chỉ được chấm **holdout đúng 1 lần duy nhất**.
- **Định dạng đầu ra đồng bộ với CNN1D:** mỗi mô hình lưu `_oof.csv` (`sequence_id, fold, gesture, pred`), `_oof_probs.npy` (thứ tự lớp `sorted(dev["gesture"].unique())`) và `_test_probs.npy` trong `outputs/tree/`, tương thích trực tiếp với `src/cnn1d/plot_confusion.py` và `src/cnn1d/ensemble.py`.

## 3. Bảng đặc trưng IMU (Ngày 1–2)

- **Script tạo bảng:** `src/tree/build_features.py` (đọc từ `data/processed/train.parquet` sau khi chạy `python src/preprocess.py`).
- **Đầu ra:** `data/processed/imu_tabular.parquet` có **8.151 dòng × 473 cột**, với `sequence_id` duy nhất và `0 NaN`, `0 Inf`. Các đặc trưng liên tục dùng `float32`.
- **Thống nhất cho Huy (Logistic Regression):** đọc `data/processed/imu_tabular.parquet`, nối với `folds/folds.csv` theo `sequence_id`.

### Cấu trúc 5 nhóm đặc trưng trong bảng

1. **Siêu dữ liệu chuỗi (2 cột):** `seq_len` (độ dài chuỗi), `rot_missing` (cờ thiếu quaternion).
2. **Thống kê toàn chuỗi (`full_*`, 200 cột):** `mean, std, min, q25, q50, q75, max, iqr` cho toàn bộ 25 kênh IMU theo bước thời gian (`lin_acc_x/y/z/mag`, `grav_x/y/z`, `angvel_x/y/z/mag`, `acc_*`, `rot_*` và góc Euler).
3. **Thống kê đoạn cuối chuỗi (`tail32_*`, `tail16_*`, 190 cột):**
   - *Lý do:* trong dữ liệu train, 8.150/8.151 chuỗi kết thúc bằng một đoạn `Gesture` liền mạch, với độ dài trung vị 31 mẫu. Chuỗi còn lại chỉ có `Transition`. Cửa sổ `tail32` tập trung vào đoạn thực hiện cử chỉ, còn `tail16` tập trung vào phần cuối của đoạn đó. Code luôn lấy theo vị trí mẫu và có thể chạy khi thiếu nhãn `phase`.
4. **Chuyển dịch đầu–cuối (`delta_tail_head_*`, 14 cột):** hiệu trung bình giữa `tail32` và phần đầu chuỗi trước 32 bước cuối (đo sự thay đổi tư thế khi tay tiến tới vị trí mục tiêu).
5. **Động lực nhịp & tương quan đa trục trên `tail32` (34 cột):**
   - Tần suất đổi dấu quanh trung bình (`tail32_zcr_*`) cho `lin_acc_x/y/z` và `angvel_x/y/z` (đo nhịp rung/gãi qua lại).
   - Phổ tần số FFT (`tail32_fft_domfreq_*`, tỷ trọng năng lượng dải thấp/trung/cao `low/mid/high`) cho `angvel_mag`, `lin_acc_mag`, `acc_dyn_mag`.
   - Tỷ trọng năng lượng từng trục (`tail32_eratio_*`) và tương quan cặp trục (`tail32_corr_*`) cho `angvel`, `lin_acc`, `grav`.

### Ý nghĩa vật lý và kiểm tra tín hiệu IMU

#### Gia tốc kế và cách tách thành phần trọng lực

Helios xuất ba kênh gia tốc `acc_x/y/z` theo trục của thiết bị, đơn vị m/s², và quaternion `rot_w/x/y/z` biểu diễn tư thế 3D. Gia tốc kế đo lực riêng trên một đơn vị khối lượng. Khi đồng hồ nằm yên trên bàn, mặt bàn đỡ nó và cảm biến vẫn đọc một vectơ có độ lớn gần 9,81 m/s². Tài liệu BNO08X phân biệt đầu ra gia tốc kế còn thành phần này và đầu ra gia tốc tuyến tính đã tách nó. Mô tả cột của CMI dùng tên *linear acceleration*, nên cần kiểm tra chính giá trị trong CSV trước khi chọn công thức. [Mô tả dữ liệu CMI](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data) · [Datasheet BNO08X, mục 2.1.1](https://www.ceva-ip.com/wp-content/uploads/BNO080_085-Datasheet.pdf#page=30)

Gọi `R(q)` là phép quay từ hệ trục đồng hồ sang hệ quy chiếu có trục đứng hướng lên. Phản ứng đo được khi đứng yên trong hệ quy chiếu đó có vectơ `b_W = (0, 0, 9.81)` m/s². Code dùng phép quay nghịch đảo để biểu diễn vectơ này trên các trục đồng hồ, `b_S = R(q)ᵀ b_W`, rồi tính `lin_acc = acc − b_S`. Ví dụ, khi đồng hồ được giữ yên ở tư thế lệch 90° quanh trục x, vectơ `(0, 0, 9.81)` được biểu diễn thành `(0, 9.81, 0)` trên đồng hồ. Thành phần nổi trội chuyển sang trục y, còn `lin_acc` lý tưởng vẫn bằng 0. Cột `grav_x/y/z` dùng cùng phép chiếu với vectơ đơn vị để mô tả độ nghiêng. Quay quanh phương đứng giữ vectơ này như cũ. [Code xử lý IMU](../../src/features_imu.py) · [Phép quay nghịch đảo trong SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.apply.html)

**Kiểm tra trên dữ liệu gốc.** Chọn các hàng có đủ gia tốc và quaternion hợp lệ trong `data/raw/train.csv`, trước khi chuẩn hóa tay trái. So trung vị độ lớn gia tốc gốc với trung vị độ lớn phần dư khi trừ vectơ 9,81 đã quay. Nhãn `Hand at target location` dùng để chọn đoạn tay giữ ở vị trí đích cho phép kiểm tra.

| Đoạn ghi | Số mẫu hợp lệ | Gia tốc gốc (m/s²) | Phần dư dùng phép quay nghịch đảo (m/s²) | Phần dư dùng phép quay thuận (m/s²) |
|---|---:|---:|---:|---:|
| Tay giữ tại vị trí đích | 94.576 | 9,92 | **0,33** | 8,45 |
| Thực hiện cử chỉ | 254.179 | 9,94 | **0,97** | 8,79 |

Ở đoạn tay giữ tại đích, đổi dấu vectơ cần trừ làm phần dư tăng lên 19,72 m/s². Kết quả ủng hộ việc coi `acc_*` trong tập này còn thành phần do trọng lực và chọn phép quay nghịch đảo với dấu hiện tại. Phần dư cũng chịu ảnh hưởng của nhiễu, lệch chuẩn và sai số tư thế. Ví dụ, khi đồng hồ đứng yên, sai số nghiêng 5° tạo chênh lệch giữa hai vectơ độ dài 9,81 m/s² bằng `2 × 9,81 × sin(2,5°)`, tức khoảng 0,85 m/s².

#### Tư thế, quay tương đối và chuẩn hóa tay đeo

- **Quaternion và góc Euler.** Code chuẩn hóa quaternion về độ dài 1 và đổi thứ tự từ `(w, x, y, z)` sang `(x, y, z, w)` khi gọi SciPy. Hai vectơ `q` và `−q` biểu diễn cùng một tư thế. Trong 563.152 cặp mẫu liên tiếp có quaternion hợp lệ, 13.644 cặp có tích vô hướng âm. Lấy hiệu trực tiếp từng thành phần có thể tạo bước nhảy khi biểu diễn đổi dấu. Các cột `rot_roll/pitch/yaw` biểu diễn cùng tư thế bằng góc Euler ZYX, đơn vị rad. Roll và yaw có điểm quấn ở ±π, còn gần pitch ±π/2 thì roll và yaw mất tính xác định riêng. Tư thế tuyệt đối còn phụ thuộc hướng của người đeo và cách đeo đồng hồ, nên diễn giải kết quả theo hệ trục của thiết bị. [Quaternion trong SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html) · [Góc Euler trong SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_euler.html)
- **Quay giữa hai mẫu.** `angvel_x/y/z` là vectơ quay suy ra từ `R(q_trước)ᵀ R(q_sau)`, biểu diễn trục quay trong hệ đồng hồ ở mẫu trước. Độ dài `angvel_mag` là góc quay ngắn nhất giữa hai tư thế. `rot_ang_vel` tính cùng độ lớn trên các cặp quaternion hợp lệ bằng `2 arccos(|q_trước · q_sau|)`. Với pipeline này, tên `angvel` biểu thị gia số góc tính bằng rad mỗi bước. Muốn ước lượng tốc độ góc trung bình bằng rad/s cần chia cho khoảng thời gian giữa hai mẫu. Mẫu đầu chuỗi có gia số bằng 0 theo quy ước. [Code xử lý IMU](../../src/features_imu.py) · [Vectơ quay trong SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_rotvec.html)
- **Chuẩn hóa tay trái.** Code phản xạ qua mặt phẳng YZ, với ma trận `M = diag(−1, 1, 1)`. Gia tốc đổi theo `acc' = M acc`, còn tư thế đổi theo `R' = M R M`, tương đương quaternion `(w, x, −y, −z)`. Phép phản xạ giữ độ lớn gia tốc và góc quay, đồng thời đổi các hướng cần thiết theo quy ước tay đeo. Việc gán trục cho các chuyển động giải phẫu như sấp/ngửa cẳng tay cần biết cách gắn đồng hồ trên cổ tay. [Code làm sạch IMU](../../src/preprocess.py)
- **Định hướng bị thiếu.** CSV train có 3.692 hàng thiếu quaternion, thuộc 50 chuỗi thiếu định hướng toàn bộ. Code điền quaternion để phép tính luôn có đầu vào, đồng thời đặt `lin_acc`, `grav` và `angvel` về 0 tại các hàng bị thiếu. Giá trị 0 ở các hàng đó là quy ước điền khuyết. Trong bảng cho RF/GB, `rot_missing` đánh dấu chuỗi có ít nhất một mẫu thiếu. Góc Euler và `rot_ang_vel` vẫn được tính từ quaternion đã điền. [Code làm sạch IMU](../../src/preprocess.py) · [Code xử lý IMU](../../src/features_imu.py) · [Code tạo bảng IMU](../../src/tree/build_features.py)

#### Dao động và giới hạn khi đọc các đặc trưng

| Nhóm | Cách đọc trong báo cáo |
|---|---|
| `acc_mag`, `lin_acc_mag` | Đều là độ lớn vectơ gia tốc, đơn vị m/s². `acc_mag` giữ thành phần do trọng lực. `lin_acc_mag` lấy độ lớn sau khi trừ vectơ nền. Độ lớn vẫn như cũ khi chỉ đổi hệ trục trực chuẩn. |
| `acc_pitch`, `acc_roll` | Góc nghiêng biểu kiến tính từ tỷ lệ giữa các thành phần gia tốc. Phương trọng lực chi phối khi tay giữ yên hoặc chuyển động chậm. Lúc tay tăng tốc, gia tốc chuyển động làm lệch ước lượng nghiêng. |
| `acc_jerk` | Độ lớn sai phân gia tốc của hai mẫu liên tiếp, đơn vị m/s². Jerk vật lý là đạo hàm theo thời gian, đơn vị m/s³. Tính jerk theo nghĩa đó cần khoảng lấy mẫu và quy các vectơ gia tốc về cùng hệ trục. |
| `acc_mag_roll_*_5`, `acc_dyn_mag` | Trung bình và độ lệch chuẩn trong cửa sổ 5 mẫu phản ánh mức biến động cục bộ. `acc_dyn_mag` là độ lớn phần lệch khỏi nền trượt 11 mẫu, nên nhạy với biến động nhanh và cả sự đổi hướng của trọng lực trong hệ đồng hồ. Các cửa sổ lấy đối xứng quanh mẫu, phù hợp với bài toán phân loại sau khi đã thu cả chuỗi. |
| FFT và tỷ lệ đổi dấu | FFT trên tối đa 32 mẫu cuối trừ trung bình trước khi tính `abs(FFT)²`. Tần số đỉnh tính bằng **chu kỳ/mẫu** vì code gọi `rfftfreq(n)` với khoảng mẫu mặc định bằng 1. Tỷ trọng thấp/trung/cao là tỷ trọng bình phương hệ số theo ba nhóm bin. Tỷ lệ đổi dấu đếm tỷ lệ cặp mẫu liền kề nằm khác phía so với trung bình. Hai đặc trưng mô tả nhịp dao động ở độ phân giải của cửa sổ này. |
| Tỷ trọng theo trục và tương quan | Tỷ trọng theo trục dùng bình phương trung bình của tín hiệu từng trục chia tổng của ba trục. Nó mô tả trục có biên độ nổi trội. Tương quan mô tả các thành phần đồng biến hoặc nghịch biến, phụ thuộc vào hệ trục đồng hồ. |

CSV cung cấp `sequence_counter` để sắp thứ tự mẫu. Bộ đếm tăng từng đơn vị trong chuỗi train, nhưng code không có khoảng thời gian giữa các mẫu bằng giây. Chỉ quy đổi phổ sang Hz khi biết tốc độ lấy mẫu thực tế và có cơ sở coi các mẫu cách đều. [Code xử lý IMU](../../src/features_imu.py) · [Code tạo bảng IMU](../../src/tree/build_features.py) · [Đơn vị tần số của NumPy](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html)

## 4. Thử nghiệm Ablation Đặc trưng trên CV 5 fold

Mỗi dòng dưới đây thay đổi nhóm đặc trưng trên cùng bộ siêu tham số nền (seed 42):
- **RF nền:** `n_estimators=250, min_samples_leaf=2, max_features="sqrt", class_weight=None`.
- **GB nền:** `max_iter=150, lr=0.08, max_leaf_nodes=15, min_samples_leaf=20, l2=1.0, max_bins=127, max_features=0.25`.

### 4.1. Ablation trên Random Forest

| Bộ đặc trưng | Số cột | CV val | OOF | Binary F1 | Macro F1 | Train | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| `all` (đầy đủ) | 472 | 0,7181 ± 0,0128 | 0,7182 | 0,9486 | 0,4878 | 1,0000 | Nền đầy đủ |
| `no_rot` (bỏ `rot_w/x/y/z`) | 424 | 0,7221 ± 0,0092 | 0,7222 | 0,9502 | 0,4941 | 1,0000 | Tăng +0,0040 |
| `no_rot_euler` (bỏ `rot` + Euler) | 376 | 0,7180 ± 0,0093 | 0,7183 | 0,9480 | 0,4885 | 1,0000 | Tương đương `all` |
| `full_only` (bỏ đoạn cuối `tail`) | 170 | 0,6897 ± 0,0130 | 0,6895 | 0,9391 | 0,4400 | 0,9999 | **Tụt -0,0283** |
| `no_angvel` (bỏ `angvel_*`) | 286 | 0,6918 ± 0,0070 | 0,6919 | 0,9391 | 0,4447 | 0,9999 | **Tụt -0,0262** |
| `no_jerk_acc` (bỏ `acc_jerk/mag/...`) | 275 | 0,7187 ± 0,0037 | 0,7186 | 0,9471 | 0,4902 | 1,0000 | Không giảm, ít nhiễu hơn |
| `no_spectral` (bỏ FFT/ZCR) | 358 | 0,7211 ± 0,0094 | 0,7211 | 0,9483 | 0,4938 | 1,0000 | Nhích nhẹ (+0,0031 so với `no_rot_euler`) |
| `no_corr` (bỏ corr/eratio) | 360 | 0,7199 ± 0,0070 | 0,7201 | 0,9481 | 0,4921 | 0,9999 | Chênh nhỏ (+0,0019) |
| **`cnn_like_11`** (`lin_acc, grav, angvel, rot_missing, seq_len`) | **241** | **0,7241 ± 0,0113** | **0,7242** | 0,9492 | **0,4992** | 0,9985 | **Tốt nhất cho RF (+0,0060)** |

### 4.2. Ablation trên HistGradientBoosting

| Bộ đặc trưng | Số cột | CV val | OOF | Binary F1 | Macro F1 | Train | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| **`all`** (đầy đủ) | **472** | **0,7618 ± 0,0121** | **0,7621** | **0,9659** | **0,5583** | 1,0000 | **Tốt nhất cho GB** |
| `no_rot` (bỏ `rot_w/x/y/z`) | 440 | 0,7584 ± 0,0082 | 0,7586 | 0,9651 | 0,5521 | 1,0000 | Giảm -0,0034 |
| `no_rot_euler` (bỏ `rot` + Euler) | 376 | 0,7587 ± 0,0055 | 0,7588 | 0,9666 | 0,5510 | 1,0000 | Ổn định (std 0,0055), thấp hơn `all` -0,0031 |
| `full_only` (bỏ đoạn cuối `tail`) | 170 | 0,7158 ± 0,0082 | 0,7163 | 0,9558 | 0,4767 | 1,0000 | **Tụt mạnh -0,0460** |
| `no_angvel` (bỏ `angvel_*`) | 286 | 0,7311 ± 0,0149 | 0,7315 | 0,9588 | 0,5041 | 1,0000 | **Tụt mạnh -0,0307** |
| `no_jerk_acc` (bỏ `acc_jerk/mag/...`) | 275 | 0,7610 ± 0,0071 | 0,7613 | 0,9659 | 0,5567 | 1,0000 | Gần tương đương `all` |
| `cnn_like_11` | 241 | 0,7564 ± 0,0090 | 0,7565 | 0,9644 | 0,5485 | 0,9976 | Kém `all` -0,0054 |

### Rút ra từ kiểm chứng giả thuyết (so với CNN1D)

1. **Đặc trưng đoạn cuối và đại lượng động học có ích cho cả hai mô hình.** So `full_only` với `no_rot_euler` để cả hai cấu hình cùng bỏ quaternion gốc và Euler. Khi dùng thêm các nhóm `tail32`, `tail16`, `delta` và đặc trưng động học ở đoạn cuối, CV tăng **0,0283 với RF** và **0,0429 với GB**. Đây là mức tăng của cả nhóm.
2. **Góc quay giữa hai mẫu giúp phân loại cử chỉ.** So `no_angvel` với `no_rot_euler`, hai cấu hình cùng bỏ quaternion gốc và Euler. Khi bỏ thêm các đặc trưng `angvel`, CV giảm **0,0262 với RF** và **0,0276 với GB**. Kết quả phù hợp với việc các cử chỉ có tư thế cổ tay giống nhau vẫn có thể khác về trục hoặc mức quay trong quá trình thực hiện.
3. **Bỏ `rot` có tác dụng ngược nhau giữa RF và GB:**
   - Với **RF**, mỗi nút chỉ chọn ngẫu nhiên $\sqrt{p}$ cột, nên bỏ các cột dư thừa (`rot`, `acc` gốc) giúp tăng CV từ 0,7181 lên **0,7241** (`cnn_like_11`).
   - Với **GB**, cây chọn điểm chia tham lam nên ít bị loãng bởi cột dư và vẫn trích xuất thêm một chút thông tin từ `rot`/Euler (0,7618 so với 0,7587; tuy nhiên mức chênh +0,003 nằm gần biên nhiễu).
4. **Nhóm sai phân và độ lớn gia tốc cần được tách nhỏ để đánh giá riêng.** So `no_jerk_acc` với `no_rot_euler`, khi bỏ nhóm này CV nhích 0,0007 với RF và 0,0023 với GB ở seed 42. Các mức chênh này nhỏ và phép thử thay đổi nhiều cột cùng lúc.

## 5. Tinh chỉnh siêu tham số trên CV (ghi nhận cả các lần thất bại)

### 5.1. Random Forest (trên bộ `cnn_like_11`)

| Cấu hình thử | CV val | OOF | Binary F1 | Macro F1 | Quyết định |
|---|---:|---:|---:|---:|---|
| Nền (`trees=250, leaf=2, max_feat=sqrt, cw=none`) | **0,7241 ± 0,0113** | **0,7242** | 0,9492 | **0,4992** | **Giữ làm nền** |
| `min_samples_leaf=1` — *thất bại* | 0,7193 ± 0,0090 | 0,7196 | 0,9498 | 0,4895 | Bỏ (overfit lá đơn) |
| `min_samples_leaf=4` — *thất bại* | 0,7180 ± 0,0135 | 0,7183 | 0,9454 | 0,4912 | Bỏ (cắt bớt chi tiết BFRB) |
| `max_features=0.2` — *thất bại* | 0,7181 ± 0,0089 | 0,7184 | 0,9480 | 0,4888 | Bỏ (cây tương quan cao hơn) |
| `max_features=0.3` — *thất bại* | 0,7175 ± 0,0105 | 0,7178 | 0,9460 | 0,4897 | Bỏ |
| `class_weight="balanced"` — *thất bại* | 0,7126 ± 0,0077 | 0,7131 | 0,9429 | 0,4833 | Bỏ (-0,0115; đẩy quá mạnh các lớp non-BFRB hiếm) |
| `max_depth=20` — *thất bại* | 0,7204 ± 0,0096 | 0,7208 | 0,9482 | 0,4934 | Bỏ |
| `trees=500, leaf=1` | 0,7232 ± 0,0118 | 0,7235 | 0,9498 | 0,4973 | Gần nền; chốt tăng `trees=500` kèm `leaf=2` |

### 5.2. HistGradientBoosting (trên bộ `all`)

| Cấu hình thử | CV val | OOF | Binary F1 | Macro F1 | Quyết định |
|---|---:|---:|---:|---:|---|
| Nền (`iter=150, lr=0.08, leaves=15, leaf=20, l2=1.0, col=0.25`) | 0,7618 ± 0,0121 | 0,7621 | 0,9659 | 0,5583 | Nền tốt |
| `max_leaf_nodes=31` — *thất bại* | 0,7562 ± 0,0075 | 0,7567 | 0,9645 | 0,5489 | Bỏ (-0,0056; cây phức tạp hơn dễ overfit 65 người) |
| `max_features=0.5` — *thất bại* | 0,7578 ± 0,0076 | 0,7585 | 0,9638 | 0,5531 | Bỏ (-0,0040; lấy mẫu cột mạnh `0.25` tốt hơn) |
| `l2=5.0` — *thất bại* | 0,7604 ± 0,0080 | 0,7607 | 0,9662 | 0,5552 | Bỏ (không vượt nền) |
| `l2=10.0` — *thất bại* | 0,7601 ± 0,0102 | 0,7602 | 0,9661 | 0,5542 | Bỏ |
| `min_samples_leaf=40` — *thất bại* | 0,7598 ± 0,0066 | 0,7601 | 0,9664 | 0,5539 | Bỏ |
| `class_weight="balanced"` | 0,7630 ± 0,0103 | 0,7633 | **0,9680** | 0,5585 | Tốt (+0,0012), nhưng chạy chậm hơn |
| **`max_iter=250, lr=0.05`** | **0,7628 ± 0,0080** | **0,7632** | 0,9655 | **0,5610** | **Chốt (Macro F1 cao nhất, std thấp nhất 0,0080)** |

## 6. Kết quả cuối cùng và Đánh giá Holdout (chấm 1 lần duy nhất)

Cấu hình cuối được chốt trước khi chấm holdout (`split == "test"`, 16 người, lấy trung bình xác suất 5 mô hình fold):

| Mô hình | Đặc trưng | CV val (5 fold) | OOF Score | OOF Binary F1 | OOF Macro F1 | Holdout Score | Holdout Binary F1 | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** (`rf_imu_final`) | `cnn_like_11` (241) | 0,7221 ± 0,0107 | 0,7223 | 0,9493 | 0,4952 | 0,7641 | 0,9701 | 0,5582 |
| **HistGradientBoosting** (`gb_imu_final`) | `all` (472) | **0,7628 ± 0,0080** | **0,7632** | **0,9655** | **0,5610** | **0,8141** | **0,9876** | **0,6407** |
| Ghép 50/50 RF + GB (`ensemble.py`) | — | — | 0,7616 | 0,9649 | 0,5584 | 0,8171 | 0,9875 | 0,6466 |
| *Mốc tham chiếu: CNN1D (1 seed)* | *11 kênh chuỗi* | *0,779* | — | *0,973* | *0,586* | *0,813–0,826* | *0,99* | *0,63–0,66* |

- **Nhận xét về Holdout cao hơn CV (~+0,04 đến +0,05):** đồng nhất với phát hiện ở báo cáo CNN1D (`reports/cnn1d/report_imu.md`) — 16 người holdout dễ hơn trung bình 65 người dev, cộng thêm lợi thế trung bình 5 mô hình fold. Vì vậy **điểm chính để so sánh mô hình là CV/OOF: RF ~0,722 và GB ~0,763**.
- **So sánh RF vs GB vs CNN1D:**
  - **Gradient Boosting vượt trội Random Forest (+0,041 OOF, +0,066 Macro F1)** vì các cây tuần tự sửa sai tốt hơn trên ranh giới tinh vi giữa 8 lớp BFRB.
  - **GB (`0,763` OOF, `0,814` Holdout)** chỉ kém **CNN1D 1 seed (`0,779` CV)** khoảng **0,016** dù chỉ dùng bảng đặc trưng phẳng — rất giàu tiềm năng để ensemble kết hợp cùng CNN1D và RNN ở bước sau.

## 7. Phân tích lỗi (Confusion Matrix)

Hai ma trận nhầm lẫn OOF được lưu tại `reports/tree/rf_confusion.png` và `reports/tree/gb_confusion.png`:

- **Binary F1 đã rất cao (`0,966` ở GB):** mô hình tách BFRB khỏi non-BFRB gần như triệt để.
- **Điểm nghẽn nằm ở phân biệt 8 lớp BFRB với nhau (Macro F1 = `0,561` ở GB):**
  - Tốt nhất: `Forehead - scratch` (**74,0%**), `Forehead - pull hairline` (**59,8%**), `Eyelash - pull hair` (**56,5%**), `Above ear - pull hair` (**54,8%**).
  - Khó nhất: `Eyebrow - pull hair` (**36,3%**, nhầm nhiều sang `Eyelash - pull hair` 98 lần và `Forehead - pull hairline` 63 lần), `Cheek - pinch skin` (**40,6%**), `Neck - pinch skin` (**43,1%**, nhầm sang `Above ear - pull hair` 78 lần và `Neck - scratch` 66 lần).
- **Hướng cải thiện cho giai đoạn kế tiếp:** ghép thêm bảng đặc trưng ToF/nhiệt độ của Huy (đo khoảng cách tay tới vùng mặt/cổ/lông mày) và kết hợp xác suất OOF của GB với CNN1D/RNN.

## 8. Lệnh chạy tái lập kết quả

```powershell
# 1. Tiền xử lý bước thời gian
python src/preprocess.py

# 2. Tạo bảng đặc trưng IMU (1 dòng / sequence_id)
python src/tree/build_features.py

# 3. Huấn luyện & đánh giá Random Forest (chốt)
python src/tree/train.py --model rf --feature-set cnn_like_11 --n-estimators 500 --min-samples-leaf 2 --max-features sqrt --class-weight none --seed 42 --holdout --name rf_imu_final

# 4. Huấn luyện & đánh giá HistGradientBoosting (chốt)
python src/tree/train.py --model gb --feature-set all --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --class-weight none --seed 42 --holdout --name gb_imu_final
```

## 9. Bổ sung ToF và THM cho RF và GB

### 9.1. Mục tiêu

Đo mức cải thiện của Random Forest (RF) và HistGradientBoosting (GB) khi thêm cảm biến khoảng cách ToF và cảm biến nhiệt THM vào đầu vào IMU.

### 9.2. Cách đánh giá

- **Mỗi lần chỉ thay đổi đầu vào.** Với từng mô hình, giữ nguyên siêu tham số ở mục 6 và chạy cả hai cấu hình với seed 42 trên scikit-learn 1.9.0.
- **Chọn theo CV 5 fold theo người.** Điểm CV là trung bình điểm validation của 5 fold. Điểm OOF được tính trên dự đoán ngoài fold của cả 6.623 chuỗi trong tập phát triển. Cả hai dùng `competition_score`. Thử nghiệm này tắt chấm holdout. [Fold](../../folds/folds.csv) · [Metric](../../src/metric.py)

### 9.3. Mô hình nền

| Mô hình | Bộ đặc trưng IMU | Số đặc trưng | Cấu hình chính |
|---|---|---:|---|
| RF | `cnn_like_11` | 241 | 500 cây, tối thiểu 2 mẫu mỗi lá, `max_features=sqrt` |
| GB | `all` | 472 | 250 vòng, learning rate 0,05, tối đa 15 lá, tối thiểu 20 mẫu mỗi lá |

### 9.4. Quá trình tối ưu

#### Bước 1. Thêm ToF và THM

**Quan sát**

GB chỉ dùng IMU đạt Binary F1 0,9655, trong khi Macro F1 là 0,5610. Trong 520 chuỗi véo cổ, 66 chuỗi bị dự đoán thành gãi cổ. Ở chiều ngược lại, 70 trong 520 chuỗi gãi cổ bị dự đoán thành véo cổ.

**Giả thuyết**

Khoảng cách ToF và thay đổi nhiệt độ so với đầu chuỗi có thể bổ sung thông tin về vùng tay tiếp cận, giúp giảm nhầm lẫn giữa một số cử chỉ BFRB có chuyển động cổ tay giống nhau.

**Thử**

Dùng `--with-tof` để ghép bảng IMU với bảng ToF/THM của Huy theo `sequence_id`. Hai bảng khớp đủ 8.151 chuỗi, mỗi chuỗi một dòng. Bảng ToF/THM có 487 đặc trưng, gồm thống kê trên toàn chuỗi và 32 bước cuối, chênh lệch đầu–cuối và tỷ lệ bước cảm biến bị lỗi. Sau khi ghép, RF dùng 728 đặc trưng và GB dùng 959. [Script tạo bảng ToF/THM](../../src/tof/build_features.py) · [Script huấn luyện](../../src/tree/train.py)

**Kết quả**

| Fold | RF chỉ IMU | RF thêm ToF/THM | GB chỉ IMU | GB thêm ToF/THM |
|---|---:|---:|---:|---:|
| 0 | 0,7119 | 0,7998 | 0,7525 | 0,8281 |
| 1 | 0,7332 | 0,8035 | 0,7700 | 0,8390 |
| 2 | 0,7266 | 0,7692 | 0,7664 | 0,8247 |
| 3 | 0,7292 | 0,7751 | 0,7560 | 0,8214 |
| 4 | 0,7095 | 0,7481 | 0,7690 | 0,7918 |

**Rút ra**

Cả hai mô hình cải thiện trên 5/5 fold. Với GB, recall của véo má tăng từ 40,6% lên 58,0% và gãi cổ tăng từ 50,2% lên 67,9%. Hai cử chỉ véo cổ và gãi cổ vẫn hay bị nhầm với nhau. Số lỗi giữa hai lớp này ở GB tăng từ 136 lên 175. Với RF, recall của gãi cổ tăng từ 35,4% lên 57,9%, còn nhổ lông mi giảm từ 56,5% xuống 49,8%.

### 9.5. Kết quả cuối

| Mô hình | Đầu vào | Số đặc trưng | CV (trung bình ± độ lệch chuẩn) | OOF | Binary F1 (OOF) | Macro F1 (OOF) |
|---|---|---:|---:|---:|---:|---:|
| RF | IMU | 241 | 0,7221 ± 0,0107 | 0,7223 | 0,9493 | 0,4952 |
| RF | IMU + ToF + THM | 728 | 0,7791 ± 0,0229 | 0,7794 | 0,9581 | 0,6007 |
| GB | IMU | 472 | 0,7628 ± 0,0080 | 0,7632 | 0,9655 | 0,5610 |
| GB | IMU + ToF + THM | 959 | **0,8210 ± 0,0176** | **0,8213** | **0,9733** | **0,6694** |

### 9.6. Kết luận

- **Giữ ToF/THM cho cả hai mô hình.** Tính trước khi làm tròn, RF tăng 0,0570 CV và 0,0572 OOF. GB tăng 0,0582 CV và 0,0581 OOF. Phần lớn mức tăng đến từ Macro F1, tăng 0,1055 với RF và 0,1084 với GB.
- **Cấu hình tốt nhất là GB với IMU + ToF + THM.** Kết quả đo tác động của hai nhóm đặc trưng bổ sung khi dùng cùng nhau, trên seed 42.

### 9.7. Lệnh tái lập

```powershell
python src/preprocess.py
python src/tree/build_features.py
python src/tof/build_features.py

python src/tree/train.py --model rf --feature-set cnn_like_11 --n-estimators 500 --min-samples-leaf 2 --max-features sqrt --seed 42 --name rf_imu_ref_s42
python src/tree/train.py --model rf --feature-set cnn_like_11 --with-tof --n-estimators 500 --min-samples-leaf 2 --max-features sqrt --seed 42 --name rf_imu_tof_thm_s42
python src/tree/train.py --model gb --feature-set all --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --seed 42 --name gb_imu_ref_s42
python src/tree/train.py --model gb --feature-set all --with-tof --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --seed 42 --name gb_imu_tof_thm_s42
```

Mỗi lệnh lưu kết quả 5 fold vào `*_summary.csv`, dự đoán vào `*_oof.csv` và xác suất vào `*_oof_probs.npy` trong `outputs/tree/`. Thứ tự cột xác suất là thứ tự tên lớp đã sắp xếp trong tập phát triển.

Trong môi trường Windows dùng cho lần đánh giá này, joblib báo lỗi quyền khi tạo pool. RF chạy với `LOKY_MAX_CPU_COUNT=1`. Các fold của GB được chạy song song, mỗi lần fit dùng `OMP_NUM_THREADS=1` với cùng cấu hình mô hình và cùng dữ liệu từng fold.
