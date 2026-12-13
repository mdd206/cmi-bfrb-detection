# Mô hình cây nhận diện cử chỉ từ IMU, ToF và nhiệt độ

**Kết quả chính.** Trong lần huấn luyện lại với scikit-learn 1.7.2, HistGradientBoosting (GB) đạt OOF **0,8263** khi tự chọn mô hình theo tình trạng cảm biến, so với **0,8232** nếu luôn dùng cả IMU, ToF và nhiệt độ. Trên 6.623 chuỗi của 65 người, chỉ 96 chuỗi của một người cần chuyển sang IMU. Mục 10 kiểm tra thêm bằng cách giả lập mất cảm biến trên cả 65 người và tách riêng kết quả từ các lần chạy cũ.

## 1. Mục tiêu

- Xây dựng **bảng đặc trưng IMU cấp độ chuỗi** (`data/processed/imu_tabular.parquet`, mỗi `sequence_id` một dòng) phục vụ cho mô hình cây của Dũng và mô hình tuyến tính (Logistic) của Huy.
- Huấn luyện và tối ưu hai nhóm mô hình cây **Random Forest** (`RandomForestClassifier`) và **Gradient Boosting** (`HistGradientBoostingClassifier`) trên **cùng dữ liệu IMU** và cùng quy ước đánh giá với CNN1D (CV trung bình của các lần chạy riêng lẻ với 5 seed: **0,779**).

## 2. Quy ước đánh giá

- **Chia tập:** dùng đúng `folds/folds.csv` (`split == "train"`: 65 người, 5 fold theo `subject`; `split == "test"`: 16 người holdout).
- **Độ đo:** `src/metric.py` (`competition_score` = trung bình Binary F1 và Macro F1 9 lớp).
- **Không dùng các cột chỉ có ở tập train:** bỏ hoàn toàn `phase`, `behavior`, `orientation`, `sequence_type`.
- **Chỉ chọn đặc trưng và siêu tham số theo CV 5 fold.** Cấu hình cuối cùng của mỗi mô hình chỉ được chấm **holdout đúng 1 lần duy nhất**.
- **Định dạng đầu ra đồng bộ với CNN1D:** mỗi mô hình lưu `_oof.csv` (`sequence_id, fold, gesture, pred`), `_oof_probs.npy` (thứ tự lớp `sorted(dev["gesture"].unique())`) và, nếu bật `--holdout`, `_test_probs.npy` trong `outputs/tree/`, tương thích trực tiếp với `src/cnn1d/plot_confusion.py` và `src/cnn1d/ensemble.py`.

## 3. Bảng đặc trưng IMU (Ngày 1–2)

- **Script tạo bảng:** `src/tree/build_features.py` (đọc từ `data/processed/train.parquet` sau khi chạy `python src/preprocess.py`).
- **Đầu ra:** `data/processed/imu_tabular.parquet` có **8.151 dòng × 473 cột**, với `sequence_id` duy nhất và `0 NaN`, `0 Inf`. Các đặc trưng liên tục dùng `float32`.
- **Thống nhất cho Huy (Logistic Regression):** đọc `data/processed/imu_tabular.parquet`, nối với `folds/folds.csv` theo `sequence_id`.

### Cấu trúc 5 nhóm đặc trưng trong bảng

1. **Siêu dữ liệu chuỗi (2 cột):** `seq_len` (độ dài chuỗi), `rot_missing` (cờ thiếu quaternion).
2. **Thống kê toàn chuỗi (`full_*`, 232 cột):** `mean, std, min, q25, q50, q75, max, iqr` cho toàn bộ 29 kênh IMU theo bước thời gian (`lin_acc_x/y/z/mag`, `grav_x/y/z`, `angvel_x/y/z/mag`, `acc_*`, `rot_*` và góc Euler).
3. **Thống kê đoạn cuối chuỗi (`tail32_*`, `tail16_*`, 190 cột):**
   - *Lý do:* trong dữ liệu train, 8.150/8.151 chuỗi kết thúc bằng một đoạn `Gesture` liền mạch, với độ dài trung vị 31 mẫu. Chuỗi còn lại chỉ có `Transition`. Cửa sổ `tail32` tập trung vào đoạn thực hiện cử chỉ, còn `tail16` tập trung vào phần cuối của đoạn đó. Code luôn lấy theo vị trí mẫu và có thể chạy khi thiếu nhãn `phase`.
4. **Chuyển dịch đầu–cuối (`delta_tail_head_*`, 14 cột):** hiệu trung bình giữa `tail32` và phần đầu chuỗi trước 32 bước cuối (đo sự thay đổi tư thế khi tay tiến tới vị trí mục tiêu).
5. **Động lực nhịp & tương quan đa trục trên `tail32` (34 cột):**
   - Tần suất đổi dấu quanh trung bình (`tail32_zcr_*`) cho `lin_acc_x/y/z` và `angvel_x/y/z` (đo nhịp rung/gãi qua lại).
   - Phổ tần số FFT (`tail32_fft_domfreq_*`, tỷ trọng năng lượng dải thấp/trung/cao `low/mid/high`) cho `angvel_mag`, `lin_acc_mag`, `acc_dyn_mag`.
   - Tỷ trọng năng lượng từng trục (`tail32_eratio_*`) cho `angvel` và `lin_acc` (6 cột). Tương quan (`tail32_corr_*`) giữa từng cặp trục của `angvel`, `lin_acc`, `grav` và giữa hai độ lớn `angvel_mag`, `lin_acc_mag` (10 cột).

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
| Tỷ trọng theo trục và tương quan | Tỷ trọng theo trục dùng trung bình bình phương của tín hiệu từng trục chia tổng của ba trục. Nó mô tả trục có biên độ nổi trội. Tương quan mô tả các thành phần đồng biến hoặc nghịch biến, phụ thuộc vào hệ trục đồng hồ. |

CSV cung cấp `sequence_counter` để sắp thứ tự mẫu. Bộ đếm tăng từng đơn vị trong chuỗi train, nhưng code không có khoảng thời gian giữa các mẫu bằng giây. Chỉ quy đổi phổ sang Hz khi biết tốc độ lấy mẫu thực tế và có cơ sở coi các mẫu cách đều. [Code xử lý IMU](../../src/features_imu.py) · [Code tạo bảng IMU](../../src/tree/build_features.py) · [Đơn vị tần số của NumPy](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html)

## 4. Thử nghiệm Ablation Đặc trưng trên CV 5 fold

Các cấu hình dùng cùng 5 fold và seed 42. Các hàng `no_jerk_acc` và RF `no_rot` được chạy lại với scikit-learn 1.7.2. Bản cũ ghi RF `no_rot` có 424 cột, CV 0,7221. Code chỉ bỏ 4 × 8 thống kê quaternion gốc, còn 440 cột. Các hàng khác giữ kết quả lịch sử. Những chênh lệch nhỏ cần kiểm chứng ở cùng phiên bản thư viện và nhiều seed.
- **RF nền:** `n_estimators=250, min_samples_leaf=2, max_features="sqrt", class_weight=None`.
- **GB nền:** `max_iter=150, lr=0.08, max_leaf_nodes=15, min_samples_leaf=20, l2=1.0, max_bins=127, max_features=0.25`.

### 4.1. Ablation trên Random Forest

| Bộ đặc trưng | Số cột | CV val | OOF | Binary F1 | Macro F1 | Train | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| `all` (đầy đủ) | 472 | 0,7181 ± 0,0128 | 0,7182 | 0,9486 | 0,4878 | 1,0000 | Nền đầy đủ |
| `no_rot` (bỏ `rot_w/x/y/z`) | 440 | 0,7217 ± 0,0102 | 0,7223 | 0,9492 | 0,4955 | 1,0000 | +0,0036 so với `all` |
| `no_rot_euler` (bỏ `rot` + Euler) | 376 | 0,7180 ± 0,0093 | 0,7183 | 0,9480 | 0,4885 | 1,0000 | Tương đương `all` |
| `full_only` (bỏ đoạn cuối `tail`) | 170 | 0,6897 ± 0,0130 | 0,6895 | 0,9391 | 0,4400 | 0,9999 | **Tụt -0,0283** |
| `no_angvel` (bỏ `angvel_*`) | 286 | 0,6918 ± 0,0070 | 0,6919 | 0,9391 | 0,4447 | 0,9999 | **Tụt -0,0262** |
| `no_jerk_acc` (đã sửa) | 299 | 0,7208 ± 0,0048 | 0,7211 | 0,9466 | 0,4956 | 1,0000 | +0,0028 so với `no_rot_euler` |
| `no_spectral` (bỏ FFT/ZCR) | 358 | 0,7211 ± 0,0094 | 0,7211 | 0,9483 | 0,4938 | 1,0000 | Nhích nhẹ (+0,0031 so với `no_rot_euler`) |
| `no_corr` (bỏ corr/eratio) | 360 | 0,7199 ± 0,0070 | 0,7201 | 0,9481 | 0,4921 | 0,9999 | Chênh nhỏ (+0,0019) |
| **`cnn_like_11`** (`lin_acc, lin_acc_mag, grav, angvel, rot_missing, seq_len`) | **241** | **0,7241 ± 0,0113** | **0,7242** | 0,9492 | **0,4992** | 0,9985 | **Tốt nhất cho RF (+0,0060)** |

### 4.2. Ablation trên HistGradientBoosting

| Bộ đặc trưng | Số cột | CV val | OOF | Binary F1 | Macro F1 | Train | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| **`all`** (đầy đủ) | **472** | **0,7618 ± 0,0121** | **0,7621** | **0,9659** | **0,5583** | 1,0000 | **Tốt nhất cho GB** |
| `no_rot` (bỏ `rot_w/x/y/z`) | 440 | 0,7584 ± 0,0082 | 0,7586 | 0,9651 | 0,5521 | 1,0000 | Giảm -0,0034 |
| `no_rot_euler` (bỏ `rot` + Euler) | 376 | 0,7587 ± 0,0055 | 0,7588 | 0,9666 | 0,5510 | 1,0000 | Ổn định (std 0,0055), thấp hơn `all` -0,0031 |
| `full_only` (bỏ đoạn cuối `tail`) | 170 | 0,7158 ± 0,0082 | 0,7163 | 0,9558 | 0,4767 | 1,0000 | −0,0429 so với `no_rot_euler` |
| `no_angvel` (bỏ `angvel_*`) | 286 | 0,7311 ± 0,0149 | 0,7315 | 0,9588 | 0,5041 | 1,0000 | −0,0276 so với `no_rot_euler` |
| `no_jerk_acc` (đã sửa) | 299 | 0,7585 ± 0,0125 | 0,7588 | 0,9637 | 0,5539 | 1,0000 | −0,0002 so với `no_rot_euler` |
| `cnn_like_11` | 241 | 0,7564 ± 0,0090 | 0,7565 | 0,9644 | 0,5485 | 0,9976 | Kém `all` -0,0054 |

### Rút ra từ kiểm chứng giả thuyết (so với CNN1D)

1. **Đặc trưng đoạn cuối và đại lượng động học có ích cho cả hai mô hình.** So `full_only` với `no_rot_euler` để cả hai cấu hình cùng bỏ quaternion gốc và Euler. Khi dùng thêm các nhóm `tail32`, `tail16`, `delta` và đặc trưng động học ở đoạn cuối, CV tăng **0,0283 với RF** và **0,0429 với GB**. Đây là mức tăng của cả nhóm.
2. **Góc quay giữa hai mẫu giúp phân loại cử chỉ.** So `no_angvel` với `no_rot_euler`, hai cấu hình cùng bỏ quaternion gốc và Euler. Khi bỏ thêm các đặc trưng `angvel`, CV giảm **0,0262 với RF** và **0,0276 với GB**. Kết quả phù hợp với việc các cử chỉ có tư thế cổ tay giống nhau vẫn có thể khác về trục hoặc mức quay trong quá trình thực hiện.
3. **Ảnh hưởng của quaternion gốc còn chưa rõ.** So `no_rot` với `all` để đánh giá riêng việc bỏ bốn kênh `rot_w/x/y/z`.
   - Với RF, `cnn_like_11` đạt 0,7241. Cấu hình này loại nhiều nhóm cột cùng lúc, đồng thời giữ `lin_acc_mag` và `seq_len` ngoài các tín hiệu của CNN1D. Chưa thể quy toàn bộ mức tăng cho việc bỏ quaternion.
   - Với GB, `all` đạt 0,7618 và `no_rot` đạt 0,7584. Cần thêm seed để đánh giá độ ổn định của chênh lệch 0,0034.
4. **Sai phân và độ lớn gia tốc.** Từ `no_rot_euler`, bỏ `acc_jerk`, `acc_mag`, `acc_dyn_mag` và hai kênh thống kê trượt của `acc_mag`. Bộ lọc đã sửa giữ lại 24 cột liên quan đến `lin_acc_mag`, còn 299 cột. CV tăng 0,0028 với RF và giảm 0,0002 với GB. Chênh lệch nhỏ ở seed 42 chưa đủ để quyết định bỏ nhóm này. Bản cũ loại nhầm `lin_acc_mag` do khớp hậu tố (275 cột, CV RF 0,7187 và GB 0,7610). Hai cấu hình cuối `cnn_like_11` và `all` vẫn dùng 241 và 472 đặc trưng.

## 5. Tinh chỉnh siêu tham số trên CV (ghi nhận cả các lần thất bại)

### 5.1. Random Forest (trên bộ `cnn_like_11`)

| Cấu hình thử | CV val | OOF | Binary F1 | Macro F1 | Quyết định |
|---|---:|---:|---:|---:|---|
| Nền (`trees=250, leaf=2, max_feat=sqrt, cw=none`) | **0,7241 ± 0,0113** | **0,7242** | 0,9492 | **0,4992** | **Giữ làm nền** |
| `min_samples_leaf=1` — *thất bại* | 0,7193 ± 0,0090 | 0,7196 | 0,9498 | 0,4895 | Bỏ vì CV thấp hơn nền |
| `min_samples_leaf=4` — *thất bại* | 0,7180 ± 0,0135 | 0,7183 | 0,9454 | 0,4912 | Bỏ vì CV thấp hơn nền |
| `max_features=0.2` — *thất bại* | 0,7181 ± 0,0089 | 0,7184 | 0,9480 | 0,4888 | Bỏ vì CV thấp hơn nền |
| `max_features=0.3` — *thất bại* | 0,7175 ± 0,0105 | 0,7178 | 0,9460 | 0,4897 | Bỏ |
| `class_weight="balanced"` — *thất bại* | 0,7126 ± 0,0077 | 0,7131 | 0,9429 | 0,4833 | Bỏ vì CV thấp hơn nền |
| `max_depth=20` — *thất bại* | 0,7204 ± 0,0096 | 0,7208 | 0,9482 | 0,4934 | Bỏ |
| `trees=500, leaf=1` | 0,7232 ± 0,0118 | 0,7235 | 0,9498 | 0,4973 | Gần nền |
| `trees=500, leaf=2` | 0,7221 ± 0,0107 | 0,7223 | 0,9493 | 0,4952 | Cấu hình đối chứng ở mục 6 và 9 |

RF 250 cây có CV cao nhất trong bảng. Giữ 500 cây khi đánh giá tác động của cảm biến để khớp cấu hình đã chấm holdout. Chưa có bằng chứng tăng số cây cải thiện kết quả ở nhiều seed.

### 5.2. HistGradientBoosting (trên bộ `all`)

| Cấu hình thử | CV val | OOF | Binary F1 | Macro F1 | Quyết định |
|---|---:|---:|---:|---:|---|
| Nền (`iter=150, lr=0.08, leaves=15, leaf=20, l2=1.0, col=0.25`) | 0,7618 ± 0,0121 | 0,7621 | 0,9659 | 0,5583 | Nền tốt |
| `max_leaf_nodes=31` — *thất bại* | 0,7562 ± 0,0075 | 0,7567 | 0,9645 | 0,5489 | Bỏ vì CV thấp hơn nền |
| `max_features=0.5` — *thất bại* | 0,7578 ± 0,0076 | 0,7585 | 0,9638 | 0,5531 | Bỏ vì CV giảm 0,0040 |
| `l2=5.0` — *thất bại* | 0,7604 ± 0,0080 | 0,7607 | 0,9662 | 0,5552 | Bỏ (không vượt nền) |
| `l2=10.0` — *thất bại* | 0,7601 ± 0,0102 | 0,7602 | 0,9661 | 0,5542 | Bỏ |
| `min_samples_leaf=40` — *thất bại* | 0,7598 ± 0,0066 | 0,7601 | 0,9664 | 0,5539 | Bỏ |
| `class_weight="balanced"` | 0,7630 ± 0,0103 | 0,7633 | **0,9680** | 0,5585 | Tốt (+0,0012), nhưng chạy chậm hơn |
| **`max_iter=250, lr=0.05`** | **0,7628 ± 0,0080** | **0,7632** | 0,9655 | **0,5610** | **Chọn theo OOF Macro F1 khi CV gần bằng nhau** |

GB dùng trọng số cân bằng đạt CV cao hơn 0,0002. GB 250 vòng có OOF Macro F1 cao hơn 0,0025 và độ lệch chuẩn giữa các fold nhỏ hơn cấu hình cân bằng. Độ lệch chuẩn thấp nhất bảng là 0,0066 ở `min_samples_leaf=40`. Độ lệch chuẩn giữa các fold không đo biến động do đổi seed.

## 6. Kết quả cuối cùng và Đánh giá Holdout (chấm 1 lần duy nhất)

Cấu hình cuối được chốt trước khi chấm holdout (`split == "test"`, 16 người, lấy trung bình xác suất 5 mô hình fold):

| Mô hình | Đặc trưng | CV val (5 fold) | OOF Score | OOF Binary F1 | OOF Macro F1 | Holdout Score | Holdout Binary F1 | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** (`rf_imu_final`) | `cnn_like_11` (241) | 0,7221 ± 0,0107 | 0,7223 | 0,9493 | 0,4952 | 0,7641 | 0,9701 | 0,5582 |
| **HistGradientBoosting** (`gb_imu_final`) | `all` (472) | **0,7628 ± 0,0080** | **0,7632** | **0,9655** | **0,5610** | **0,8141** | **0,9876** | **0,6407** |
| Ghép 50/50 RF + GB (`ensemble.py`) | — | — | 0,7616 | 0,9649 | 0,5584 | 0,8171 | 0,9875 | 0,6466 |
| *Mốc tham chiếu: CNN1D (trung bình 5 lần chạy riêng)* | *11 kênh chuỗi* | *0,779* | — | *0,973* | *0,586* | *0,813–0,826* | *0,99* | *0,63–0,66* |

- **Holdout cao hơn CV khoảng 0,04–0,05.** Kết quả phù hợp với giả thuyết 16 người holdout dễ phân loại hơn và lợi ích của việc trung bình xác suất 5 mô hình. Thiết kế hiện tại chưa tách riêng hai tác động. So sánh mô hình chủ yếu dựa trên CV và OOF của 65 người.
- **So sánh RF vs GB vs CNN1D:**
  - **GB cao hơn RF 0,041 OOF và 0,066 Macro F1.** Chênh lệch chủ yếu nằm ở phân loại cử chỉ. Hai cấu hình sử dụng các tập đặc trưng IMU khác nhau.
  - **GB đạt CV 0,7628**, thấp hơn khoảng 0,016 so với CV trung bình 0,779 của các lần chạy CNN1D bằng IMU. So sánh này chưa cân bằng số seed. Kết quả khi bổ sung ToF/THM ở mục 9 dùng đầu vào khác.

## 7. Phân tích lỗi (Confusion Matrix)

Hai ma trận nhầm lẫn OOF được lưu tại `reports/tree/rf_confusion.png` và `reports/tree/gb_confusion.png`:

- **GB đạt Binary F1 0,9655.** Phần lớn lỗi còn lại nằm trong nhóm BFRB.
- **Điểm nghẽn nằm ở phân biệt 8 lớp BFRB với nhau (Macro F1 9 lớp = `0,561` ở GB):**
  - Tốt nhất: `Forehead - scratch` (**74,0%**), `Forehead - pull hairline` (**59,8%**), `Eyelash - pull hair` (**56,5%**), `Above ear - pull hair` (**54,8%**).
  - Khó nhất: `Eyebrow - pull hair` (**36,3%**, nhầm nhiều sang `Eyelash - pull hair` 98 lần và `Forehead - pull hairline` 63 lần), `Cheek - pinch skin` (**40,6%**), `Neck - pinch skin` (**43,1%**, nhầm sang `Above ear - pull hair` 78 lần và `Neck - scratch` 66 lần).
- **Thử nghiệm tiếp theo** ở mục 9 đo mức cải thiện khi thêm đặc trưng ToF và nhiệt độ.

## 8. Lệnh tái lập CV trên IMU

Holdout của mục 6 đã được chấm. Các lệnh dưới đây chỉ chạy CV. Nếu đã có các bảng Parquet thì bỏ qua bước tạo dữ liệu.

```powershell
# 1. Tiền xử lý bước thời gian
python src/preprocess.py

# 2. Tạo bảng đặc trưng IMU (1 dòng / sequence_id)
python src/tree/build_features.py

# 3. Huấn luyện & đánh giá Random Forest (chốt)
python src/tree/train.py --model rf --feature-set cnn_like_11 --n-estimators 500 --min-samples-leaf 2 --max-features sqrt --class-weight none --seed 42 --name rf_imu_final

# 4. Huấn luyện & đánh giá HistGradientBoosting (chốt)
python src/tree/train.py --model gb --feature-set all --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --class-weight none --seed 42 --name gb_imu_final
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

- **Dùng ToF/THM khi có tín hiệu.** Tính trước khi làm tròn, RF tăng 0,0570 CV và 0,0572 OOF. GB tăng 0,0582 CV và 0,0581 OOF. Phần lớn mức tăng đến từ Macro F1, tăng 0,1055 với RF và 0,1084 với GB.
- **Trong bốn cấu hình ở mục 9.5, cấu hình tốt nhất là GB với IMU + ToF + THM.** Kết quả đo tác động của hai nhóm đặc trưng bổ sung khi dùng cùng nhau, trên seed 42.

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

## 10. Chọn mô hình theo tình trạng cảm biến

### 10.1. Lỗi tập trung ở một người trong fold 4

Trong 6.623 chuỗi phát triển, 96 chuỗi của `SUBJ_011323` mất toàn bộ ToF và THM. Vì chia fold theo người, tập huấn luyện của fold 4 không có ví dụ nào mất hoàn toàn hai nhóm cảm biến. Các bước điền khuyết đưa cả 96 chuỗi về cùng một bộ 487 giá trị ToF/THM. Dù còn IMU, GB dùng đủ cảm biến chỉ dự đoán 6 chuỗi thuộc nhóm BFRB trong khi có 58 chuỗi BFRB thật.

| Mô hình | OOF trên 96 chuỗi mất toàn bộ ToF/THM | OOF trên 6.527 chuỗi còn tín hiệu phụ |
|---|---:|---:|
| RF chỉ IMU | 0,6282 | 0,7233 |
| RF đủ cảm biến | 0,0723 | 0,7851 |
| GB chỉ IMU | 0,6255 | 0,7647 |
| GB đủ cảm biến | 0,1327 | 0,8270 |

### 10.2. Quy tắc chọn mô hình

Với từng chuỗi, kiểm tra 5 cột `tof_*_broken_frac` và 5 cột `thm_*_broken_frac`. Nếu cả 10 giá trị bằng 1, dùng mô hình IMU. Khi còn ít nhất một cảm biến phụ hoạt động ở một bước, dùng mô hình kết hợp. Trường hợp ToF hoạt động nhưng không phát hiện vật thể vẫn thuộc nhánh kết hợp. Quy tắc chỉ dùng tình trạng cảm biến, không phụ thuộc mã người, nhãn hay fold.

[Code lựa chọn](../../src/tree/routing.py) · [Đánh giá OOF](../../src/tree/route_oof.py) · [Dự đoán chuỗi mới](../../src/tree/predict.py)

Hai bảng ở mục 10.1 và 10.2 dùng các dự đoán OOF của mục 9, seed 42. Mỗi chuỗi nhận nguyên vectơ 18 xác suất của đúng một mô hình. Script đối chiếu mã chuỗi, fold, nhãn và dự đoán trước khi ghép.

| Cấu hình | Fold 4 | CV trung bình ± độ lệch chuẩn | OOF | Binary F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| RF đủ cảm biến | 0,7481 | 0,7791 ± 0,0229 | 0,7794 | 0,9581 | 0,6007 |
| RF có IMU dự phòng | 0,7675 | 0,7830 ± 0,0173 | 0,7832 | 0,9635 | 0,6030 |
| GB đủ cảm biến | 0,7918 | 0,8210 ± 0,0176 | 0,8213 | 0,9733 | 0,6694 |
| **GB có IMU dự phòng** | **0,8090** | **0,8244 ± 0,0108** | **0,8247** | **0,9783** | **0,6711** |

Các fold 0–3 giữ nguyên dự đoán. Cải thiện OOF của GB chủ yếu đến từ Binary F1. Quy tắc được đánh giá sau khi phân tích lỗi OOF nên điểm này mang tính thăm dò. Chưa thể suy rộng mức tăng 0,0034 sang quần thể khác chỉ dựa vào một người bị mất cảm biến.

**Giới hạn của nhánh IMU.** Có 42 chuỗi phát triển mất toàn bộ quaternion. Trên các chuỗi này, chỉ độ dài chuỗi thay đổi trong 241 đặc trưng RF `cnn_like_11`. GB `all` còn dùng gia tốc gốc và các đặc trưng tính trực tiếp từ gia tốc. Quy tắc trên chỉ giải quyết mất đồng thời ToF và THM.

### 10.3. Giả lập mất cảm biến trên nhiều người

Để kiểm tra trên nhiều người hơn, huấn luyện lại hai nhánh GB với cùng seed 42, cùng fold và siêu tham số ở mục 9. Lần này dùng scikit-learn 1.7.2, lưu mô hình từng fold và đánh giá cả dữ liệu gốc lẫn dữ liệu bị che cảm biến. Vì môi trường chạy khác mục 9, bảng dưới dùng riêng kết quả của lần huấn luyện lại. Cả hai lần chỉ dùng một seed.

| Dữ liệu validation | GB | OOF | Binary F1 | Macro F1 |
|---|---|---:|---:|---:|
| Gốc | IMU | 0,7615 | 0,9663 | 0,5566 |
| Gốc | Đủ cảm biến | 0,8232 | 0,9727 | 0,6737 |
| Gốc | **Tự chọn theo cảm biến** | **0,8263** | **0,9776** | **0,6751** |
| Che ToF và THM | Đủ cảm biến | 0,6195 | 0,8798 | 0,3592 |
| Che ToF và THM | Tự chọn, tất cả về IMU | 0,7615 | 0,9663 | 0,5566 |

**Cách giả lập.** Tạo một chuỗi nhân tạo có toàn bộ giá trị ToF và THM bị thiếu rồi áp dụng quy trình tiền xử lý của dự án. Cả 487 đặc trưng tạo ra trùng với giá trị ở 96 chuỗi mất cảm biến thật. Trong từng fold, chỉ thay 487 cột trên bản sao tập validation. Giữ nguyên IMU, mô hình và dữ liệu huấn luyện.

**Kết quả.** Trên dữ liệu gốc, CV tăng từ 0,8229 ± 0,0139 lên **0,8261 ± 0,0086**. Điểm fold 4 tăng từ 0,8018 lên 0,8181. Trên riêng 6.527 chuỗi vốn còn tín hiệu phụ của 65 người, sau khi che cảm biến, điểm tăng từ 0,6237 lên 0,7631 khi chuyển sang IMU. Khi tính điểm riêng từng người trên các chuỗi đó, nhánh IMU tốt hơn ở **64/65 người**. Điều này ủng hộ việc giữ nhánh IMU dự phòng. Phép thử chưa đo được ảnh hưởng của từng kiểu mất một phần cảm biến hoặc tần suất lỗi khi triển khai.

## 11. GB học được gì từ các cảm biến?

### 11.1. Điểm theo số vòng boosting

Dùng 5 mô hình GB kết hợp đã lưu ở mục 10.3. Tính điểm trung bình của 5 fold sau từng mốc, trước khi áp dụng quy tắc chuyển sang IMU.

| Số vòng | Train | Validation |
|---:|---:|---:|
| 25 | 0,9375 | 0,7858 |
| 50 | 0,9825 | 0,8022 |
| 100 | 0,9999 | 0,8155 |
| 150 | 1,0000 | 0,8198 |
| 200 | 1,0000 | 0,8222 |
| 250 | 1,0000 | 0,8229 |

Ở vòng 150, GB đã phân loại đúng toàn bộ tập huấn luyện nhưng điểm validation còn thấp hơn khoảng 0,18. Khoảng cách này cho thấy khả năng khái quát sang người mới còn hạn chế. Điểm validation vẫn tăng ở các mốc đã đo, dù từ vòng 200 đến 250 chỉ tăng khoảng 0,0007. Giữ 250 vòng theo cấu hình đã chọn. Chưa đủ bằng chứng khẳng định 250 vòng tối ưu ở các seed khác.

### 11.2. Hoán vị từng nhóm đặc trưng

Trong mỗi fold validation, xáo trộn thứ tự chuỗi của một nhóm đặc trưng và giữ nguyên hai nhóm còn lại. Toàn bộ cột trong nhóm dùng chung một hoán vị để bảo toàn quan hệ nội bộ. Lặp 3 lần mỗi fold, seed 42. Mức giảm là điểm gốc trừ điểm sau hoán vị.

| Nhóm | Mức giảm trung bình | Nhỏ nhất – lớn nhất trong 15 phép đo |
|---|---:|---:|
| IMU, gồm cả độ dài chuỗi | 0,2899 | 0,2559 – 0,3051 |
| ToF | 0,2191 | 0,1986 – 0,2365 |
| THM | 0,0121 | 0,0012 – 0,0210 |

GB phụ thuộc nhiều nhất vào nhóm IMU và ToF. THM vẫn có tác dụng nhưng mức giảm khi hoán vị nhỏ hơn. Xáo trộn có thể tạo ra tổ hợp tín hiệu không xuất hiện trong dữ liệu thật. Muốn biết bỏ THM khi huấn luyện làm thay đổi CV bao nhiêu, cần huấn luyện lại với IMU + ToF.

## 12. Tái lập và dự đoán

Chạy từ thư mục gốc dự án với hai bảng Parquet hiện có. Phần chạy lại ở mục 10.3 dùng scikit-learn 1.7.2, NumPy 2.3.5, pandas 2.3.3 và PyArrow 21.0.0. Không bật `--holdout`. Chỉ nạp các file `.joblib` do mình huấn luyện từ nguồn tin cậy và dùng cùng phiên bản scikit-learn.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "1"
python -m unittest discover -s src/tree -v

# Kiểm tra lại các nhóm đặc trưng ở mục 4
python src/tree/train.py --model rf --n-estimators 250 --min-samples-leaf 2 --max-features sqrt --seed 42 --feature-set no_rot --fold-jobs 4 --name rf_no_rot_s42
python src/tree/train.py --model rf --n-estimators 250 --min-samples-leaf 2 --max-features sqrt --seed 42 --feature-set no_jerk_acc --fold-jobs 4 --name rf_no_jerk_acc_fixed_s42
python src/tree/train.py --model gb --max-iter 150 --lr 0.08 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --seed 42 --feature-set no_jerk_acc --fold-jobs 5 --name gb_no_jerk_acc_fixed_s42

# Huấn luyện hai nhánh GB, lưu mô hình và giả lập mất cảm biến
python src/tree/train.py --model gb --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --seed 42 --feature-set all --fold-jobs 5 --save-models --name gb_imu_saved_s42
python src/tree/train.py --model gb --max-iter 250 --lr 0.05 --max-leaf-nodes 15 --min-samples-leaf 20 --l2 1.0 --max-bins 127 --max-features 0.25 --seed 42 --feature-set all --with-tof --simulate-missing --fold-jobs 5 --save-models --name gb_full_mask_s42

# Lấy tiền tố của hai lần chạy vừa xong
$imu = (Get-ChildItem outputs/tree/gb_imu_saved_s42_*_summary.csv | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName -replace '_summary\.csv$', ''
$full = (Get-ChildItem outputs/tree/gb_full_mask_s42_*_summary.csv | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName -replace '_summary\.csv$', ''
python src/tree/route_oof.py $imu $full
python src/tree/analyze_gb.py $full
python src/tree/predict.py $imu $full
```

- [route_oof.py](../../src/tree/route_oof.py) chạy được cả với các cặp RF hoặc GB có sẵn ở mục 9. Truyền hai đường dẫn bỏ đuôi `_oof.csv`, theo thứ tự IMU rồi đến mô hình kết hợp. Kết quả trong `outputs/tree/` gồm `_metrics.csv` theo nhóm cảm biến, `_summary.csv` theo fold, `_oof.csv` và `_oof_probs.npy`. Khi có dự đoán giả lập, `_masked_subjects.csv` lưu kết quả so sánh từng người.
- [analyze_gb.py](../../src/tree/analyze_gb.py) kiểm tra lại dự đoán OOF từ mô hình GB đã lưu và ghi `_curve.csv`, `_importance.csv`.
- [predict.py](../../src/tree/predict.py) mặc định đọc hai chuỗi minh họa ở `data/raw/test.csv` và bảng nhân khẩu học tương ứng. Có thể đổi đầu vào bằng `--data` và `--demo`. Với chuỗi mới, script chọn nhánh rồi lấy trung bình xác suất của 5 mô hình fold trong nhánh đó. Kết quả gồm `sequence_id, source, pred`. Tập minh họa này tách biệt với 16 người holdout nội bộ.
