# Nhận diện hành vi lặp lại (BFRB) từ dữ liệu cảm biến đeo cổ tay

Đồ án môn Nhập môn Học máy và Khai phá dữ liệu (IT3190), Nhóm 5.

Dữ liệu từ cuộc thi Kaggle [CMI - Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/overview): chuỗi tín hiệu IMU, nhiệt (thermopile) và khoảng cách (ToF) từ thiết bị đeo cổ tay Helios. Mục tiêu là phân biệt 8 hành vi BFRB (nhổ tóc, véo da, gãi...) với 10 cử chỉ thường ngày.

- Báo cáo: `reports/final_report.pdf`
- Slide: `reports/final_slide.pptx`
- Trọng số mô hình: [Google Drive](https://drive.google.com/drive/folders/1RX4eq381ZJXPoa5efZPJ5vvYvocxpWXK?usp=sharing)

## Kết quả

Score là trung bình của F1 nhị phân và F1 macro (Công thức 1.1 trong báo cáo). CV là trung bình 5 fold chia theo người tham gia, Test là tập 16 người tách riêng.

| Cảm biến | Mô hình | CV | Test |
|---|---|---|---|
| Chỉ IMU | Logistic Regression | 0,7444 | 0,7913 |
| Chỉ IMU | Random Forest | 0,7221 | 0,7641 |
| Chỉ IMU | HistGradientBoosting | 0,7628 | 0,8141 |
| Chỉ IMU | 1D-CNN | **0,7922** | **0,8289** |
| IMU + ToF + nhiệt | Logistic Regression | 0,8146 | 0,8609 |
| IMU + ToF + nhiệt | Random Forest | 0,7830 | 0,8355 |
| IMU + ToF + nhiệt | HistGradientBoosting | 0,8247 | 0,8778 |
| IMU + ToF + nhiệt | 1D/2D-CNN ba nhánh | **0,8491** | **0,8965** |

CV của LR, RF và HistGradientBoosting bản đủ cảm biến được tính sau khi chuyển các chuỗi mất toàn bộ ToF và nhiệt sang mô hình chỉ IMU (Bảng 5.2 trong báo cáo). Lệnh huấn luyện in ra CV trước bước này: 0,8114, 0,7791 và 0,8213.

## Cấu trúc thư mục

```
src/
  preprocess.py, features_imu.py, features_tof.py   làm sạch dữ liệu và tạo tín hiệu theo từng bước
  make_folds.py, metric.py, plot_confusion.py       chia fold, độ đo, ma trận nhầm lẫn
  tree/          bảng đặc trưng IMU, Random Forest, HistGradientBoosting
  tof/           bảng đặc trưng nhiệt và ToF
  logistic/      Logistic Regression
  sequence/      mô hình học sâu trên chuỗi (1D-CNN, CNN-BiLSTM, 1D/2D-CNN)
  predict/       chấm điểm và dự đoán bằng mô hình đã lưu
folds/folds.csv  chia tập test và 5 fold
notebooks/       phân tích dữ liệu (EDA)
reports/         báo cáo và slide
data/            dữ liệu Kaggle (không có trên git)
models/          trọng số mô hình đã huấn luyện (tải từ Google Drive)
```

## Cài đặt

Python 3.11:

```bash
pip install -r requirements.txt
```

Muốn huấn luyện mô hình học sâu trên GPU, cài torch bản CUDA theo hướng dẫn trên [pytorch.org](https://pytorch.org/get-started/locally/).

Tải dữ liệu từ Kaggle vào `data/raw/` (`train.csv`, `train_demographics.csv`, `test.csv`, `test_demographics.csv`).

## Cách chạy

Chạy các lệnh từ thư mục gốc của repo.

### 1. Chuẩn bị dữ liệu

```bash
python src/preprocess.py              # data/processed/train.parquet
python src/tree/build_features.py     # bảng đặc trưng IMU
python src/tof/build_features.py      # bảng đặc trưng nhiệt và ToF
```

### 2. Huấn luyện các mô hình chốt

```bash
# Logistic Regression (thêm --with-tof --C 0.01 cho bản đủ cảm biến)
python src/logistic/train.py --feature-set all --preprocess quantile --C 0.05 --holdout --save-models

# Random Forest và HistGradientBoosting (thêm --with-tof cho bản đủ cảm biến)
python src/tree/train.py --model rf --feature-set cnn_like_11 --n-estimators 500 --min-samples-leaf 2 \
    --max-features sqrt --holdout --save-models
python src/tree/train.py --model gb --feature-set all --max-iter 250 --lr 0.05 --max-leaf-nodes 15 \
    --min-samples-leaf 20 --max-features 0.25 --max-bins 127 --holdout --save-models

# 1D-CNN chỉ dùng IMU và 1D/2D-CNN đủ cảm biến
python src/sequence/train_imu.py --holdout --save-models
python src/sequence/train_multi.py --holdout --save-models
```

Kết quả được lưu vào `outputs/`. Trọng số của mô hình bảng nằm cạnh kết quả trong `outputs/tree/` và `outputs/logistic/`, còn của mô hình học sâu nằm trong `models/imu/` và `models/multi/`. Lệnh cho các thí nghiệm khác trong báo cáo được ghi ở đầu các file `src/sequence/train_*.py`.

Chạy mô hình học sâu trên GPU sẽ cho điểm lệch nhẹ so với bảng trên, vì GPU không cho kết quả giống hệt nhau giữa các lần chạy.

### 3. Dùng mô hình đã lưu

Không cần huấn luyện lại: tải trọng số từ [Google Drive](https://drive.google.com/drive/folders/1RX4eq381ZJXPoa5efZPJ5vvYvocxpWXK?usp=sharing) và đặt vào `models/`, giữ nguyên các thư mục con (`models/tree/`, `models/logistic/`, `models/imu/`, `models/multi/`).

Mặc định script chấm điểm trên tập test; thêm `--data` và `--demo` để dự đoán dữ liệu mới. Kết quả lưu vào `outputs/predictions/`.

```bash
# Mô hình bảng: --imu-run dùng cho các chuỗi mất toàn bộ ToF và nhiệt
python src/predict/tabular.py models/tree/<full_run> \
    --imu-run models/tree/<imu_run>

# Mô hình học sâu
python src/predict/cnn.py models/imu/<run> \
    --data data/raw/test.csv --demo data/raw/test_demographics.csv
```

### Kiểm tra

```bash
python -m unittest discover -s src/tree
python -m unittest discover -s src/sequence
```

## Thành viên

| Họ và tên | MSSV |
|---|---|
| Hoàng Gia Huy | 202400047 |
| Bùi Tiến Dũng | 202416167 |
| Đoàn Đức Mạnh | 202400058 |
