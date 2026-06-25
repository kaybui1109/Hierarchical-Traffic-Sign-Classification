# Nhận Diện Biển Báo Giao Thông Việt Nam bằng Machine Learning Truyền Thống

## 1. Tổng quan dự án

Dự án này xây dựng hệ thống nhận diện biển báo giao thông Việt Nam bằng các thuật toán Machine Learning truyền thống.

Dự án được tham khảo từ bài báo:

**Hierarchical Traffic Sign Recognition Based on Multi-Feature and Multi-Classifier Fusion**

Ý tưởng chính của bài báo là:

```text
Ảnh biển báo
↓
Tiền xử lý ảnh
↓
Trích xuất nhiều đặc trưng
↓
Kết hợp nhiều đặc trưng
↓
Huấn luyện nhiều mô hình Machine Learning
↓
Kết hợp mô hình
↓
Đánh giá kết quả
```

Dự án này không sử dụng Deep Learning hoặc CNN. Trọng tâm chính là:

```text
Feature Extraction
Feature Fusion
Model Comparison
Classifier Fusion
Evaluation
```

## 2. Dataset

Dataset sử dụng trong dự án là:

**Vietnamese Traffic Signs Dataset**

Nguồn: Kaggle

Sau khi tải dataset từ Kaggle, đặt toàn bộ dữ liệu vào thư mục:

```text
data/raw/
```

Cấu trúc dataset gốc:

```text
data/raw/
├── images/
├── labels/
├── split_dataset/
├── classes.txt
├── classes_en.txt
└── classes_vie.txt
```

Giải thích:

```text
images/              Chứa ảnh gốc của biển báo
labels/              Chứa file nhãn và bounding box
split_dataset/       Thư mục chia dữ liệu có sẵn từ Kaggle
classes.txt          Danh sách class gốc
classes_en.txt       Tên class bằng tiếng Anh
classes_vie.txt      Tên class bằng tiếng Việt
```

## 3. Cấu trúc thư mục dự án

```text
traffic-sign-recognition-vn/
│
├── data/
│   ├── raw/
│   │   ├── images/
│   │   ├── labels/
│   │   ├── split_dataset/
│   │   ├── classes.txt
│   │   ├── classes_en.txt
│   │   └── classes_vie.txt
│   │
│   ├── metadata/
│   ├── cropped/
│   ├── processed/
│   └── splits/
│
├── src/
│   ├── 01_prepare_metadata.py
│   ├── 02_crop_signs.py
│   ├── 03_split_dataset.py
│   ├── 04_preprocess_images.py
│   │
│   ├── features/
│   │   ├── extract_hog.py
│   │   ├── extract_lbp.py
│   │   ├── extract_gabor.py
│   │   ├── extract_sift.py
│   │   └── fuse_features.py
│   │
│   ├── models/
│   │   ├── train_svm.py
│   │   ├── train_random_forest.py
│   │   ├── train_knn.py
│   │   ├── train_logistic.py
│   │   └── fusion_svm_rf.py
│   │
│   ├── evaluation/
│   │   ├── evaluate_model.py
│   │   ├── plot_confusion_matrix.py
│   │   └── compare_experiments.py
│   │
│   └── utils/
│       ├── config.py
│       └── label_map.py
│
├── outputs/
│   ├── features/
│   ├── models/
│   ├── metrics/
│   ├── figures/
│   └── reports/
│
├── notebooks/
│   ├── 01_eda_dataset.ipynb
│   ├── 02_feature_visualization.ipynb
│   └── 03_experiment_results.ipynb
│
├── requirements.txt
├── README.md
└── main.py
```

## 4. Mục tiêu của dự án

Dự án có các mục tiêu chính:

```text
1. Xây dựng pipeline nhận diện biển báo Việt Nam.
2. Áp dụng các kỹ thuật trích xuất đặc trưng thủ công.
3. So sánh nhiều loại feature khác nhau.
4. Kết hợp nhiều feature để cải thiện kết quả.
5. So sánh nhiều mô hình Machine Learning truyền thống.
6. Thử nghiệm kết hợp SVM và Random Forest.
7. Đánh giá mô hình bằng nhiều metric khác nhau.
```

## 5. Quy trình xử lý tổng quát

Pipeline chính của dự án:

```text
Dataset gốc từ Kaggle
↓
Đọc annotation và label
↓
Crop biển báo từ ảnh gốc bằng bounding box
↓
Resize ảnh về kích thước chuẩn
↓
Normalize ảnh
↓
Trích xuất feature
↓
Kết hợp feature
↓
Train model
↓
Đánh giá model
↓
So sánh kết quả
```

## 6. Tiền xử lý dữ liệu

Dataset gốc có ảnh và file label. Vì bài toán của nhóm là nhận diện loại biển báo, cần crop vùng biển báo ra khỏi ảnh gốc trước.

Các bước tiền xử lý:

```text
1. Đọc ảnh gốc từ data/raw/images/
2. Đọc label từ data/raw/labels/
3. Lấy thông tin bounding box
4. Crop vùng chứa biển báo
5. Resize ảnh về 48x48
6. Chuyển ảnh sang grayscale hoặc giữ ảnh màu tùy loại feature
7. Normalize giá trị pixel
```

Kết quả sau bước này được lưu vào:

```text
data/cropped/
data/processed/
```

## 7. Trích xuất đặc trưng

Dự án sử dụng các đặc trưng thủ công thay vì CNN.

### 7.1. HOG - Histogram of Oriented Gradients

HOG dùng để mô tả cạnh, hướng gradient và hình dạng tổng quát của biển báo.

HOG phù hợp với biển báo vì biển báo thường có:

```text
Hình dạng rõ ràng
Đường viền mạnh
Màu sắc tương phản cao
Cấu trúc hình học dễ nhận biết
```

### 7.2. LBP - Local Binary Pattern

LBP dùng để mô tả texture cục bộ của ảnh.

LBP giúp mô hình nhận biết các mẫu pixel nhỏ bên trong biển báo.

### 7.3. Gabor Feature

Gabor filter dùng để trích xuất thông tin cạnh và texture theo nhiều hướng khác nhau.

Gabor phù hợp khi cần phân tích:

```text
Hướng cạnh
Tần số ảnh
Texture
Cấu trúc bên trong biển báo
```

### 7.4. Dense-SIFT

Dense-SIFT trích xuất đặc trưng cục bộ tại các điểm lưới cố định trên ảnh.

Feature này có thể giúp mô tả các chi tiết nhỏ bên trong biển báo. Tuy nhiên, Dense-SIFT có thể nặng hơn HOG, LBP và Gabor.

## 8. Kết hợp đặc trưng

Dự án sẽ so sánh feature đơn và feature kết hợp.

Các tổ hợp có thể thử nghiệm:

```text
HOG
LBP
Gabor
Dense-SIFT
HOG + LBP
HOG + Gabor
LBP + Gabor
HOG + LBP + Gabor
HOG + LBP + Gabor + Dense-SIFT
```

Cách kết hợp feature:

```text
Feature vector cuối = nối các vector feature lại với nhau
```

Ví dụ:

```text
HOG feature + LBP feature + Gabor feature
↓
Một vector đặc trưng lớn hơn
↓
Đưa vào mô hình Machine Learning
```

Lý do cần kết hợp feature:

```text
HOG mô tả hình dạng và cạnh
LBP mô tả texture cục bộ
Gabor mô tả cạnh và texture theo nhiều hướng
Dense-SIFT mô tả đặc trưng cục bộ
```

Mỗi feature nhìn ảnh theo một góc khác nhau. Khi kết hợp lại, mô hình có nhiều thông tin hơn để phân loại biển báo.

## 9. Mô hình Machine Learning

Dự án sẽ thử nghiệm nhiều mô hình Machine Learning truyền thống:

```text
Linear SVM
RBF SVM
Random Forest
KNN
Logistic Regression
Decision Tree
```

Trong đó, hai mô hình chính là:

```text
SVM
Random Forest
```

Lý do chọn SVM:

```text
SVM hoạt động tốt với feature vector
SVM phù hợp với dữ liệu có số chiều cao
Linear SVM có tốc độ nhanh
SVM thường cho kết quả tốt trong bài toán phân loại ảnh bằng feature thủ công
```

Lý do chọn Random Forest:

```text
Random Forest dễ huấn luyện
Có khả năng xử lý dữ liệu phi tuyến
Ít bị overfitting hơn Decision Tree đơn
Có thể dùng để so sánh hoặc kết hợp với SVM
```

## 10. Kết hợp mô hình

Dự án sẽ thử nghiệm kết hợp SVM và Random Forest.

Ý tưởng:

```text
SVM dự đoán xác suất hoặc điểm số cho từng class
Random Forest dự đoán xác suất cho từng class
↓
Cộng hoặc trung bình hai kết quả
↓
Chọn class có điểm cao nhất
```

Công thức đơn giản:

```text
Final Score = SVM Score + RF Score
```

Class cuối cùng:

```text
Class có Final Score lớn nhất
```

Mục tiêu của classifier fusion là tận dụng điểm mạnh của nhiều mô hình thay vì chỉ dùng một mô hình duy nhất.

## 11. Đánh giá mô hình

Các metric dùng để đánh giá:

```text
Accuracy
Macro-F1
ROC-AUC macro One-vs-Rest
Confusion Matrix
Training Time
Testing Time
```

### 11.1. Accuracy

Accuracy cho biết tỉ lệ dự đoán đúng trên toàn bộ tập test.

```text
Accuracy = Số mẫu dự đoán đúng / Tổng số mẫu
```

### 11.2. Macro-F1

Macro-F1 tính F1-score riêng cho từng class rồi lấy trung bình.

Metric này quan trọng vì dataset biển báo có thể bị lệch class.

Ví dụ:

```text
Một số loại biển báo có rất nhiều ảnh
Một số loại biển báo có rất ít ảnh
```

Nếu chỉ dùng Accuracy, mô hình có thể tốt ở class nhiều ảnh nhưng kém ở class ít ảnh. Vì vậy cần thêm Macro-F1.

### 11.3. ROC-AUC

Vì đây là bài toán multi-class, ROC-AUC sẽ được tính theo hướng One-vs-Rest.

```text
Mỗi class được so sánh với toàn bộ class còn lại
Sau đó lấy trung bình macro
```

### 11.4. Confusion Matrix

Confusion Matrix giúp xem mô hình hay nhầm class nào với class nào.

Đây là phần quan trọng khi phân tích kết quả, vì nhiều biển báo có hình dáng khá giống nhau.

## 12. Cài đặt môi trường

Tạo môi trường ảo:

```bash
python -m venv venv
```

Kích hoạt môi trường ảo trên Windows:

```bash
venv\Scripts\activate
```

Cài thư viện:

```bash
pip install -r requirements.txt
```

## 13. Cách chạy project

### Bước 1: Tạo metadata

```bash
python src/01_prepare_metadata.py
```

Output:

```text
data/metadata/metadata.csv
data/metadata/class_mapping.csv
```

### Bước 2: Crop biển báo

```bash
python src/02_crop_signs.py
```

Output:

```text
data/cropped/
```

### Bước 3: Chia train, validation, test

```bash
python src/03_split_dataset.py
```

Output:

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
```

### Bước 4: Tiền xử lý ảnh

```bash
python src/04_preprocess_images.py
```

Output:

```text
data/processed/
```

### Bước 5: Trích xuất feature

```bash
python src/features/extract_hog.py
python src/features/extract_lbp.py
python src/features/extract_gabor.py
python src/features/fuse_features.py
```

Output:

```text
outputs/features/
```

### Bước 6: Train model

```bash
python src/models/train_svm.py
python src/models/train_random_forest.py
python src/models/train_knn.py
python src/models/train_logistic.py
```

Output:

```text
outputs/models/
```

### Bước 7: Kết hợp SVM và Random Forest

```bash
python src/models/fusion_svm_rf.py
```

Output:

```text
outputs/metrics/fusion_comparison.csv
```

### Bước 8: Đánh giá model

```bash
python src/evaluation/evaluate_model.py
python src/evaluation/plot_confusion_matrix.py
python src/evaluation/compare_experiments.py
```

Output:

```text
outputs/metrics/
outputs/figures/
outputs/reports/
```

## 14. Output mong đợi

Sau khi chạy project, các kết quả sẽ được lưu trong thư mục `outputs/`.

```text
outputs/features/
├── hog_features.npy
├── lbp_features.npy
├── gabor_features.npy
└── fused_features.npy

outputs/models/
├── svm_model.pkl
├── random_forest_model.pkl
├── knn_model.pkl
└── logistic_model.pkl

outputs/metrics/
├── feature_comparison.csv
├── model_comparison.csv
└── fusion_comparison.csv

outputs/figures/
├── confusion_matrix_svm.png
├── confusion_matrix_rf.png
└── model_comparison_chart.png

outputs/reports/
└── final_experiment_report.csv
```

## 15. Bảng so sánh thí nghiệm

Báo cáo cuối nên có các bảng so sánh sau:

### 15.1. So sánh feature

```text
HOG
LBP
Gabor
Dense-SIFT
HOG + LBP
HOG + LBP + Gabor
```

### 15.2. So sánh model

```text
SVM
Random Forest
KNN
Logistic Regression
Decision Tree
```

### 15.3. So sánh fusion

```text
SVM
Random Forest
SVM + Random Forest
```

Ví dụ bảng kết quả:

```text
Feature Set          Model          Accuracy    Macro-F1    ROC-AUC
HOG                  Linear SVM     ...
LBP                  Linear SVM     ...
Gabor                Linear SVM     ...
HOG + LBP            Linear SVM     ...
HOG + LBP + Gabor    Linear SVM     ...
HOG + LBP + Gabor    Random Forest  ...
HOG + LBP + Gabor    SVM + RF       ...
```

## 16. Điểm đóng góp của dự án

Điểm đóng góp chính của dự án:

```text
1. Áp dụng Machine Learning truyền thống cho bài toán nhận diện biển báo Việt Nam.
2. Không dùng Deep Learning, tập trung vào feature extraction.
3. Trích xuất và so sánh nhiều loại feature thủ công.
4. Kết hợp nhiều feature để tăng thông tin đầu vào cho mô hình.
5. So sánh nhiều mô hình Machine Learning khác nhau.
6. Thử nghiệm kết hợp SVM và Random Forest.
7. Đánh giá mô hình bằng nhiều metric: Accuracy, Macro-F1, ROC-AUC và Confusion Matrix.
```

## 17. So sánh với bài báo tham khảo

Bài báo tham khảo sử dụng hướng:

```text
Hierarchical Classification
Multi-Feature Fusion
Multi-Classifier Fusion
```

Dự án này kế thừa ý tưởng đó và áp dụng vào dataset biển báo Việt Nam.

Điểm khác biệt của dự án:

```text
Bài báo gốc sử dụng GTSRB dataset
Dự án này sử dụng Vietnamese Traffic Signs Dataset

Bài báo gốc tập trung vào GTSRB
Dự án này tập trung vào biển báo Việt Nam

Bài báo gốc dùng HOG, Dense-SIFT, LBP, Gabor
Dự án này thử nghiệm HOG, LBP, Gabor, Dense-SIFT và các tổ hợp feature

Bài báo gốc so sánh một số mô hình
Dự án này mở rộng phần đánh giá bằng Accuracy, Macro-F1, ROC-AUC và Confusion Matrix
```

Dự án không khẳng định vượt bài báo gốc về accuracy. Thay vào đó, mục tiêu là xây dựng lại hướng tiếp cận của bài báo và đánh giá rõ hơn trên dataset biển báo Việt Nam.

## 18. Ghi chú

Dự án này tập trung vào Machine Learning truyền thống.

Không sử dụng:

```text
CNN
YOLO
Deep Learning
Transfer Learning
```

Các nội dung trọng tâm khi báo cáo:

```text
Tiền xử lý ảnh
Crop biển báo từ bounding box
Trích xuất feature
Kết hợp feature
So sánh model
Kết hợp SVM và Random Forest
Đánh giá bằng Accuracy, Macro-F1, ROC-AUC, Confusion Matrix
```

## 19. Tác giả

```text
Sinh viên: Bùi Anh Kiệt
Dự án: Nhận diện biển báo giao thông Việt Nam
Phương pháp: Machine Learning truyền thống
```
