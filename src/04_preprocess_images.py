"""
04_preprocess_images.py

Nhiệm vụ:
- Đọc train.csv, val.csv, test.csv từ data/splits/
- Đọc ảnh crop từ cropped_image_path
- Resize ảnh về 48x48
- Chuyển ảnh sang grayscale
- Normalize pixel về khoảng 0 đến 1
- Lưu X, y thành file .npy để dùng cho model
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


# =========================================================
# 1. Cấu hình đường dẫn
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_OUTPUT = PROCESSED_DIR / "X_train.npy"
Y_TRAIN_OUTPUT = PROCESSED_DIR / "y_train.npy"

X_VAL_OUTPUT = PROCESSED_DIR / "X_val.npy"
Y_VAL_OUTPUT = PROCESSED_DIR / "y_val.npy"

X_TEST_OUTPUT = PROCESSED_DIR / "X_test.npy"
Y_TEST_OUTPUT = PROCESSED_DIR / "y_test.npy"

TRAIN_PROCESSED_CSV = PROCESSED_DIR / "train_processed.csv"
VAL_PROCESSED_CSV = PROCESSED_DIR / "val_processed.csv"
TEST_PROCESSED_CSV = PROCESSED_DIR / "test_processed.csv"


# Kích thước ảnh đầu vào cho model
IMAGE_SIZE = 48

# Có thêm channel hay không
# True  -> X shape: (N, 48, 48, 1)
# False -> X shape: (N, 48, 48)
ADD_CHANNEL_DIM = True


# =========================================================
# 2. Tạo thư mục output
# =========================================================

def create_directories():
    """
    Tạo thư mục data/processed nếu chưa tồn tại.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 3. Đọc file split
# =========================================================

def load_split_csv(csv_path):
    """
    Đọc một file split csv.

    Input:
        csv_path: đường dẫn train.csv / val.csv / test.csv

    Output:
        DataFrame
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"File split đang rỗng: {csv_path}")

    required_columns = [
        "cropped_image_path",
        "class_id",
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Thiếu cột bắt buộc trong {csv_path.name}: {col}")

    print(f"[INFO] Đã đọc {csv_path.name}: {len(df)} dòng")

    return df


# =========================================================
# 4. Tiền xử lý một ảnh
# =========================================================

def preprocess_one_image(image_path):
    """
    Tiền xử lý một ảnh biển báo.

    Các bước:
    1. Đọc ảnh bằng OpenCV
    2. Chuyển BGR sang grayscale
    3. Resize về 48x48
    4. Normalize pixel về 0 đến 1

    Output:
        image_processed: numpy array
    """
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    resized_image = cv2.resize(
        gray_image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    normalized_image = resized_image.astype(np.float32) / 255.0

    if ADD_CHANNEL_DIM:
        normalized_image = np.expand_dims(normalized_image, axis=-1)

    return normalized_image


# =========================================================
# 5. Tiền xử lý toàn bộ split
# =========================================================

def preprocess_split(df, split_name):
    """
    Tiền xử lý toàn bộ ảnh trong một split.

    Input:
        df: DataFrame của train / val / test
        split_name: tên split để in log

    Output:
        X: numpy array ảnh đã xử lý
        y: numpy array label
        processed_df: DataFrame chỉ chứa các ảnh xử lý thành công
    """
    X = []
    y = []
    processed_rows = []

    missing_count = 0
    unreadable_count = 0
    success_count = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Đang preprocess {split_name}"):
        image_relative_path = row["cropped_image_path"]
        image_path = PROJECT_ROOT / image_relative_path

        if not image_path.exists():
            missing_count += 1
            continue

        image_processed = preprocess_one_image(image_path)

        if image_processed is None:
            unreadable_count += 1
            continue

        label = int(row["class_id"])

        X.append(image_processed)
        y.append(label)

        processed_rows.append(row)
        success_count += 1

    if len(X) == 0:
        raise ValueError(f"Không xử lý được ảnh nào trong split {split_name}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    processed_df = pd.DataFrame(processed_rows)

    print(f"\n========== PREPROCESS SUMMARY: {split_name.upper()} ==========")
    print(f"Tổng số dòng ban đầu: {len(df)}")
    print(f"Xử lý thành công: {success_count}")
    print(f"Ảnh bị thiếu: {missing_count}")
    print(f"Ảnh không đọc được: {unreadable_count}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print("====================================================\n")

    return X, y, processed_df


# =========================================================
# 6. Lưu file .npy và csv
# =========================================================

def save_processed_data(
    X_train,
    y_train,
    train_processed_df,
    X_val,
    y_val,
    val_processed_df,
    X_test,
    y_test,
    test_processed_df,
):
    """
    Lưu dữ liệu đã preprocess thành file .npy và csv.
    """
    np.save(X_TRAIN_OUTPUT, X_train)
    np.save(Y_TRAIN_OUTPUT, y_train)

    np.save(X_VAL_OUTPUT, X_val)
    np.save(Y_VAL_OUTPUT, y_val)

    np.save(X_TEST_OUTPUT, X_test)
    np.save(Y_TEST_OUTPUT, y_test)

    train_processed_df.to_csv(TRAIN_PROCESSED_CSV, index=False, encoding="utf-8-sig")
    val_processed_df.to_csv(VAL_PROCESSED_CSV, index=False, encoding="utf-8-sig")
    test_processed_df.to_csv(TEST_PROCESSED_CSV, index=False, encoding="utf-8-sig")

    print("========== SAVED FILES ==========")
    print(f"X_train: {X_TRAIN_OUTPUT}")
    print(f"y_train: {Y_TRAIN_OUTPUT}")
    print(f"X_val:   {X_VAL_OUTPUT}")
    print(f"y_val:   {Y_VAL_OUTPUT}")
    print(f"X_test:  {X_TEST_OUTPUT}")
    print(f"y_test:  {Y_TEST_OUTPUT}")
    print(f"Train csv: {TRAIN_PROCESSED_CSV}")
    print(f"Val csv:   {VAL_PROCESSED_CSV}")
    print(f"Test csv:  {TEST_PROCESSED_CSV}")
    print("=================================\n")


# =========================================================
# 7. Kiểm tra phân bố label sau preprocess
# =========================================================

def show_label_distribution(y, split_name):
    """
    In phân bố class_id sau khi preprocess.
    """
    unique_labels, counts = np.unique(y, return_counts=True)

    distribution_df = pd.DataFrame({
        "class_id": unique_labels,
        "count": counts
    })

    print(f"========== LABEL DISTRIBUTION: {split_name.upper()} ==========")
    print(distribution_df.to_string(index=False))
    print("====================================================\n")


# =========================================================
# 8. Hàm main
# =========================================================

def main():
    print("========== PREPROCESS IMAGES ==========")

    create_directories()

    train_df = load_split_csv(TRAIN_CSV)
    val_df = load_split_csv(VAL_CSV)
    test_df = load_split_csv(TEST_CSV)

    X_train, y_train, train_processed_df = preprocess_split(train_df, "train")
    X_val, y_val, val_processed_df = preprocess_split(val_df, "val")
    X_test, y_test, test_processed_df = preprocess_split(test_df, "test")

    show_label_distribution(y_train, "train")
    show_label_distribution(y_val, "val")
    show_label_distribution(y_test, "test")

    save_processed_data(
        X_train,
        y_train,
        train_processed_df,
        X_val,
        y_val,
        val_processed_df,
        X_test,
        y_test,
        test_processed_df,
    )

    print("[DONE] Hoàn thành preprocess ảnh.")


if __name__ == "__main__":
    main()