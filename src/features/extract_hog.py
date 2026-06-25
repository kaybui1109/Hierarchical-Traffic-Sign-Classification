import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.feature import hog


# =========================================================
# extract_hog.py
#
# Nhiệm vụ:
# - Đọc ảnh từ data/processed/ thông qua train.csv, val.csv, test.csv
# - Trích xuất HOG feature cho từng ảnh
# - Lưu feature ra outputs/features/
#
# HOG dùng để mô tả:
# - Cạnh
# - Hình dạng
# - Hướng gradient
#
# Đây là feature rất phù hợp với biển báo giao thông
# vì biển báo thường có hình học rõ và đường viền mạnh.
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"


# =========================
# 2. Cấu hình HOG
# =========================

IMAGE_SIZE = (48, 48)

HOG_ORIENTATIONS = 8
HOG_PIXELS_PER_CELL = (12, 12)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"


# =========================
# 3. Tạo thư mục output
# =========================

def create_output_dirs():
    """
    Tạo thư mục outputs/features nếu chưa tồn tại.
    """
    OUTPUT_FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 4. Đọc file split csv
# =========================

def load_split_csv(csv_path):
    """
    Đọc file train.csv / val.csv / test.csv.

    File csv nên có ít nhất:
    - class_id
    - một cột chứa đường dẫn ảnh đã xử lý

    Các tên cột ảnh được hỗ trợ:
    - processed_path
    - image_processed_path
    - cropped_path
    - crop_path
    - image_path
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"File rỗng: {csv_path}")

    if "class_id" not in df.columns:
        raise ValueError(
            f"File {csv_path} không có cột class_id. "
            f"Hãy kiểm tra lại file split."
        )

    return df


# =========================
# 5. Tìm cột đường dẫn ảnh
# =========================

def find_image_path_column(df):
    """
    Tìm cột chứa đường dẫn ảnh.

    Ưu tiên ảnh đã preprocess trước.
    Nếu không có thì dùng ảnh crop hoặc ảnh gốc.
    """
    candidate_columns = [
        "processed_path",
        "image_processed_path",
        "preprocessed_path",
        "processed_image_path",
        "cropped_path",
        "crop_path",
        "cropped_image_path",
        "image_path"
    ]

    for col in candidate_columns:
        if col in df.columns:
            return col

    raise ValueError(
        "Không tìm thấy cột đường dẫn ảnh trong file csv. "
        "Cần có một trong các cột sau: "
        f"{candidate_columns}"
    )


# =========================
# 6. Chuyển relative path thành absolute path
# =========================

def resolve_image_path(path_value):
    """
    Chuyển đường dẫn ảnh trong csv thành đường dẫn tuyệt đối.

    Nếu path trong csv là:
        data/processed/train/abc.png

    Hàm sẽ chuyển thành:
        PROJECT_ROOT/data/processed/train/abc.png

    Nếu path đã là absolute path thì giữ nguyên.
    """
    image_path = Path(str(path_value))

    if image_path.is_absolute():
        return image_path

    return PROJECT_ROOT / image_path


# =========================
# 7. Đọc ảnh grayscale
# =========================

def read_image_grayscale(image_path):
    """
    Đọc ảnh theo grayscale.

    HOG thường dùng trên ảnh grayscale vì nó tập trung vào gradient,
    cạnh và hình dạng thay vì màu sắc.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    return image


# =========================
# 8. Tiền xử lý ảnh trước khi trích HOG
# =========================

def preprocess_for_hog(image):
    """
    Chuẩn hóa ảnh trước khi trích HOG.

    Dù ảnh ở data/processed đã resize rồi,
    hàm này vẫn resize lại để đảm bảo toàn bộ ảnh cùng kích thước.
    """
    image = cv2.resize(image, IMAGE_SIZE)

    # Chuyển pixel từ 0-255 về 0-1
    image = image.astype(np.float32) / 255.0

    return image


# =========================
# 9. Trích xuất HOG cho 1 ảnh
# =========================

def extract_hog_feature(image):
    """
    Trích xuất HOG feature từ một ảnh grayscale.

    Tham số đang dùng:
    - orientations = 8
    - pixels_per_cell = 12x12
    - cells_per_block = 2x2

    Với ảnh 48x48, cấu hình này phù hợp với hướng của bài báo:
    ảnh nhỏ, tập trung vào cạnh và hình dạng biển báo.
    """
    feature = hog(
        image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        transform_sqrt=True,
        feature_vector=True
    )

    return feature.astype(np.float32)


# =========================
# 10. Trích xuất HOG cho một split
# =========================

def extract_hog_from_dataframe(df, split_name):
    """
    Trích xuất HOG cho toàn bộ ảnh trong một split.

    Input:
        df: DataFrame của train/val/test
        split_name: train, val hoặc test

    Output:
        X: numpy array chứa HOG features
        y: numpy array chứa class_id
        valid_df: DataFrame chỉ chứa những dòng đọc ảnh thành công
    """
    image_col = find_image_path_column(df)

    features = []
    labels = []
    valid_rows = []

    failed_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting HOG [{split_name}]"):
        try:
            image_path = resolve_image_path(row[image_col])

            image = read_image_grayscale(image_path)
            image = preprocess_for_hog(image)

            hog_feature = extract_hog_feature(image)

            features.append(hog_feature)
            labels.append(int(row["class_id"]))
            valid_rows.append(row)

        except Exception as e:
            failed_count += 1
            print(f"[WARNING] Lỗi ở dòng {idx} - {e}")
            continue

    if len(features) == 0:
        raise ValueError(f"Không trích xuất được feature nào cho split: {split_name}")

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    valid_df = pd.DataFrame(valid_rows)

    print(f"\n[INFO] Split: {split_name}")
    print(f"       Số mẫu ban đầu: {len(df)}")
    print(f"       Số mẫu thành công: {len(X)}")
    print(f"       Số mẫu lỗi: {failed_count}")
    print(f"       Shape X: {X.shape}")
    print(f"       Shape y: {y.shape}")

    return X, y, valid_df


# =========================
# 11. Lưu feature
# =========================

def save_features(X, y, valid_df, split_name):
    """
    Lưu HOG feature và label ra file .npy.

    Output:
        outputs/features/X_train_hog.npy
        outputs/features/y_train.npy
        outputs/features/train_hog_metadata.csv
    """
    X_output = OUTPUT_FEATURE_DIR / f"X_{split_name}_hog.npy"
    y_output = OUTPUT_FEATURE_DIR / f"y_{split_name}.npy"
    metadata_output = OUTPUT_FEATURE_DIR / f"{split_name}_hog_metadata.csv"

    np.save(X_output, X)
    np.save(y_output, y)
    valid_df.to_csv(metadata_output, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {X_output}")
    print(f"[SAVE] {y_output}")
    print(f"[SAVE] {metadata_output}")


# =========================
# 12. Lưu thông tin cấu hình HOG
# =========================

def save_hog_info(X_train):
    """
    Lưu thông tin cấu hình HOG để tiện báo cáo.
    """
    info = {
        "image_size": [str(IMAGE_SIZE)],
        "orientations": [HOG_ORIENTATIONS],
        "pixels_per_cell": [str(HOG_PIXELS_PER_CELL)],
        "cells_per_block": [str(HOG_CELLS_PER_BLOCK)],
        "block_norm": [HOG_BLOCK_NORM],
        "feature_dimension": [X_train.shape[1]]
    }

    info_df = pd.DataFrame(info)
    info_path = OUTPUT_FEATURE_DIR / "hog_feature_info.csv"
    info_df.to_csv(info_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {info_path}")


# =========================
# 13. Xử lý một split
# =========================

def process_split(csv_path, split_name):
    """
    Đọc csv, trích xuất HOG, lưu output.
    """
    print(f"\n========== PROCESS {split_name.upper()} ==========")

    df = load_split_csv(csv_path)
    X, y, valid_df = extract_hog_from_dataframe(df, split_name)
    save_features(X, y, valid_df, split_name)

    return X, y


# =========================
# 14. Hàm main
# =========================

def main():
    print("========== EXTRACT HOG FEATURES ==========")

    create_output_dirs()

    X_train, y_train = process_split(TRAIN_CSV, "train")
    X_val, y_val = process_split(VAL_CSV, "val")
    X_test, y_test = process_split(TEST_CSV, "test")

    save_hog_info(X_train)

    print("\n========== SUMMARY ==========")
    print(f"X_train_hog: {X_train.shape}")
    print(f"y_train:     {y_train.shape}")
    print(f"X_val_hog:   {X_val.shape}")
    print(f"y_val:       {y_val.shape}")
    print(f"X_test_hog:  {X_test.shape}")
    print(f"y_test:      {y_test.shape}")
    print("=============================")

    print("\n[DONE] Hoàn thành trích xuất HOG feature.")


if __name__ == "__main__":
    main()