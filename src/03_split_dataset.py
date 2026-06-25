"""
03_split_dataset.py

Nhiệm vụ:
- Đọc cropped_metadata.csv từ bước 02_crop_signs.py
- Chia dữ liệu thành train / validation / test
- Ưu tiên chia stratify theo class_id để giữ phân bố class
- Lưu kết quả vào data/splits/
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# 1. Cấu hình đường dẫn
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CROPPED_METADATA_INPUT = PROJECT_ROOT / "data" / "metadata" / "cropped_metadata.csv"

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
TRAIN_OUTPUT = SPLIT_DIR / "train.csv"
VAL_OUTPUT = SPLIT_DIR / "val.csv"
TEST_OUTPUT = SPLIT_DIR / "test.csv"
DISTRIBUTION_OUTPUT = SPLIT_DIR / "split_distribution.csv"


# Tỷ lệ chia dataset
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42


# =========================================================
# 2. Tạo thư mục output
# =========================================================

def create_directories():
    """
    Tạo thư mục data/splits nếu chưa tồn tại.
    """
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 3. Đọc cropped metadata
# =========================================================

def load_cropped_metadata():
    """
    Đọc file cropped_metadata.csv.

    Trả về:
        DataFrame chứa thông tin ảnh crop và class.
    """
    if not CROPPED_METADATA_INPUT.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file cropped_metadata.csv: {CROPPED_METADATA_INPUT}"
        )

    df = pd.read_csv(CROPPED_METADATA_INPUT)

    if df.empty:
        raise ValueError("cropped_metadata.csv đang rỗng, không thể chia dataset.")

    required_columns = [
        "object_id",
        "cropped_image_path",
        "class_id",
        "class_name",
        "class_name_en",
        "class_name_vie",
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Thiếu cột bắt buộc trong cropped_metadata.csv: {col}")

    print(f"[INFO] Đã đọc cropped metadata: {CROPPED_METADATA_INPUT}")
    print(f"[INFO] Tổng số ảnh crop: {len(df)}")
    print(f"[INFO] Tổng số class: {df['class_id'].nunique()}")

    return df


# =========================================================
# 4. Kiểm tra ảnh crop có tồn tại không
# =========================================================

def filter_existing_images(df):
    """
    Loại bỏ những dòng có ảnh crop không tồn tại trên máy.
    """
    valid_rows = []
    missing_count = 0

    for _, row in df.iterrows():
        image_path = PROJECT_ROOT / row["cropped_image_path"]

        if image_path.exists():
            valid_rows.append(row)
        else:
            missing_count += 1

    valid_df = pd.DataFrame(valid_rows)

    print(f"[INFO] Số ảnh hợp lệ: {len(valid_df)}")
    print(f"[INFO] Số ảnh bị thiếu: {missing_count}")

    if valid_df.empty:
        raise ValueError("Không còn ảnh hợp lệ sau khi kiểm tra path.")

    return valid_df


# =========================================================
# 5. Kiểm tra class quá ít mẫu
# =========================================================

def check_class_counts(df):
    """
    Kiểm tra số lượng ảnh trong từng class.
    Nếu có class quá ít ảnh, stratify có thể bị lỗi.
    """
    class_counts = df["class_id"].value_counts().sort_index()

    print("\n========== CLASS COUNT BEFORE SPLIT ==========")
    print(class_counts.to_string())
    print("==============================================\n")

    min_count = class_counts.min()

    if min_count < 2:
        print("[WARNING] Có class chỉ có 1 ảnh.")
        print("[WARNING] Stratify có thể lỗi, chương trình sẽ tự fallback sang split thường.")

    return class_counts


# =========================================================
# 6. Chia dataset
# =========================================================

def split_dataset(df):
    """
    Chia dataset thành train / val / test.

    Flow:
    - Đầu tiên tách test ra 15%
    - Phần còn lại tiếp tục tách validation
    - Train cuối cùng khoảng 70%
    """

    # Tỷ lệ validation trên phần train_val còn lại
    val_relative_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)

    class_counts = df["class_id"].value_counts()
    can_stratify = class_counts.min() >= 2

    if can_stratify:
        stratify_target = df["class_id"]
    else:
        stratify_target = None

    try:
        train_val_df, test_df = train_test_split(
            df,
            test_size=TEST_RATIO,
            random_state=RANDOM_STATE,
            stratify=stratify_target,
            shuffle=True,
        )
    except ValueError as e:
        print(f"[WARNING] Stratify test split lỗi: {e}")
        print("[INFO] Chuyển sang split thường không stratify.")
        train_val_df, test_df = train_test_split(
            df,
            test_size=TEST_RATIO,
            random_state=RANDOM_STATE,
            shuffle=True,
        )

    train_val_class_counts = train_val_df["class_id"].value_counts()
    can_stratify_train_val = train_val_class_counts.min() >= 2

    if can_stratify_train_val:
        stratify_train_val = train_val_df["class_id"]
    else:
        stratify_train_val = None

    try:
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_relative_ratio,
            random_state=RANDOM_STATE,
            stratify=stratify_train_val,
            shuffle=True,
        )
    except ValueError as e:
        print(f"[WARNING] Stratify validation split lỗi: {e}")
        print("[INFO] Chuyển sang split thường không stratify.")
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_relative_ratio,
            random_state=RANDOM_STATE,
            shuffle=True,
        )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("\n========== SPLIT SIZE ==========")
    print(f"Train: {len(train_df)} ảnh")
    print(f"Val:   {len(val_df)} ảnh")
    print(f"Test:  {len(test_df)} ảnh")
    print("================================\n")

    return train_df, val_df, test_df


# =========================================================
# 7. Lưu split
# =========================================================

def save_splits(train_df, val_df, test_df):
    """
    Lưu train.csv, val.csv, test.csv.
    """
    train_df.to_csv(TRAIN_OUTPUT, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_OUTPUT, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_OUTPUT, index=False, encoding="utf-8-sig")

    print(f"[INFO] Đã lưu train.csv: {TRAIN_OUTPUT}")
    print(f"[INFO] Đã lưu val.csv: {VAL_OUTPUT}")
    print(f"[INFO] Đã lưu test.csv: {TEST_OUTPUT}")


# =========================================================
# 8. Thống kê phân bố class theo split
# =========================================================

def create_split_distribution(train_df, val_df, test_df):
    """
    Tạo bảng thống kê số lượng ảnh mỗi class trong train/val/test.
    """

    train_dist = train_df.groupby("class_id").size().reset_index(name="train_count")
    val_dist = val_df.groupby("class_id").size().reset_index(name="val_count")
    test_dist = test_df.groupby("class_id").size().reset_index(name="test_count")

    distribution = train_dist.merge(val_dist, on="class_id", how="outer")
    distribution = distribution.merge(test_dist, on="class_id", how="outer")

    distribution = distribution.fillna(0)

    distribution["train_count"] = distribution["train_count"].astype(int)
    distribution["val_count"] = distribution["val_count"].astype(int)
    distribution["test_count"] = distribution["test_count"].astype(int)

    class_info = (
        pd.concat([train_df, val_df, test_df], ignore_index=True)
        [["class_id", "class_name", "class_name_en", "class_name_vie"]]
        .drop_duplicates(subset=["class_id"])
    )

    distribution = distribution.merge(class_info, on="class_id", how="left")

    distribution = distribution[
        [
            "class_id",
            "class_name",
            "class_name_en",
            "class_name_vie",
            "train_count",
            "val_count",
            "test_count",
        ]
    ]

    distribution = distribution.sort_values(by="class_id").reset_index(drop=True)

    distribution.to_csv(DISTRIBUTION_OUTPUT, index=False, encoding="utf-8-sig")

    print("\n========== SPLIT DISTRIBUTION ==========")
    print(distribution.to_string(index=False))
    print("========================================\n")

    print(f"[INFO] Đã lưu split distribution: {DISTRIBUTION_OUTPUT}")


# =========================================================
# 9. Hàm main
# =========================================================

def main():
    print("========== SPLIT DATASET ==========")

    create_directories()

    df = load_cropped_metadata()

    df = filter_existing_images(df)

    check_class_counts(df)

    train_df, val_df, test_df = split_dataset(df)

    save_splits(train_df, val_df, test_df)

    create_split_distribution(train_df, val_df, test_df)

    print("[DONE] Hoàn thành chia train / validation / test.")


if __name__ == "__main__":
    main()