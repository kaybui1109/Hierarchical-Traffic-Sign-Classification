from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.feature import local_binary_pattern


# =========================================================
# extract_lbp.py
#
# Nhiệm vụ:
# - Đọc ảnh từ data/processed/ thông qua train.csv, val.csv, test.csv
# - Trích xuất LBP feature cho từng ảnh
# - Lưu feature ra outputs/features/
#
# LBP dùng để mô tả:
# - Texture cục bộ
# - Mẫu pixel nhỏ
# - Cấu trúc bên trong biển báo
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"


# =========================
# 2. Cấu hình LBP
# =========================

IMAGE_SIZE = (48, 48)

# P là số điểm lân cận xung quanh pixel trung tâm
LBP_POINTS = 8

# R là bán kính lấy điểm lân cận
LBP_RADIUS = 1

# uniform giúp giảm số chiều feature
LBP_METHOD = "uniform"

# Với skimage uniform LBP, số bin = P + 2
LBP_N_BINS = LBP_POINTS + 2

# Chia ảnh 48x48 thành 6x6 block
# Mỗi block có kích thước 8x8
LBP_BLOCKS = (6, 6)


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

    File csv cần có:
    - class_id
    - cột đường dẫn ảnh
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"File rỗng: {csv_path}")

    if "class_id" not in df.columns:
        raise ValueError(
            f"File {csv_path} không có cột class_id. "
            f"Hãy kiểm tra lại bước split dataset."
        )

    return df


# =========================
# 5. Tìm cột đường dẫn ảnh
# =========================

def find_image_path_column(df):
    """
    Tìm cột chứa đường dẫn ảnh.

    Ưu tiên ảnh đã preprocess trước.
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
# 6. Chuyển đường dẫn về absolute path
# =========================

def resolve_image_path(path_value):
    """
    Nếu path trong csv là relative path thì ghép với PROJECT_ROOT.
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
    Đọc ảnh ở dạng grayscale.
    LBP thường dùng trên ảnh grayscale vì nó so sánh cường độ pixel.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    return image


# =========================
# 8. Tiền xử lý ảnh trước khi trích LBP
# =========================

def preprocess_for_lbp(image):
    """
    Resize ảnh về 48x48.

    Không cần normalize về 0-1 vì LBP làm việc dựa trên so sánh
    pixel trung tâm với các pixel xung quanh.
    """
    image = cv2.resize(image, IMAGE_SIZE)

    return image


# =========================
# 9. Tính histogram cho một block
# =========================

def compute_lbp_histogram(block):
    """
    Tính LBP histogram cho một block ảnh.

    Histogram được normalize để tránh phụ thuộc vào số pixel.
    """
    lbp = local_binary_pattern(
        block,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, LBP_N_BINS + 1),
        range=(0, LBP_N_BINS)
    )

    hist = hist.astype(np.float32)

    # Normalize histogram
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist = hist / hist_sum

    return hist


# =========================
# 10. Trích xuất LBP cho một ảnh
# =========================

def extract_lbp_feature(image):
    """
    Trích xuất LBP feature từ ảnh.

    Quy trình:
    - Chia ảnh thành 6x6 block
    - Mỗi block tính một LBP histogram
    - Nối toàn bộ histogram lại thành một vector

    Với ảnh 48x48:
    - 6x6 = 36 block
    - Mỗi block có 10 bin
    - Feature dimension = 36 x 10 = 360
    """
    h, w = image.shape[:2]

    num_blocks_y, num_blocks_x = LBP_BLOCKS

    block_h = h // num_blocks_y
    block_w = w // num_blocks_x

    feature_vector = []

    for by in range(num_blocks_y):
        for bx in range(num_blocks_x):
            y_start = by * block_h
            y_end = (by + 1) * block_h

            x_start = bx * block_w
            x_end = (bx + 1) * block_w

            block = image[y_start:y_end, x_start:x_end]

            hist = compute_lbp_histogram(block)
            feature_vector.extend(hist)

    feature_vector = np.array(feature_vector, dtype=np.float32)

    return feature_vector


# =========================
# 11. Trích xuất LBP cho một split
# =========================

def extract_lbp_from_dataframe(df, split_name):
    """
    Trích xuất LBP cho toàn bộ ảnh trong train/val/test.

    Output:
        X: LBP features
        y: class_id
        valid_df: các dòng xử lý thành công
    """
    image_col = find_image_path_column(df)

    features = []
    labels = []
    valid_rows = []

    failed_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting LBP [{split_name}]"):
        try:
            image_path = resolve_image_path(row[image_col])

            image = read_image_grayscale(image_path)
            image = preprocess_for_lbp(image)

            lbp_feature = extract_lbp_feature(image)

            features.append(lbp_feature)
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
# 12. Lưu feature
# =========================

def save_features(X, y, valid_df, split_name):
    """
    Lưu LBP feature và label ra file .npy.
    """
    X_output = OUTPUT_FEATURE_DIR / f"X_{split_name}_lbp.npy"
    y_output = OUTPUT_FEATURE_DIR / f"y_{split_name}.npy"
    metadata_output = OUTPUT_FEATURE_DIR / f"{split_name}_lbp_metadata.csv"

    np.save(X_output, X)

    # y_train.npy có thể đã được tạo ở HOG.
    # Nhưng vẫn lưu lại để đảm bảo file LBP chạy độc lập được.
    np.save(y_output, y)

    valid_df.to_csv(metadata_output, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {X_output}")
    print(f"[SAVE] {y_output}")
    print(f"[SAVE] {metadata_output}")


# =========================
# 13. Lưu thông tin cấu hình LBP
# =========================

def save_lbp_info(X_train):
    """
    Lưu cấu hình LBP để tiện báo cáo.
    """
    info = {
        "image_size": [str(IMAGE_SIZE)],
        "lbp_points": [LBP_POINTS],
        "lbp_radius": [LBP_RADIUS],
        "lbp_method": [LBP_METHOD],
        "lbp_n_bins": [LBP_N_BINS],
        "blocks": [str(LBP_BLOCKS)],
        "feature_dimension": [X_train.shape[1]]
    }

    info_df = pd.DataFrame(info)
    info_path = OUTPUT_FEATURE_DIR / "lbp_feature_info.csv"
    info_df.to_csv(info_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {info_path}")


# =========================
# 14. Xử lý một split
# =========================

def process_split(csv_path, split_name):
    """
    Đọc csv, trích xuất LBP và lưu output.
    """
    print(f"\n========== PROCESS {split_name.upper()} ==========")

    df = load_split_csv(csv_path)
    X, y, valid_df = extract_lbp_from_dataframe(df, split_name)
    save_features(X, y, valid_df, split_name)

    return X, y


# =========================
# 15. Hàm main
# =========================

def main():
    print("========== EXTRACT LBP FEATURES ==========")

    create_output_dirs()

    X_train, y_train = process_split(TRAIN_CSV, "train")
    X_val, y_val = process_split(VAL_CSV, "val")
    X_test, y_test = process_split(TEST_CSV, "test")

    save_lbp_info(X_train)

    print("\n========== SUMMARY ==========")
    print(f"X_train_lbp: {X_train.shape}")
    print(f"y_train:     {y_train.shape}")
    print(f"X_val_lbp:   {X_val.shape}")
    print(f"y_val:       {y_val.shape}")
    print(f"X_test_lbp:  {X_test.shape}")
    print(f"y_test:      {y_test.shape}")
    print("=============================")

    print("\n[DONE] Hoàn thành trích xuất LBP feature.")


if __name__ == "__main__":
    main()