from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


# =========================================================
# extract_gabor.py
#
# Nhiệm vụ:
# - Đọc ảnh từ data/processed/ thông qua train.csv, val.csv, test.csv
# - Trích xuất Gabor feature cho từng ảnh
# - Lưu feature ra outputs/features/
#
# Gabor dùng để mô tả:
# - Cạnh
# - Texture
# - Hướng cạnh
# - Cấu trúc ảnh theo nhiều hướng và nhiều scale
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
# 2. Cấu hình Gabor
# =========================

IMAGE_SIZE = (48, 48)

# 8 hướng giống tinh thần bài báo
GABOR_ORIENTATIONS = 8

# 2 scale
GABOR_SIGMAS = [2.0, 4.0]
GABOR_LAMBDAS = [6.0, 12.0]

# Kích thước kernel
GABOR_KERNEL_SIZE = 11

# Tỉ lệ co giãn không gian
GABOR_GAMMA = 0.5

# Pha
GABOR_PSI = 0

# Chia ảnh 48x48 thành 6x6 block
# Mỗi block 8x8 pixel
GABOR_BLOCKS = (6, 6)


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
    Gabor thường dùng trên ảnh grayscale để bắt cạnh và texture.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    return image


# =========================
# 8. Tiền xử lý ảnh trước khi trích Gabor
# =========================

def preprocess_for_gabor(image):
    """
    Resize ảnh về 48x48 và normalize pixel về khoảng 0-1.
    """
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0

    return image


# =========================
# 9. Tạo Gabor kernel
# =========================

def create_gabor_kernel(theta, sigma, lambd):
    """
    Tạo một Gabor kernel theo hướng theta và scale tương ứng.

    theta: hướng lọc
    sigma: độ rộng Gaussian
    lambd: bước sóng
    """
    kernel = cv2.getGaborKernel(
        ksize=(GABOR_KERNEL_SIZE, GABOR_KERNEL_SIZE),
        sigma=sigma,
        theta=theta,
        lambd=lambd,
        gamma=GABOR_GAMMA,
        psi=GABOR_PSI,
        ktype=cv2.CV_32F
    )

    # Normalize kernel để tránh giá trị quá lớn
    kernel_sum = np.sum(np.abs(kernel))
    if kernel_sum > 0:
        kernel = kernel / kernel_sum

    return kernel


# =========================
# 10. Tính thống kê theo block
# =========================

def extract_block_statistics(filtered_image):
    """
    Chia ảnh đã lọc Gabor thành các block nhỏ.

    Với mỗi block, lấy:
    - mean
    - standard deviation

    Sau đó nối lại thành feature vector.
    """
    h, w = filtered_image.shape[:2]

    num_blocks_y, num_blocks_x = GABOR_BLOCKS

    block_h = h // num_blocks_y
    block_w = w // num_blocks_x

    block_features = []

    for by in range(num_blocks_y):
        for bx in range(num_blocks_x):
            y_start = by * block_h
            y_end = (by + 1) * block_h

            x_start = bx * block_w
            x_end = (bx + 1) * block_w

            block = filtered_image[y_start:y_end, x_start:x_end]

            block_mean = np.mean(block)
            block_std = np.std(block)

            block_features.append(block_mean)
            block_features.append(block_std)

    return block_features


# =========================
# 11. Trích xuất Gabor cho một ảnh
# =========================

def extract_gabor_feature(image):
    """
    Trích xuất Gabor feature cho một ảnh.

    Quy trình:
    - Tạo Gabor filter với 2 scale và 8 hướng
    - Lọc ảnh bằng từng filter
    - Lấy trị tuyệt đối của ảnh sau lọc
    - Chia thành block
    - Tính mean và std cho từng block
    - Nối tất cả thành một vector

    Feature dimension:
    2 scales x 8 orientations x 6x6 blocks x 2 stats
    = 2 x 8 x 36 x 2
    = 1152 chiều
    """
    feature_vector = []

    for sigma, lambd in zip(GABOR_SIGMAS, GABOR_LAMBDAS):
        for orientation_idx in range(GABOR_ORIENTATIONS):
            theta = orientation_idx * np.pi / GABOR_ORIENTATIONS

            kernel = create_gabor_kernel(theta, sigma, lambd)

            filtered = cv2.filter2D(
                image,
                ddepth=cv2.CV_32F,
                kernel=kernel
            )

            magnitude = np.abs(filtered)

            block_features = extract_block_statistics(magnitude)
            feature_vector.extend(block_features)

    feature_vector = np.array(feature_vector, dtype=np.float32)

    return feature_vector


# =========================
# 12. Trích xuất Gabor cho một split
# =========================

def extract_gabor_from_dataframe(df, split_name):
    """
    Trích xuất Gabor cho toàn bộ ảnh trong train/val/test.

    Output:
        X: Gabor features
        y: class_id
        valid_df: các dòng xử lý thành công
    """
    image_col = find_image_path_column(df)

    features = []
    labels = []
    valid_rows = []

    failed_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting Gabor [{split_name}]"):
        try:
            image_path = resolve_image_path(row[image_col])

            image = read_image_grayscale(image_path)
            image = preprocess_for_gabor(image)

            gabor_feature = extract_gabor_feature(image)

            features.append(gabor_feature)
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
# 13. Lưu feature
# =========================

def save_features(X, y, valid_df, split_name):
    """
    Lưu Gabor feature và label ra file .npy.
    """
    X_output = OUTPUT_FEATURE_DIR / f"X_{split_name}_gabor.npy"
    y_output = OUTPUT_FEATURE_DIR / f"y_{split_name}.npy"
    metadata_output = OUTPUT_FEATURE_DIR / f"{split_name}_gabor_metadata.csv"

    np.save(X_output, X)

    # y_train.npy có thể đã được tạo ở HOG hoặc LBP.
    # Nhưng vẫn lưu lại để file này chạy độc lập được.
    np.save(y_output, y)

    valid_df.to_csv(metadata_output, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {X_output}")
    print(f"[SAVE] {y_output}")
    print(f"[SAVE] {metadata_output}")


# =========================
# 14. Lưu thông tin cấu hình Gabor
# =========================

def save_gabor_info(X_train):
    """
    Lưu cấu hình Gabor để tiện báo cáo.
    """
    info = {
        "image_size": [str(IMAGE_SIZE)],
        "orientations": [GABOR_ORIENTATIONS],
        "sigmas": [str(GABOR_SIGMAS)],
        "lambdas": [str(GABOR_LAMBDAS)],
        "kernel_size": [GABOR_KERNEL_SIZE],
        "gamma": [GABOR_GAMMA],
        "psi": [GABOR_PSI],
        "blocks": [str(GABOR_BLOCKS)],
        "statistics_per_block": ["mean, std"],
        "feature_dimension": [X_train.shape[1]]
    }

    info_df = pd.DataFrame(info)
    info_path = OUTPUT_FEATURE_DIR / "gabor_feature_info.csv"
    info_df.to_csv(info_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {info_path}")


# =========================
# 15. Xử lý một split
# =========================

def process_split(csv_path, split_name):
    """
    Đọc csv, trích xuất Gabor và lưu output.
    """
    print(f"\n========== PROCESS {split_name.upper()} ==========")

    df = load_split_csv(csv_path)
    X, y, valid_df = extract_gabor_from_dataframe(df, split_name)
    save_features(X, y, valid_df, split_name)

    return X, y


# =========================
# 16. Hàm main
# =========================

def main():
    print("========== EXTRACT GABOR FEATURES ==========")

    create_output_dirs()

    X_train, y_train = process_split(TRAIN_CSV, "train")
    X_val, y_val = process_split(VAL_CSV, "val")
    X_test, y_test = process_split(TEST_CSV, "test")

    save_gabor_info(X_train)

    print("\n========== SUMMARY ==========")
    print(f"X_train_gabor: {X_train.shape}")
    print(f"y_train:       {y_train.shape}")
    print(f"X_val_gabor:   {X_val.shape}")
    print(f"y_val:         {y_val.shape}")
    print(f"X_test_gabor:  {X_test.shape}")
    print(f"y_test:        {y_test.shape}")
    print("=============================")

    print("\n[DONE] Hoàn thành trích xuất Gabor feature.")


if __name__ == "__main__":
    main()