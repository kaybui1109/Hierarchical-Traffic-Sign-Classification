"""
02_crop_signs.py

Nhiệm vụ:
- Đọc metadata.csv đã tạo từ file 01_prepare_metadata.py
- Dựa vào bbox x_min, y_min, x_max, y_max để crop biển báo
- Lưu ảnh crop vào data/cropped/images/
- Tạo cropped_metadata.csv để dùng cho các bước sau
"""

from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


# =========================================================
# 1. Cấu hình đường dẫn
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_INPUT = PROJECT_ROOT / "data" / "metadata" / "metadata.csv"

CROPPED_DIR = PROJECT_ROOT / "data" / "cropped"
CROPPED_IMAGE_DIR = CROPPED_DIR / "images"

CROPPED_METADATA_OUTPUT = PROJECT_ROOT / "data" / "metadata" / "cropped_metadata.csv"


# Padding giúp crop rộng hơn bbox một chút
# 0.10 nghĩa là mở rộng bbox thêm 10%
PADDING_RATIO = 0.10


# =========================================================
# 2. Tạo thư mục output
# =========================================================

def create_directories():
    """
    Tạo các thư mục cần thiết nếu chưa tồn tại.
    """
    CROPPED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    CROPPED_METADATA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# =========================================================
# 3. Đọc metadata
# =========================================================

def load_metadata():
    """
    Đọc file metadata.csv.

    Trả về:
        DataFrame chứa thông tin ảnh, label và bbox.
    """
    if not METADATA_INPUT.exists():
        raise FileNotFoundError(f"Không tìm thấy metadata file: {METADATA_INPUT}")

    metadata_df = pd.read_csv(METADATA_INPUT)

    if metadata_df.empty:
        raise ValueError("metadata.csv đang rỗng, không thể crop ảnh.")

    required_columns = [
        "image_id",
        "object_id",
        "image_path",
        "class_id",
        "class_name",
        "class_name_en",
        "class_name_vie",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
    ]

    for col in required_columns:
        if col not in metadata_df.columns:
            raise ValueError(f"Thiếu cột bắt buộc trong metadata.csv: {col}")

    print(f"[INFO] Đã đọc metadata: {METADATA_INPUT}")
    print(f"[INFO] Số object cần crop: {len(metadata_df)}")

    return metadata_df


# =========================================================
# 4. Thêm padding cho bbox
# =========================================================

def add_padding_to_bbox(x_min, y_min, x_max, y_max, img_width, img_height, padding_ratio):
    """
    Mở rộng bbox thêm một chút để tránh crop quá sát biển báo.

    Input:
        x_min, y_min, x_max, y_max: tọa độ bbox ban đầu
        img_width, img_height: kích thước ảnh gốc
        padding_ratio: tỷ lệ mở rộng bbox

    Output:
        bbox mới sau khi thêm padding
    """
    bbox_width = x_max - x_min
    bbox_height = y_max - y_min

    pad_x = int(bbox_width * padding_ratio)
    pad_y = int(bbox_height * padding_ratio)

    new_x_min = max(0, x_min - pad_x)
    new_y_min = max(0, y_min - pad_y)
    new_x_max = min(img_width - 1, x_max + pad_x)
    new_y_max = min(img_height - 1, y_max + pad_y)

    return new_x_min, new_y_min, new_x_max, new_y_max


# =========================================================
# 5. Tạo tên folder class an toàn
# =========================================================

def make_safe_class_folder_name(class_id, class_name_vie):
    """
    Tạo tên folder đơn giản, không dùng tiếng Việt có dấu
    để tránh lỗi cv2.imwrite trên Windows.
    """
    return f"class_{int(class_id):03d}"


# =========================================================
# 6. Crop ảnh
# =========================================================

def crop_signs(metadata_df):
    """
    Crop toàn bộ biển báo từ ảnh gốc dựa trên bbox trong metadata.

    Trả về:
        cropped_metadata_df
    """
    cropped_rows = []

    success_count = 0
    failed_count = 0

    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Đang crop biển báo"):
        image_relative_path = row["image_path"]
        image_path = PROJECT_ROOT / image_relative_path

        object_id = row["object_id"]
        class_id = int(row["class_id"])
        class_name = row["class_name"]
        class_name_en = row["class_name_en"]
        class_name_vie = row["class_name_vie"]

        x_min = int(row["x_min"])
        y_min = int(row["y_min"])
        x_max = int(row["x_max"])
        y_max = int(row["y_max"])

        if not image_path.exists():
            print(f"[WARNING] Không tìm thấy ảnh gốc: {image_path}")
            failed_count += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"[WARNING] Không đọc được ảnh: {image_path}")
            failed_count += 1
            continue

        img_height, img_width = image.shape[:2]

        x_min_pad, y_min_pad, x_max_pad, y_max_pad = add_padding_to_bbox(
            x_min,
            y_min,
            x_max,
            y_max,
            img_width,
            img_height,
            PADDING_RATIO,
        )

        cropped_image = image[y_min_pad:y_max_pad, x_min_pad:x_max_pad]

        if cropped_image.size == 0:
            print(f"[WARNING] Crop rỗng tại object: {object_id}")
            failed_count += 1
            continue

        class_folder_name = make_safe_class_folder_name(class_id, class_name_vie)
        class_output_dir = CROPPED_IMAGE_DIR / class_folder_name
        class_output_dir.mkdir(parents=True, exist_ok=True)

        cropped_file_name = f"{object_id}_{class_id}.jpg"
        cropped_output_path = class_output_dir / cropped_file_name

        save_success = cv2.imwrite(str(cropped_output_path), cropped_image)

        if not save_success:
            print(f"[WARNING] Không lưu được ảnh crop: {cropped_output_path}")
            failed_count += 1
            continue

        cropped_relative_path = cropped_output_path.relative_to(PROJECT_ROOT)

        cropped_rows.append({
            "image_id": row["image_id"],
            "object_id": object_id,

            "original_image_path": image_relative_path,
            "cropped_image_path": str(cropped_relative_path).replace("\\", "/"),

            "class_id": class_id,
            "class_name": class_name,
            "class_name_en": class_name_en,
            "class_name_vie": class_name_vie,

            "original_x_min": x_min,
            "original_y_min": y_min,
            "original_x_max": x_max,
            "original_y_max": y_max,

            "crop_x_min": x_min_pad,
            "crop_y_min": y_min_pad,
            "crop_x_max": x_max_pad,
            "crop_y_max": y_max_pad,

            "crop_width": x_max_pad - x_min_pad,
            "crop_height": y_max_pad - y_min_pad,
        })

        success_count += 1

    cropped_metadata_df = pd.DataFrame(cropped_rows)

    cropped_metadata_df.to_csv(
        CROPPED_METADATA_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== CROP SUMMARY ==========")
    print(f"Tổng số object: {len(metadata_df)}")
    print(f"Crop thành công: {success_count}")
    print(f"Crop thất bại: {failed_count}")
    print(f"Ảnh crop lưu tại: {CROPPED_IMAGE_DIR}")
    print(f"Cropped metadata: {CROPPED_METADATA_OUTPUT}")
    print("==================================\n")

    return cropped_metadata_df


# =========================================================
# 7. Thống kê sau khi crop
# =========================================================

def show_cropped_distribution(cropped_metadata_df):
    """
    In phân bố số lượng ảnh crop theo từng class.
    """
    if cropped_metadata_df.empty:
        print("[WARNING] cropped_metadata rỗng, không thể thống kê.")
        return

    distribution = (
        cropped_metadata_df
        .groupby(["class_id", "class_name_vie"])
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
    )

    print("========== CROPPED CLASS DISTRIBUTION ==========")
    print(distribution.to_string(index=False))
    print("================================================\n")


# =========================================================
# 8. Hàm main
# =========================================================

def main():
    print("========== CROP SIGNS ==========")

    create_directories()

    metadata_df = load_metadata()

    cropped_metadata_df = crop_signs(metadata_df)

    show_cropped_distribution(cropped_metadata_df)

    print("[DONE] Hoàn thành crop biển báo.")


if __name__ == "__main__":
    main()