'''
Đọc ảnh trong data/raw/images/
Đọc label trong data/raw/labels/
Đọc classes.txt, classes_en.txt, classes_vie.txt
Tạo metadata.csv
Tạo class_mapping.csv
'''

import os
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


# =========================================================
# 01_prepare_metadata.py
# Nhiệm vụ:
# - Đọc dataset gốc từ data/raw/
# - Đọc ảnh trong data/raw/images/
# - Đọc label YOLO trong data/raw/labels/
# - Đọc tên class từ classes.txt, classes_en.txt, classes_vie.txt
# - Tạo metadata.csv và class_mapping.csv
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = RAW_DIR / "images"
LABEL_DIR = RAW_DIR / "labels"

CLASS_FILE = RAW_DIR / "classes.txt"
CLASS_EN_FILE = RAW_DIR / "classes_en.txt"
CLASS_VIE_FILE = RAW_DIR / "classes_vie.txt"

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
METADATA_OUTPUT = METADATA_DIR / "metadata.csv"
CLASS_MAPPING_OUTPUT = METADATA_DIR / "class_mapping.csv"


# Các đuôi ảnh có thể đọc
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


# =========================
# 2. Hàm tạo folder
# =========================

def create_directories():
    """
    Tạo thư mục data/metadata nếu chưa tồn tại.
    """
    METADATA_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 3. Hàm đọc file class
# =========================

def read_class_file(file_path):
    """
    Đọc file class dạng txt.
    Mỗi dòng là tên một class.

    Trả về:
        list[str]
    """
    if not file_path.exists():
        print(f"[WARNING] Không tìm thấy file: {file_path}")
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]

    return classes


# =========================
# 4. Tạo class mapping
# =========================

def create_class_mapping():
    """
    Tạo bảng mapping giữa:
    class_id, class_name, class_name_en, class_name_vie
    """
    classes = read_class_file(CLASS_FILE)
    classes_en = read_class_file(CLASS_EN_FILE)
    classes_vie = read_class_file(CLASS_VIE_FILE)

    max_len = max(len(classes), len(classes_en), len(classes_vie))

    class_mapping = []

    for class_id in range(max_len):
        class_name = classes[class_id] if class_id < len(classes) else f"class_{class_id}"
        class_name_en = classes_en[class_id] if class_id < len(classes_en) else class_name
        class_name_vie = classes_vie[class_id] if class_id < len(classes_vie) else class_name

        class_mapping.append({
            "class_id": class_id,
            "class_name": class_name,
            "class_name_en": class_name_en,
            "class_name_vie": class_name_vie
        })

    class_mapping_df = pd.DataFrame(class_mapping)
    class_mapping_df.to_csv(CLASS_MAPPING_OUTPUT, index=False, encoding="utf-8-sig")

    print(f"[INFO] Đã tạo class mapping: {CLASS_MAPPING_OUTPUT}")
    print(f"[INFO] Số lượng class: {len(class_mapping_df)}")

    return class_mapping_df


# =========================
# 5. Tìm toàn bộ ảnh
# =========================

def find_all_images():
    """
    Tìm tất cả ảnh trong data/raw/images/.
    Hỗ trợ tìm đệ quy nếu bên trong images/ có nhiều thư mục con.
    """
    image_paths = []

    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(IMAGE_DIR.rglob(f"*{ext}"))
        image_paths.extend(IMAGE_DIR.rglob(f"*{ext.upper()}"))

    image_paths = sorted(list(set(image_paths)))

    return image_paths


# =========================
# 6. Tìm label tương ứng với ảnh
# =========================

def find_label_for_image(image_path):
    """
    Tìm file label tương ứng với ảnh.

    Quy ước thường gặp:
    image: data/raw/images/abc.jpg
    label: data/raw/labels/abc.txt

    Nếu ảnh nằm trong thư mục con, hàm vẫn cố tìm theo stem.
    """
    label_name = image_path.stem + ".txt"

    # Trường hợp label nằm trực tiếp trong data/raw/labels/
    direct_label_path = LABEL_DIR / label_name
    if direct_label_path.exists():
        return direct_label_path

    # Trường hợp label nằm trong thư mục con
    matched_labels = list(LABEL_DIR.rglob(label_name))
    if len(matched_labels) > 0:
        return matched_labels[0]

    return None


# =========================
# 7. Đọc label YOLO
# =========================

def read_yolo_label(label_path):
    """
    Đọc file label YOLO.

    Format YOLO thường là:
    class_id x_center y_center width height

    Các giá trị x_center, y_center, width, height thường đã được normalize từ 0 đến 1.

    Trả về:
        list[dict]
    """
    labels = []

    if label_path is None or not label_path.exists():
        return labels

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line_idx, line in enumerate(lines):
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            print(f"[WARNING] Label sai format ở file {label_path}, dòng {line_idx + 1}: {line}")
            continue

        try:
            class_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            labels.append({
                "class_id": class_id,
                "x_center_norm": x_center,
                "y_center_norm": y_center,
                "width_norm": width,
                "height_norm": height
            })

        except ValueError:
            print(f"[WARNING] Không đọc được label ở file {label_path}, dòng {line_idx + 1}: {line}")
            continue

    return labels


# =========================
# 8. Chuyển bbox YOLO sang pixel
# =========================

def yolo_to_pixel_bbox(x_center, y_center, width, height, img_width, img_height):
    """
    Chuyển bbox từ YOLO normalized sang tọa độ pixel.

    YOLO:
        x_center, y_center, width, height trong khoảng 0 đến 1

    Pixel:
        x_min, y_min, x_max, y_max
    """
    x_center_pixel = x_center * img_width
    y_center_pixel = y_center * img_height
    box_width_pixel = width * img_width
    box_height_pixel = height * img_height

    x_min = int(x_center_pixel - box_width_pixel / 2)
    y_min = int(y_center_pixel - box_height_pixel / 2)
    x_max = int(x_center_pixel + box_width_pixel / 2)
    y_max = int(y_center_pixel + box_height_pixel / 2)

    # Giới hạn bbox không vượt ra ngoài ảnh
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(img_width - 1, x_max)
    y_max = min(img_height - 1, y_max)

    return x_min, y_min, x_max, y_max


# =========================
# 9. Lấy tên class
# =========================

def get_class_info(class_id, class_mapping_df):
    """
    Lấy thông tin tên class từ class_id.

    Trả về:
        class_name, class_name_en, class_name_vie
    """
    row = class_mapping_df[class_mapping_df["class_id"] == class_id]

    if len(row) == 0:
        return f"class_{class_id}", f"class_{class_id}", f"class_{class_id}"

    row = row.iloc[0]

    return row["class_name"], row["class_name_en"], row["class_name_vie"]


# =========================
# 10. Tạo metadata
# =========================

def create_metadata(class_mapping_df):
    """
    Tạo metadata cho toàn bộ dataset.

    Mỗi dòng trong metadata tương ứng với một biển báo.
    Nếu một ảnh có nhiều bbox, ảnh đó sẽ tạo nhiều dòng.
    """
    image_paths = find_all_images()

    print(f"[INFO] Tìm thấy {len(image_paths)} ảnh trong {IMAGE_DIR}")

    if len(image_paths) == 0:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh trong {IMAGE_DIR}. "
            f"Hãy kiểm tra lại cấu trúc data/raw/images/"
        )

    metadata_rows = []

    missing_label_count = 0
    unreadable_image_count = 0
    empty_label_count = 0
    total_objects = 0

    for image_path in tqdm(image_paths, desc="Đang tạo metadata"):
        image = cv2.imread(str(image_path))

        if image is None:
            unreadable_image_count += 1
            print(f"[WARNING] Không đọc được ảnh: {image_path}")
            continue

        img_height, img_width = image.shape[:2]

        label_path = find_label_for_image(image_path)

        if label_path is None:
            missing_label_count += 1
            continue

        labels = read_yolo_label(label_path)

        if len(labels) == 0:
            empty_label_count += 1
            continue

        for object_idx, label in enumerate(labels):
            class_id = label["class_id"]

            x_center_norm = label["x_center_norm"]
            y_center_norm = label["y_center_norm"]
            width_norm = label["width_norm"]
            height_norm = label["height_norm"]

            x_min, y_min, x_max, y_max = yolo_to_pixel_bbox(
                x_center_norm,
                y_center_norm,
                width_norm,
                height_norm,
                img_width,
                img_height
            )

            class_name, class_name_en, class_name_vie = get_class_info(
                class_id,
                class_mapping_df
            )

            # Đường dẫn lưu dạng relative để dễ chạy trên máy khác
            image_path_relative = image_path.relative_to(PROJECT_ROOT)
            label_path_relative = label_path.relative_to(PROJECT_ROOT)

            metadata_rows.append({
                "image_id": image_path.stem,
                "object_id": f"{image_path.stem}_{object_idx}",
                "image_path": str(image_path_relative).replace("\\", "/"),
                "label_path": str(label_path_relative).replace("\\", "/"),

                "img_width": img_width,
                "img_height": img_height,

                "class_id": class_id,
                "class_name": class_name,
                "class_name_en": class_name_en,
                "class_name_vie": class_name_vie,

                "x_center_norm": x_center_norm,
                "y_center_norm": y_center_norm,
                "width_norm": width_norm,
                "height_norm": height_norm,

                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,

                "bbox_width": x_max - x_min,
                "bbox_height": y_max - y_min
            })

            total_objects += 1

    metadata_df = pd.DataFrame(metadata_rows)

    metadata_df.to_csv(METADATA_OUTPUT, index=False, encoding="utf-8-sig")

    print("\n========== SUMMARY ==========")
    print(f"Tổng số ảnh tìm thấy: {len(image_paths)}")
    print(f"Số ảnh không đọc được: {unreadable_image_count}")
    print(f"Số ảnh không có label: {missing_label_count}")
    print(f"Số ảnh có label rỗng: {empty_label_count}")
    print(f"Tổng số object/bounding box: {total_objects}")
    print(f"Metadata output: {METADATA_OUTPUT}")
    print("=============================\n")

    return metadata_df


# =========================
# 11. Kiểm tra phân bố class
# =========================

def show_class_distribution(metadata_df):
    """
    In ra số lượng ảnh/object theo từng class.
    """
    if metadata_df.empty:
        print("[WARNING] Metadata rỗng, không thể thống kê class.")
        return

    class_distribution = (
        metadata_df
        .groupby(["class_id", "class_name_vie"])
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
    )

    print("========== CLASS DISTRIBUTION ==========")
    print(class_distribution.to_string(index=False))
    print("========================================\n")


# =========================
# 12. Hàm main
# =========================

def main():
    print("========== PREPARE METADATA ==========")

    create_directories()

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục raw: {RAW_DIR}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục images: {IMAGE_DIR}")

    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục labels: {LABEL_DIR}")

    class_mapping_df = create_class_mapping()
    metadata_df = create_metadata(class_mapping_df)
    show_class_distribution(metadata_df)

    print("[DONE] Hoàn thành tạo metadata.")


if __name__ == "__main__":
    main()