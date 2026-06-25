from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd


# =========================================================
# 05_add_superclass.py
#
# Nhiệm vụ:
# - Đọc class_mapping.csv
# - Tạo nhóm lớn / superclass cho từng class_id
# - Thêm superclass vào:
#   + data/metadata/metadata.csv
#   + data/splits/train.csv
#   + data/splits/val.csv
#   + data/splits/test.csv
#
# - Tạo thêm label superclass cho tầng coarse classification:
#   + outputs/features/y_train_superclass.npy
#   + outputs/features/y_val_superclass.npy
#   + outputs/features/y_test_superclass.npy
#
# Đây là bước rất quan trọng nếu muốn làm giống bài báo:
#
# Ảnh biển báo
# ↓
# Tầng 1: dự đoán nhóm lớn / superclass
# ↓
# Tầng 2: dự đoán class chi tiết trong nhóm đó
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
SPLIT_DIR = DATA_DIR / "splits"

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"

CLASS_MAPPING_PATH = METADATA_DIR / "class_mapping.csv"
METADATA_PATH = METADATA_DIR / "metadata.csv"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

SUPERCLASS_MAPPING_OUTPUT = METADATA_DIR / "superclass_mapping.csv"


# =========================
# 2. Định nghĩa superclass
# =========================
#
# Bạn có thể chỉnh lại nhóm này tùy theo dataset.
#
# Gợi ý:
# - speed_limit: biển tốc độ
# - prohibitory: biển cấm
# - warning: biển cảnh báo / nguy hiểm
# - mandatory: biển hiệu lệnh
# - guide: biển chỉ dẫn
# - other: nhóm khác / chưa xác định
# =========================

SUPERCLASS_ID_MAP = {
    "speed_limit": 0,
    "prohibitory": 1,
    "warning": 2,
    "mandatory": 3,
    "guide": 4,
    "other": 5,
}

SUPERCLASS_NAME_VI = {
    "speed_limit": "Biển tốc độ",
    "prohibitory": "Biển cấm",
    "warning": "Biển nguy hiểm / cảnh báo",
    "mandatory": "Biển hiệu lệnh",
    "guide": "Biển chỉ dẫn",
    "other": "Khác / chưa xác định",
}


# =========================
# 3. Mapping thủ công nếu cần
# =========================
#
# Nếu auto mapping sai, bạn sửa trực tiếp ở đây.
#
# Ví dụ:
# MANUAL_SUPERCLASS_BY_CLASS_ID = {
#     0: "prohibitory",
#     1: "prohibitory",
#     2: "warning",
#     3: "mandatory",
# }
#
# Lưu ý:
# Key là class_id.
# Value phải là một trong:
# speed_limit, prohibitory, warning, mandatory, guide, other
# =========================

MANUAL_SUPERCLASS_BY_CLASS_ID = {
    # Điền thủ công ở đây nếu auto mapping sai.
}


# =========================
# 4. Keyword tự động đoán superclass
# =========================
#
# Code sẽ đọc class_name, class_name_en, class_name_vie
# rồi dùng keyword để đoán nhóm lớn.
#
# Sau khi chạy xong, bạn nên mở:
# data/metadata/superclass_mapping.csv
# để kiểm tra lại.
# =========================

KEYWORDS = {
    "speed_limit": [
        "toc do",
        "speed",
        "speed limit",
        "km/h",
        "gioi han toc do",
        "han che toc do",
        "minimum speed",
        "maximum speed",
    ],

    "prohibitory": [
        "cam",
        "prohibit",
        "prohibited",
        "forbidden",
        "no ",
        "not allowed",
        "stop",
        "dung",
        "do xe",
        "parking prohibited",
        "no parking",
        "no entry",
        "cam vao",
        "cam oto",
        "cam o to",
        "cam xe may",
        "cam re",
        "cam quay dau",
        "cam vuot",
    ],

    "warning": [
        "nguy hiem",
        "canh bao",
        "warning",
        "danger",
        "dangerous",
        "duong tron",
        "duong hep",
        "giao nhau",
        "cong truong",
        "tre em",
        "nguoi di bo",
        "duong sat",
        "deo",
        "doc",
        "vuc",
        "road work",
        "slippery",
        "narrow",
        "intersection",
        "pedestrian",
        "children",
    ],

    "mandatory": [
        "hieu lenh",
        "mandatory",
        "bat buoc",
        "di thang",
        "re trai",
        "re phai",
        "turn left",
        "turn right",
        "go straight",
        "keep left",
        "keep right",
        "vong xuyen",
        "roundabout",
        "huong di",
        "lane",
    ],

    "guide": [
        "chi dan",
        "guide",
        "information",
        "hospital",
        "benh vien",
        "parking",
        "bus",
        "taxi",
        "one way",
        "mot chieu",
        "duong mot chieu",
        "noi do xe",
        "tram",
        "station",
        "direction",
    ],

    "other": [
        "other",
        "unknown",
        "unique",
        "phu",
        "auxiliary",
    ],
}


# =========================
# 5. Hàm xử lý text
# =========================

def normalize_text(text):
    """
    Chuyển text về dạng:
    - chữ thường
    - không dấu tiếng Việt
    - dễ tìm keyword hơn
    """
    if pd.isna(text):
        return ""

    text = str(text).lower().strip()

    text = unicodedata.normalize("NFD", text)
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    text = " ".join(text.split())

    return text


# =========================
# 6. Tạo thư mục cần thiết
# =========================

def create_dirs():
    """
    Tạo các thư mục output nếu chưa có.
    """
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 7. Kiểm tra superclass hợp lệ
# =========================

def validate_superclass_name(superclass):
    """
    Kiểm tra tên superclass có nằm trong SUPERCLASS_ID_MAP không.
    """
    if superclass not in SUPERCLASS_ID_MAP:
        raise ValueError(
            f"Superclass không hợp lệ: {superclass}. "
            f"Chỉ được dùng một trong: {list(SUPERCLASS_ID_MAP.keys())}"
        )


# =========================
# 8. Đoán superclass từ tên class
# =========================

def infer_superclass_from_text(text):
    """
    Dùng keyword để đoán superclass.
    """
    normalized = normalize_text(text)

    # Ưu tiên speed_limit trước vì nhiều biển tốc độ cũng có chữ "cấm" hoặc "hạn chế"
    priority_order = [
        "speed_limit",
        "prohibitory",
        "warning",
        "mandatory",
        "guide",
        "other",
    ]

    for superclass in priority_order:
        for keyword in KEYWORDS[superclass]:
            keyword_norm = normalize_text(keyword)

            if keyword_norm and keyword_norm in normalized:
                return superclass

    return "other"


# =========================
# 9. Đoán superclass cho một dòng class_mapping
# =========================

def infer_superclass_for_row(row):
    """
    Xác định superclass cho một class_id.

    Ưu tiên:
    1. Mapping thủ công trong MANUAL_SUPERCLASS_BY_CLASS_ID
    2. Tự động đoán bằng keyword từ tên class
    3. Nếu không đoán được thì đưa vào other
    """
    class_id = int(row["class_id"])

    if class_id in MANUAL_SUPERCLASS_BY_CLASS_ID:
        superclass = MANUAL_SUPERCLASS_BY_CLASS_ID[class_id]
        validate_superclass_name(superclass)
        return superclass

    text_parts = []

    for col in ["class_name", "class_name_en", "class_name_vie"]:
        if col in row.index:
            text_parts.append(str(row[col]))

    combined_text = " ".join(text_parts)

    superclass = infer_superclass_from_text(combined_text)

    return superclass


# =========================
# 10. Đọc class_mapping.csv
# =========================

def load_class_mapping():
    """
    Đọc data/metadata/class_mapping.csv.
    """
    if not CLASS_MAPPING_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {CLASS_MAPPING_PATH}\n"
            f"Hãy chạy src/01_prepare_metadata.py trước."
        )

    df = pd.read_csv(CLASS_MAPPING_PATH)

    if "class_id" not in df.columns:
        raise ValueError("class_mapping.csv phải có cột class_id.")

    df["class_id"] = df["class_id"].astype(int)

    return df


# =========================
# 11. Tạo superclass mapping
# =========================

def create_superclass_mapping(class_mapping_df):
    """
    Tạo bảng mapping:
    class_id -> superclass -> superclass_id
    """
    df = class_mapping_df.copy()

    df["superclass"] = df.apply(infer_superclass_for_row, axis=1)
    df["superclass_id"] = df["superclass"].map(SUPERCLASS_ID_MAP).astype(int)
    df["superclass_name_vi"] = df["superclass"].map(SUPERCLASS_NAME_VI)

    df.to_csv(SUPERCLASS_MAPPING_OUTPUT, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {SUPERCLASS_MAPPING_OUTPUT}")

    return df


# =========================
# 12. In mapping để kiểm tra
# =========================

def show_superclass_mapping(superclass_mapping_df):
    """
    In ra class_id, tên class và superclass để người dùng kiểm tra.
    """
    print("\n========== SUPERCLASS MAPPING ==========")

    display_cols = ["class_id"]

    for col in ["class_name_vie", "class_name_en", "class_name"]:
        if col in superclass_mapping_df.columns:
            display_cols.append(col)

    display_cols.extend(["superclass", "superclass_id", "superclass_name_vi"])

    print(superclass_mapping_df[display_cols].to_string(index=False))

    print("========================================\n")

    print("========== SUPERCLASS DISTRIBUTION ==========")
    print(
        superclass_mapping_df
        .groupby(["superclass_id", "superclass", "superclass_name_vi"])
        .size()
        .reset_index(name="num_classes")
        .to_string(index=False)
    )
    print("============================================\n")


# =========================
# 13. Thêm superclass vào một dataframe
# =========================

def add_superclass_to_dataframe(df, superclass_mapping_df):
    """
    Thêm superclass vào metadata hoặc split csv.
    """
    if "class_id" not in df.columns:
        raise ValueError("DataFrame cần có cột class_id.")

    df = df.copy()
    df["class_id"] = df["class_id"].astype(int)

    # Xóa cột cũ nếu đã tồn tại để tránh bị trùng sau merge
    cols_to_drop = [
        "superclass",
        "superclass_id",
        "superclass_name_vi",
    ]

    for col in cols_to_drop:
        if col in df.columns:
            df = df.drop(columns=[col])

    mapping_cols = [
        "class_id",
        "superclass",
        "superclass_id",
        "superclass_name_vi",
    ]

    df = df.merge(
        superclass_mapping_df[mapping_cols],
        on="class_id",
        how="left"
    )

    # Nếu class_id nào không map được thì đưa vào other
    df["superclass"] = df["superclass"].fillna("other")
    df["superclass_id"] = df["superclass_id"].fillna(SUPERCLASS_ID_MAP["other"]).astype(int)
    df["superclass_name_vi"] = df["superclass_name_vi"].fillna(SUPERCLASS_NAME_VI["other"])

    return df


# =========================
# 14. Cập nhật một file csv
# =========================

def update_csv_with_superclass(csv_path, superclass_mapping_df):
    """
    Cập nhật một file csv bằng cách thêm superclass.
    """
    if not csv_path.exists():
        print(f"[SKIP] Không tìm thấy file: {csv_path}")
        return None

    df = pd.read_csv(csv_path)

    if df.empty:
        print(f"[WARNING] File rỗng: {csv_path}")
        return None

    updated_df = add_superclass_to_dataframe(df, superclass_mapping_df)

    updated_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"[UPDATE] {csv_path}")

    return updated_df


# =========================
# 15. Cập nhật metadata và split csv
# =========================

def update_metadata_and_splits(superclass_mapping_df):
    """
    Cập nhật:
    - metadata.csv
    - train.csv
    - val.csv
    - test.csv
    """
    print("\n========== UPDATE METADATA AND SPLITS ==========")

    updated_files = {}

    metadata_df = update_csv_with_superclass(METADATA_PATH, superclass_mapping_df)
    if metadata_df is not None:
        updated_files["metadata"] = metadata_df

    train_df = update_csv_with_superclass(TRAIN_CSV, superclass_mapping_df)
    if train_df is not None:
        updated_files["train"] = train_df

    val_df = update_csv_with_superclass(VAL_CSV, superclass_mapping_df)
    if val_df is not None:
        updated_files["val"] = val_df

    test_df = update_csv_with_superclass(TEST_CSV, superclass_mapping_df)
    if test_df is not None:
        updated_files["test"] = test_df

    print("================================================\n")

    return updated_files


# =========================
# 16. Cập nhật metadata của feature nếu có
# =========================

def update_feature_metadata_files(superclass_mapping_df):
    """
    Nếu đã chạy extract_hog.py, extract_lbp.py, extract_gabor.py
    thì trong outputs/features/ có thể có các file metadata như:

    train_hog_metadata.csv
    val_hog_metadata.csv
    test_hog_metadata.csv

    Hàm này sẽ thêm superclass vào các file đó để dùng cho train coarse.
    """
    print("\n========== UPDATE FEATURE METADATA FILES ==========")

    feature_names = ["hog", "lbp", "gabor", "sift"]

    for split_name in ["train", "val", "test"]:
        for feature_name in feature_names:
            csv_path = FEATURE_DIR / f"{split_name}_{feature_name}_metadata.csv"

            if csv_path.exists():
                update_csv_with_superclass(csv_path, superclass_mapping_df)

    print("===================================================\n")


# =========================
# 17. Tạo y_superclass.npy
# =========================

def create_superclass_label_array_for_split(split_name):
    """
    Tạo y_train_superclass.npy, y_val_superclass.npy, y_test_superclass.npy.

    Ưu tiên đọc từ:
    outputs/features/train_hog_metadata.csv

    Vì file này khớp với thứ tự X_train_hog.npy.

    Nếu không có thì đọc từ:
    data/splits/train.csv
    """
    feature_metadata_path = FEATURE_DIR / f"{split_name}_hog_metadata.csv"
    split_csv_path = SPLIT_DIR / f"{split_name}.csv"

    if feature_metadata_path.exists():
        source_path = feature_metadata_path
    else:
        source_path = split_csv_path

    if not source_path.exists():
        print(f"[SKIP] Không tìm thấy nguồn để tạo y_{split_name}_superclass.npy")
        return

    df = pd.read_csv(source_path)

    if "superclass_id" not in df.columns:
        print(f"[WARNING] File chưa có superclass_id: {source_path}")
        return

    y_superclass = df["superclass_id"].astype(int).to_numpy(dtype=np.int64)

    output_path = FEATURE_DIR / f"y_{split_name}_superclass.npy"
    np.save(output_path, y_superclass)

    print(f"[SAVE] {output_path} | shape={y_superclass.shape}")


def create_superclass_label_arrays():
    """
    Tạo y superclass cho train/val/test.
    """
    print("\n========== CREATE SUPERCLASS LABEL ARRAYS ==========")

    for split_name in ["train", "val", "test"]:
        create_superclass_label_array_for_split(split_name)

    print("====================================================\n")


# =========================
# 18. Kiểm tra shape giữa X và y_superclass
# =========================

def check_feature_and_superclass_label_shapes():
    """
    Kiểm tra nhanh:
    X_train_hog.npy có bao nhiêu dòng
    y_train_superclass.npy có bao nhiêu dòng

    Nếu số dòng khác nhau thì cần kiểm tra lại.
    """
    print("\n========== CHECK FEATURE AND SUPERCLASS SHAPES ==========")

    feature_candidates = [
        "hog",
        "lbp",
        "gabor",
        "fused",
        "hog_lbp_gabor",
    ]

    for split_name in ["train", "val", "test"]:
        y_path = FEATURE_DIR / f"y_{split_name}_superclass.npy"

        if not y_path.exists():
            print(f"[SKIP] Chưa có {y_path}")
            continue

        y = np.load(y_path)

        print(f"\nSplit: {split_name}")
        print(f"y_{split_name}_superclass: {y.shape}")

        for feature_name in feature_candidates:
            x_path = FEATURE_DIR / f"X_{split_name}_{feature_name}.npy"

            if x_path.exists():
                X = np.load(x_path, mmap_mode="r")

                status = "OK" if X.shape[0] == y.shape[0] else "MISMATCH"

                print(f"X_{split_name}_{feature_name}: {X.shape} -> {status}")

    print("=========================================================\n")


# =========================
# 19. In class chưa chắc chắn
# =========================

def show_classes_in_other(superclass_mapping_df):
    """
    In ra các class bị đưa vào other.
    Những class này nên được kiểm tra thủ công.
    """
    other_df = superclass_mapping_df[superclass_mapping_df["superclass"] == "other"]

    if other_df.empty:
        print("[INFO] Không có class nào bị đưa vào nhóm other.")
        return

    print("\n========== CLASSES IN OTHER ==========")

    display_cols = ["class_id"]

    for col in ["class_name_vie", "class_name_en", "class_name"]:
        if col in other_df.columns:
            display_cols.append(col)

    display_cols.extend(["superclass", "superclass_id"])

    print(other_df[display_cols].to_string(index=False))

    print("======================================\n")
    print(
        "[NOTE] Các class ở nhóm other nên được kiểm tra lại. "
        "Nếu bị phân sai, hãy sửa MANUAL_SUPERCLASS_BY_CLASS_ID ở đầu file rồi chạy lại."
    )


# =========================
# 20. Hàm main
# =========================

def main():
    print("========== ADD SUPERCLASS ==========")

    create_dirs()

    class_mapping_df = load_class_mapping()

    superclass_mapping_df = create_superclass_mapping(class_mapping_df)

    show_superclass_mapping(superclass_mapping_df)
    show_classes_in_other(superclass_mapping_df)

    update_metadata_and_splits(superclass_mapping_df)
    update_feature_metadata_files(superclass_mapping_df)

    create_superclass_label_arrays()
    check_feature_and_superclass_label_shapes()

    print("[DONE] Hoàn thành thêm superclass.")


if __name__ == "__main__":
    main()