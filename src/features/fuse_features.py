from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# fuse_features.py
#
# Nhiệm vụ:
# - Đọc các feature đã trích xuất:
#   HOG, LBP, Gabor, SIFT nếu có
#
# - Ghép nhiều feature lại với nhau bằng cách concatenate
#
# - Lưu các tổ hợp feature ra outputs/features/
#
# Đây là bước Feature-level Fusion giống ý tưởng của bài báo:
# Dense-SIFT + LBP + Gabor được nối lại thành một vector lớn.
# Trong project này ta sẽ thử:
# HOG + LBP
# HOG + Gabor
# LBP + Gabor
# HOG + LBP + Gabor
# HOG + LBP + Gabor + SIFT nếu có
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"

SPLITS = ["train", "val", "test"]


# =========================
# 2. Danh sách feature có thể dùng
# =========================

FEATURE_FILES = {
    "hog": {
        "train": FEATURE_DIR / "X_train_hog.npy",
        "val": FEATURE_DIR / "X_val_hog.npy",
        "test": FEATURE_DIR / "X_test_hog.npy",
    },
    "lbp": {
        "train": FEATURE_DIR / "X_train_lbp.npy",
        "val": FEATURE_DIR / "X_val_lbp.npy",
        "test": FEATURE_DIR / "X_test_lbp.npy",
    },
    "gabor": {
        "train": FEATURE_DIR / "X_train_gabor.npy",
        "val": FEATURE_DIR / "X_val_gabor.npy",
        "test": FEATURE_DIR / "X_test_gabor.npy",
    },
    "sift": {
        "train": FEATURE_DIR / "X_train_sift.npy",
        "val": FEATURE_DIR / "X_val_sift.npy",
        "test": FEATURE_DIR / "X_test_sift.npy",
    }
}


# =========================
# 3. Các tổ hợp feature cần tạo
# =========================

FEATURE_COMBINATIONS = {
    "hog_lbp": ["hog", "lbp"],
    "hog_gabor": ["hog", "gabor"],
    "lbp_gabor": ["lbp", "gabor"],
    "hog_lbp_gabor": ["hog", "lbp", "gabor"],

    # Tổ hợp này chỉ chạy nếu bạn đã có file SIFT
    "hog_lbp_gabor_sift": ["hog", "lbp", "gabor", "sift"],
}


# =========================
# 4. Tạo thư mục output
# =========================

def create_output_dir():
    """
    Tạo outputs/features nếu chưa tồn tại.
    """
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 5. Kiểm tra file tồn tại
# =========================

def file_exists(file_path):
    """
    Kiểm tra một file có tồn tại hay không.
    """
    return file_path.exists()


# =========================
# 6. Load feature
# =========================

def load_feature(feature_name, split_name):
    """
    Load feature theo tên feature và split.

    Ví dụ:
        feature_name = "hog"
        split_name = "train"

    Sẽ load:
        outputs/features/X_train_hog.npy
    """
    file_path = FEATURE_FILES[feature_name][split_name]

    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file feature: {file_path}")

    X = np.load(file_path)

    return X


# =========================
# 7. Load label
# =========================

def load_label(split_name):
    """
    Load label y_train, y_val, y_test.

    Label thường đã được tạo khi chạy extract_hog.py,
    extract_lbp.py hoặc extract_gabor.py.
    """
    y_path = FEATURE_DIR / f"y_{split_name}.npy"

    if not y_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file label: {y_path}")

    y = np.load(y_path)

    return y


# =========================
# 8. Kiểm tra tổ hợp feature có đủ file không
# =========================

def check_combination_available(feature_list):
    """
    Kiểm tra tổ hợp feature có đủ file train/val/test hay không.

    Ví dụ:
        ["hog", "lbp", "gabor"]

    Cần có:
        X_train_hog.npy, X_val_hog.npy, X_test_hog.npy
        X_train_lbp.npy, X_val_lbp.npy, X_test_lbp.npy
        X_train_gabor.npy, X_val_gabor.npy, X_test_gabor.npy
    """
    missing_files = []

    for feature_name in feature_list:
        for split_name in SPLITS:
            file_path = FEATURE_FILES[feature_name][split_name]

            if not file_path.exists():
                missing_files.append(file_path)

    if len(missing_files) > 0:
        return False, missing_files

    return True, []


# =========================
# 9. Kiểm tra số lượng sample
# =========================

def validate_same_number_of_samples(feature_arrays, feature_names, split_name):
    """
    Kiểm tra các feature có cùng số lượng dòng hay không.

    Ví dụ:
        HOG train có 1000 mẫu
        LBP train cũng phải có 1000 mẫu
        Gabor train cũng phải có 1000 mẫu
    """
    sample_counts = [X.shape[0] for X in feature_arrays]

    if len(set(sample_counts)) != 1:
        info = []

        for name, X in zip(feature_names, feature_arrays):
            info.append(f"{name}: {X.shape}")

        raise ValueError(
            f"Số lượng sample không khớp ở split {split_name}. "
            f"Chi tiết: {info}"
        )


# =========================
# 10. Ghép feature cho một split
# =========================

def fuse_features_for_split(feature_list, split_name):
    """
    Ghép nhiều feature lại cho một split.

    Ví dụ:
        feature_list = ["hog", "lbp", "gabor"]
        split_name = "train"

    Output:
        X_fused = [X_hog | X_lbp | X_gabor]
    """
    feature_arrays = []

    for feature_name in feature_list:
        X = load_feature(feature_name, split_name)

        # Đảm bảo X là 2D: số_mẫu x số_chiều_feature
        if X.ndim != 2:
            raise ValueError(
                f"Feature {feature_name} ở split {split_name} không phải dạng 2D. "
                f"Shape hiện tại: {X.shape}"
            )

        feature_arrays.append(X)

    validate_same_number_of_samples(
        feature_arrays=feature_arrays,
        feature_names=feature_list,
        split_name=split_name
    )

    X_fused = np.concatenate(feature_arrays, axis=1).astype(np.float32)

    return X_fused


# =========================
# 11. Lưu feature đã fuse
# =========================

def save_fused_feature(X_fused, y, combination_name, split_name):
    """
    Lưu feature đã ghép.

    Ví dụ:
        X_train_hog_lbp_gabor.npy
        y_train.npy
    """
    X_output_path = FEATURE_DIR / f"X_{split_name}_{combination_name}.npy"
    y_output_path = FEATURE_DIR / f"y_{split_name}.npy"

    np.save(X_output_path, X_fused)

    # Lưu lại y để đảm bảo đầy đủ file, dù y có thể đã tồn tại
    np.save(y_output_path, y)

    print(f"[SAVE] {X_output_path}")
    print(f"[SAVE] {y_output_path}")


# =========================
# 12. Fuse một tổ hợp feature
# =========================

def process_combination(combination_name, feature_list):
    """
    Xử lý một tổ hợp feature cho cả train, val, test.

    Ví dụ:
        combination_name = "hog_lbp_gabor"
        feature_list = ["hog", "lbp", "gabor"]
    """
    print(f"\n========== FUSE: {combination_name.upper()} ==========")
    print(f"Features: {feature_list}")

    available, missing_files = check_combination_available(feature_list)

    if not available:
        print(f"[SKIP] Bỏ qua tổ hợp {combination_name} vì thiếu file:")

        for file_path in missing_files:
            print(f"       - {file_path}")

        return None

    combination_info = {
        "combination_name": combination_name,
        "features": " + ".join(feature_list)
    }

    for split_name in SPLITS:
        print(f"\n[INFO] Đang fuse split: {split_name}")

        X_fused = fuse_features_for_split(feature_list, split_name)
        y = load_label(split_name)

        if X_fused.shape[0] != y.shape[0]:
            raise ValueError(
                f"Số sample của X và y không khớp ở split {split_name}. "
                f"X shape: {X_fused.shape}, y shape: {y.shape}"
            )

        save_fused_feature(
            X_fused=X_fused,
            y=y,
            combination_name=combination_name,
            split_name=split_name
        )

        combination_info[f"{split_name}_samples"] = X_fused.shape[0]
        combination_info[f"{split_name}_feature_dim"] = X_fused.shape[1]

        print(f"[INFO] X_{split_name}_{combination_name}: {X_fused.shape}")
        print(f"[INFO] y_{split_name}: {y.shape}")

    return combination_info


# =========================
# 13. Tạo file fused mặc định
# =========================

def create_default_fused_files():
    """
    Tạo thêm file mặc định:

        X_train_fused.npy
        X_val_fused.npy
        X_test_fused.npy

    Mặc định dùng tổ hợp:
        HOG + LBP + Gabor

    Lý do:
        Đây là tổ hợp chính, dễ dùng ở bước train model.
    """
    default_combination = "hog_lbp_gabor"

    print("\n========== CREATE DEFAULT FUSED FILES ==========")

    for split_name in SPLITS:
        source_path = FEATURE_DIR / f"X_{split_name}_{default_combination}.npy"
        target_path = FEATURE_DIR / f"X_{split_name}_fused.npy"

        if not source_path.exists():
            print(f"[SKIP] Không tìm thấy {source_path}, không tạo default fused.")
            continue

        X = np.load(source_path)
        np.save(target_path, X)

        print(f"[SAVE] {target_path}")


# =========================
# 14. Lưu thông tin fusion
# =========================

def save_fusion_info(fusion_infos):
    """
    Lưu thông tin các tổ hợp feature đã tạo.
    """
    if len(fusion_infos) == 0:
        print("[WARNING] Không có tổ hợp feature nào được tạo.")
        return

    info_df = pd.DataFrame(fusion_infos)

    output_path = FEATURE_DIR / "feature_fusion_info.csv"
    info_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")


# =========================
# 15. In danh sách feature hiện có
# =========================

def show_available_features():
    """
    In ra các feature đã có trong outputs/features/.
    """
    print("========== AVAILABLE FEATURES ==========")

    for feature_name, split_files in FEATURE_FILES.items():
        status = []

        for split_name, file_path in split_files.items():
            if file_path.exists():
                status.append(f"{split_name}: OK")
            else:
                status.append(f"{split_name}: MISSING")

        print(f"{feature_name}: {', '.join(status)}")

    print("========================================")


# =========================
# 16. Hàm main
# =========================

def main():
    print("========== FUSE FEATURES ==========")

    create_output_dir()
    show_available_features()

    fusion_infos = []

    for combination_name, feature_list in FEATURE_COMBINATIONS.items():
        info = process_combination(combination_name, feature_list)

        if info is not None:
            fusion_infos.append(info)

    save_fusion_info(fusion_infos)
    create_default_fused_files()

    print("\n========== SUMMARY ==========")

    if len(fusion_infos) > 0:
        for info in fusion_infos:
            print(
                f"{info['combination_name']}: "
                f"{info['features']} | "
                f"train_dim={info.get('train_feature_dim', 'N/A')}"
            )
    else:
        print("Không tạo được tổ hợp feature nào.")

    print("=============================")

    print("\n[DONE] Hoàn thành feature fusion.")


if __name__ == "__main__":
    main()