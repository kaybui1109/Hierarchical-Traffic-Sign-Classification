from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


# =========================================================
# plot_confusion_matrix.py
#
# Nhiệm vụ:
# - Đọc các confusion matrix dạng .csv trong outputs/metrics/
# - Vẽ confusion matrix thành ảnh .png
# - Lưu vào outputs/figures/
#
# Các loại confusion matrix có thể vẽ:
# - Direct baseline
# - Coarse SVM
# - Fine classifiers
# - Hierarchical
# - SVM + RF Fusion
#
# Output:
# - outputs/figures/*.png
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

CLASS_MAPPING_PATH = METADATA_DIR / "class_mapping.csv"
SUPERCLASS_MAPPING_PATH = METADATA_DIR / "superclass_mapping.csv"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. Các pattern confusion matrix
# =========================

CONFUSION_MATRIX_PATTERNS = [
    "*confusion_matrix.csv"
]


# =========================
# 3. Đọc class mapping nếu có
# =========================

def load_class_mapping():
    """
    Đọc class_mapping.csv để map class_id sang tên class.
    Nếu không có file thì trả về dict rỗng.
    """
    if not CLASS_MAPPING_PATH.exists():
        print(f"[WARNING] Không tìm thấy {CLASS_MAPPING_PATH}")
        return {}

    df = pd.read_csv(CLASS_MAPPING_PATH)

    if "class_id" not in df.columns:
        return {}

    class_name_col = None

    for col in ["class_name_vie", "class_name_en", "class_name"]:
        if col in df.columns:
            class_name_col = col
            break

    if class_name_col is None:
        return {}

    mapping = {}

    for _, row in df.iterrows():
        class_id = int(row["class_id"])
        class_name = str(row[class_name_col])
        mapping[class_id] = class_name

    return mapping


def load_superclass_mapping():
    """
    Đọc superclass_mapping.csv để map superclass_id sang tên nhóm lớn.
    Nếu không có file thì dùng mapping mặc định.
    """
    default_mapping = {
        0: "speed_limit",
        1: "prohibitory",
        2: "warning",
        3: "mandatory",
        4: "guide",
        5: "other",
    }

    if not SUPERCLASS_MAPPING_PATH.exists():
        return default_mapping

    df = pd.read_csv(SUPERCLASS_MAPPING_PATH)

    if "superclass_id" not in df.columns:
        return default_mapping

    mapping = {}

    if "superclass_name_vi" in df.columns:
        for _, row in df.iterrows():
            sid = int(row["superclass_id"])
            name = str(row["superclass_name_vi"])
            mapping[sid] = name

    elif "superclass" in df.columns:
        for _, row in df.iterrows():
            sid = int(row["superclass_id"])
            name = str(row["superclass"])
            mapping[sid] = name

    if len(mapping) == 0:
        return default_mapping

    return mapping


# =========================
# 4. Tìm các file confusion matrix
# =========================

def find_confusion_matrix_files():
    """
    Tìm tất cả file confusion matrix trong outputs/metrics/.
    """
    files = []

    for pattern in CONFUSION_MATRIX_PATTERNS:
        files.extend(METRIC_DIR.glob(pattern))

    files = sorted(list(set(files)))

    return files


# =========================
# 5. Đọc confusion matrix csv
# =========================

def read_confusion_matrix_csv(csv_path):
    """
    Đọc confusion matrix từ csv.

    Có 2 dạng file:
    1. Có index label:
       ,class_0,class_1
       class_0,10,2
       class_1,1,9

    2. Không có index:
       0,1,2
       5,0,1
       0,8,2

    Hàm này cố gắng xử lý cả hai dạng.
    """
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"File rỗng: {csv_path}")

    # Trường hợp có cột index kiểu Unnamed: 0
    first_col = df.columns[0]

    if str(first_col).startswith("Unnamed"):
        labels = df[first_col].astype(str).tolist()
        matrix_df = df.drop(columns=[first_col])
        matrix = matrix_df.to_numpy(dtype=float)
        return matrix, labels

    # Trường hợp số cột = số dòng + 1, có thể cột đầu là index
    if df.shape[1] == df.shape[0] + 1:
        possible_index_col = df.columns[0]

        try:
            matrix_candidate = df.drop(columns=[possible_index_col]).to_numpy(dtype=float)
            labels = df[possible_index_col].astype(str).tolist()
            return matrix_candidate, labels
        except Exception:
            pass

    # Trường hợp không có index, chỉ có matrix số
    try:
        matrix = df.to_numpy(dtype=float)
        labels = [str(i) for i in range(matrix.shape[0])]
        return matrix, labels
    except Exception as e:
        raise ValueError(f"Không đọc được confusion matrix từ {csv_path}: {e}")


# =========================
# 6. Chuẩn hóa confusion matrix theo hàng
# =========================

def normalize_confusion_matrix(matrix):
    """
    Normalize confusion matrix theo từng hàng.

    Ý nghĩa:
    - Mỗi hàng là true label.
    - Normalize giúp xem mỗi class bị nhầm sang class nào theo tỉ lệ.
    """
    matrix = matrix.astype(float)

    row_sums = matrix.sum(axis=1, keepdims=True)

    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0
    )

    return normalized


# =========================
# 7. Rút gọn label nếu quá dài
# =========================

def shorten_label(label, max_len=22):
    """
    Rút gọn label để hình không bị quá chật.
    """
    label = str(label)

    if len(label) <= max_len:
        return label

    return label[:max_len - 3] + "..."


# =========================
# 8. Xác định loại confusion matrix
# =========================

def infer_matrix_type(csv_path):
    """
    Dựa vào tên file để đoán loại confusion matrix.
    """
    name = csv_path.stem.lower()

    if "superclass" in name:
        return "superclass"

    if "coarse" in name:
        return "superclass"

    return "class"


# =========================
# 9. Map label sang tên class nếu có
# =========================

def map_labels(labels, matrix_type, class_mapping, superclass_mapping):
    """
    Map label id sang tên class hoặc superclass.
    """
    mapped_labels = []

    for label in labels:
        label_str = str(label)

        try:
            label_id = int(float(label_str))
        except Exception:
            mapped_labels.append(shorten_label(label_str))
            continue

        if matrix_type == "superclass":
            mapped_name = superclass_mapping.get(label_id, label_str)
        else:
            mapped_name = class_mapping.get(label_id, label_str)

        mapped_labels.append(shorten_label(mapped_name))

    return mapped_labels


# =========================
# 10. Tạo title từ tên file
# =========================

def make_plot_title(csv_path, normalized=False):
    """
    Tạo tiêu đề hình từ tên file.
    """
    stem = csv_path.stem

    title = stem.replace("_", " ").title()

    if normalized:
        title += " - Normalized"

    return title


# =========================
# 11. Tính kích thước hình
# =========================

def calculate_figsize(num_labels):
    """
    Tự động tính kích thước hình dựa trên số class.
    """
    if num_labels <= 6:
        return (8, 6)

    if num_labels <= 15:
        return (12, 10)

    if num_labels <= 30:
        return (16, 14)

    return (22, 20)


# =========================
# 12. Chọn có annotate số lên ô không
# =========================

def should_annotate(num_labels):
    """
    Nếu quá nhiều class thì không annotate số lên từng ô,
    vì hình sẽ rất rối.
    """
    return num_labels <= 20


# =========================
# 13. Vẽ confusion matrix
# =========================

def plot_confusion_matrix(
    matrix,
    labels,
    title,
    output_path,
    normalized=False
):
    """
    Vẽ và lưu confusion matrix.
    """
    num_labels = len(labels)

    figsize = calculate_figsize(num_labels)
    annotate = should_annotate(num_labels)

    plt.figure(figsize=figsize)

    if normalized:
        fmt = ".2f"
        data = matrix
        cbar_label = "Ratio"
    else:
        fmt = ".0f"
        data = matrix
        cbar_label = "Count"

    ax = sns.heatmap(
        data,
        annot=annotate,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        cbar_kws={"label": cbar_label},
        linewidths=0.3,
        linecolor="lightgray"
    )

    ax.set_title(title, fontsize=14, pad=14)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[SAVE] {output_path}")


# =========================
# 14. Vẽ một file confusion matrix
# =========================

def process_one_confusion_matrix(csv_path, class_mapping, superclass_mapping):
    """
    Đọc và vẽ một file confusion matrix.
    """
    print(f"\n========== PLOT CONFUSION MATRIX ==========")
    print(f"[LOAD] {csv_path}")

    matrix, labels = read_confusion_matrix_csv(csv_path)

    if matrix.shape[0] != matrix.shape[1]:
        print(f"[SKIP] Matrix không vuông: {csv_path} | shape={matrix.shape}")
        return None

    if len(labels) != matrix.shape[0]:
        labels = [str(i) for i in range(matrix.shape[0])]

    matrix_type = infer_matrix_type(csv_path)

    mapped_labels = map_labels(
        labels=labels,
        matrix_type=matrix_type,
        class_mapping=class_mapping,
        superclass_mapping=superclass_mapping
    )

    # File ảnh count matrix
    output_count_path = FIGURE_DIR / f"{csv_path.stem}.png"

    plot_confusion_matrix(
        matrix=matrix,
        labels=mapped_labels,
        title=make_plot_title(csv_path, normalized=False),
        output_path=output_count_path,
        normalized=False
    )

    # File ảnh normalized matrix
    normalized_matrix = normalize_confusion_matrix(matrix)

    output_norm_path = FIGURE_DIR / f"{csv_path.stem}_normalized.png"

    plot_confusion_matrix(
        matrix=normalized_matrix,
        labels=mapped_labels,
        title=make_plot_title(csv_path, normalized=True),
        output_path=output_norm_path,
        normalized=True
    )

    info = {
        "source_csv": str(csv_path),
        "matrix_type": matrix_type,
        "matrix_shape": str(matrix.shape),
        "count_figure": str(output_count_path),
        "normalized_figure": str(output_norm_path),
    }

    return info


# =========================
# 15. Lưu summary các hình đã tạo
# =========================

def save_plot_summary(plot_infos):
    """
    Lưu danh sách các hình đã tạo.
    """
    if len(plot_infos) == 0:
        print("[WARNING] Không có hình nào được tạo.")
        return

    summary_df = pd.DataFrame(plot_infos)

    output_path = FIGURE_DIR / "confusion_matrix_figures_summary.csv"
    summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")


# =========================
# 16. In gợi ý hình nên đưa vào slide
# =========================

def print_recommended_figures():
    """
    In ra các hình nên đưa vào slide/report.
    """
    print("\n========== RECOMMENDED FIGURES FOR REPORT ==========")

    recommended_keywords = [
        "direct_baseline",
        "hierarchical_test_class_confusion_matrix",
        "fusion_svm_rf_test_class_confusion_matrix",
        "coarse",
        "superclass",
    ]

    png_files = sorted(FIGURE_DIR.glob("*.png"))

    recommended = []

    for png_path in png_files:
        name = png_path.name.lower()

        for keyword in recommended_keywords:
            if keyword in name:
                recommended.append(png_path)
                break

    if len(recommended) == 0:
        print("Chưa tìm thấy hình gợi ý.")
        return

    for path in recommended[:15]:
        print(f"- {path}")

    print("====================================================\n")


# =========================
# 17. Hàm main
# =========================

def main():
    print("========== PLOT CONFUSION MATRICES ==========")

    if not METRIC_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {METRIC_DIR}")

    class_mapping = load_class_mapping()
    superclass_mapping = load_superclass_mapping()

    confusion_files = find_confusion_matrix_files()

    if len(confusion_files) == 0:
        print(f"[WARNING] Không tìm thấy file confusion matrix trong {METRIC_DIR}")
        return

    print(f"[INFO] Tìm thấy {len(confusion_files)} file confusion matrix.")

    plot_infos = []

    for csv_path in confusion_files:
        try:
            info = process_one_confusion_matrix(
                csv_path=csv_path,
                class_mapping=class_mapping,
                superclass_mapping=superclass_mapping
            )

            if info is not None:
                plot_infos.append(info)

        except Exception as e:
            print(f"[ERROR] Lỗi khi vẽ {csv_path}: {e}")
            continue

    save_plot_summary(plot_infos)
    print_recommended_figures()

    print("[DONE] Hoàn thành vẽ confusion matrix.")


if __name__ == "__main__":
    main()