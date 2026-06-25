from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

'''
compare_experiments.py
→ gom toàn bộ kết quả lại để so sánh.

evaluate_model.py
→ tạo bảng đánh giá gọn, chọn model tốt nhất, tạo report cuối.

'''
# =========================================================
# evaluate_model.py
#
# Nhiệm vụ:
# - Đọc toàn bộ kết quả đã tạo trong outputs/metrics/
# - Tạo bảng đánh giá cuối cùng cho project
# - Chọn model tốt nhất theo Macro-F1
# - So sánh:
#   1. Feature extraction
#   2. Model truyền thống
#   3. Direct vs Hierarchical vs Fusion
#
# Output:
# - outputs/metrics/evaluation_feature_comparison.csv
# - outputs/metrics/evaluation_model_comparison.csv
# - outputs/metrics/evaluation_approach_comparison.csv
# - outputs/metrics/evaluation_best_overall.csv
# - outputs/reports/evaluation_summary_report.md
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

METRIC_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. File input
# =========================

DIRECT_RESULTS_PATH = METRIC_DIR / "direct_baseline_results.csv"
COARSE_RESULTS_PATH = METRIC_DIR / "coarse_svm_results.csv"
FINE_RESULTS_PATH = METRIC_DIR / "fine_classifiers_results.csv"
HIERARCHICAL_RESULTS_PATH = METRIC_DIR / "hierarchical_results.csv"
FUSION_RESULTS_PATH = METRIC_DIR / "fusion_svm_rf_results.csv"

HIERARCHICAL_TEST_PRED_PATH = REPORT_DIR / "hierarchical_test_predictions.csv"
FUSION_TEST_PRED_PATH = REPORT_DIR / "fusion_svm_rf_test_predictions.csv"


# =========================
# 3. File output
# =========================

FEATURE_COMPARISON_OUTPUT = METRIC_DIR / "evaluation_feature_comparison.csv"
MODEL_COMPARISON_OUTPUT = METRIC_DIR / "evaluation_model_comparison.csv"
APPROACH_COMPARISON_OUTPUT = METRIC_DIR / "evaluation_approach_comparison.csv"
BEST_OVERALL_OUTPUT = METRIC_DIR / "evaluation_best_overall.csv"
EVALUATION_REPORT_OUTPUT = REPORT_DIR / "evaluation_summary_report.md"


# =========================
# 4. Đọc CSV an toàn
# =========================

def safe_read_csv(path):
    """
    Đọc file CSV nếu tồn tại.
    Nếu không tồn tại thì trả về DataFrame rỗng.
    """
    if not path.exists():
        print(f"[SKIP] Không tìm thấy file: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    if df.empty:
        print(f"[WARNING] File rỗng: {path}")
        return pd.DataFrame()

    print(f"[LOAD] {path} | shape={df.shape}")

    return df


# =========================
# 5. Format số
# =========================

def safe_float(value):
    """
    Chuyển giá trị sang float an toàn.
    """
    try:
        if pd.isna(value):
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def format_metric(value):
    """
    Format metric để ghi report.
    """
    value = safe_float(value)

    if np.isnan(value):
        return "N/A"

    return f"{value:.4f}"


# =========================
# 6. Chuẩn hóa direct baseline
# =========================

def normalize_direct_results():
    """
    Chuẩn hóa kết quả direct baseline thành format chung.
    """
    df = safe_read_csv(DIRECT_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "approach": "Direct Baseline",
            "stage": "Direct",
            "feature_set": row.get("feature_set", "unknown"),
            "model": row.get("model", "unknown"),
            "split": "test",
            "accuracy": row.get("test_accuracy", np.nan),
            "macro_f1": row.get("test_macro_f1", np.nan),
            "weighted_f1": row.get("test_weighted_f1", np.nan),
            "roc_auc": row.get("test_roc_auc_macro_ovr", np.nan),
            "train_time_sec": row.get("train_time_sec", np.nan),
            "predict_time_sec": row.get("test_predict_time_sec", np.nan),
            "feature_dim": row.get("feature_dim", np.nan),
            "num_classes": row.get("num_classes", np.nan),
            "note": "Phân loại trực tiếp từ feature sang class_id"
        })

    return pd.DataFrame(rows)


# =========================
# 7. Chuẩn hóa coarse SVM
# =========================

def normalize_coarse_results():
    """
    Chuẩn hóa kết quả coarse SVM.
    Coarse chỉ đánh giá tầng phân loại superclass.
    """
    df = safe_read_csv(COARSE_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "approach": "Coarse SVM",
            "stage": "Superclass",
            "feature_set": row.get("feature_set", "hog"),
            "model": row.get("model", "unknown"),
            "split": "test",
            "accuracy": row.get("test_accuracy", np.nan),
            "macro_f1": row.get("test_macro_f1", np.nan),
            "weighted_f1": row.get("test_weighted_f1", np.nan),
            "roc_auc": row.get("test_roc_auc_macro_ovr", np.nan),
            "train_time_sec": row.get("train_time_sec", np.nan),
            "predict_time_sec": row.get("test_predict_time_sec", np.nan),
            "feature_dim": row.get("feature_dim", np.nan),
            "num_classes": row.get("num_superclasses", np.nan),
            "note": "Tầng 1 phân loại nhóm lớn / superclass"
        })

    return pd.DataFrame(rows)


# =========================
# 8. Chuẩn hóa hierarchical
# =========================

def normalize_hierarchical_results():
    """
    Chuẩn hóa kết quả hierarchical.
    """
    df = safe_read_csv(HIERARCHICAL_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "approach": "Hierarchical",
            "stage": "Coarse to Fine",
            "feature_set": "Coarse: HOG | Fine: HOG + LBP + Gabor",
            "model": "Best Coarse + Best Fine",
            "split": row.get("split", "unknown"),
            "accuracy": row.get("class_accuracy", np.nan),
            "macro_f1": row.get("class_macro_f1", np.nan),
            "weighted_f1": row.get("class_weighted_f1", np.nan),
            "roc_auc": row.get("class_roc_auc_macro_ovr", np.nan),
            "train_time_sec": np.nan,
            "predict_time_sec": row.get("total_predict_time_sec", np.nan),
            "feature_dim": np.nan,
            "num_classes": row.get("num_classes", np.nan),
            "superclass_accuracy": row.get("superclass_accuracy", np.nan),
            "superclass_macro_f1": row.get("superclass_macro_f1", np.nan),
            "note": "Phân loại phân cấp: dự đoán superclass trước, class chi tiết sau"
        })

    return pd.DataFrame(rows)


# =========================
# 9. Chuẩn hóa fusion SVM + RF
# =========================

def normalize_fusion_results():
    """
    Chuẩn hóa kết quả hierarchical + SVM/RF fusion.
    """
    df = safe_read_csv(FUSION_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "approach": "Hierarchical + SVM/RF Fusion",
            "stage": "Coarse to Fine + Classifier Fusion",
            "feature_set": "Coarse: HOG | Fine: HOG + LBP + Gabor",
            "model": "Coarse SVM + Fine SVM/RF Fusion",
            "split": row.get("split", "unknown"),
            "accuracy": row.get("class_accuracy", np.nan),
            "macro_f1": row.get("class_macro_f1", np.nan),
            "weighted_f1": row.get("class_weighted_f1", np.nan),
            "roc_auc": row.get("class_roc_auc_macro_ovr", np.nan),
            "train_time_sec": np.nan,
            "predict_time_sec": row.get("total_predict_time_sec", np.nan),
            "feature_dim": np.nan,
            "num_classes": row.get("num_classes", np.nan),
            "superclass_accuracy": row.get("superclass_accuracy", np.nan),
            "superclass_macro_f1": row.get("superclass_macro_f1", np.nan),
            "note": "Phân loại phân cấp kết hợp SVM và Random Forest ở tầng fine"
        })

    return pd.DataFrame(rows)


# =========================
# 10. Tạo bảng tổng hợp chung
# =========================

def create_all_results_table():
    """
    Gộp toàn bộ kết quả thành một bảng chung.
    """
    dfs = [
        normalize_direct_results(),
        normalize_coarse_results(),
        normalize_hierarchical_results(),
        normalize_fusion_results()
    ]

    dfs = [df for df in dfs if not df.empty]

    if len(dfs) == 0:
        print("[WARNING] Không có kết quả nào để đánh giá.")
        return pd.DataFrame()

    all_results = pd.concat(dfs, ignore_index=True)

    all_results["accuracy"] = all_results["accuracy"].apply(safe_float)
    all_results["macro_f1"] = all_results["macro_f1"].apply(safe_float)
    all_results["roc_auc"] = all_results["roc_auc"].apply(safe_float)

    return all_results


# =========================
# 11. So sánh feature
# =========================

def create_feature_comparison(all_results):
    """
    Tạo bảng so sánh feature dựa trên direct baseline.

    Mục tiêu:
    - Xem HOG, LBP, Gabor, HOG+LBP+Gabor feature nào tốt hơn.
    """
    direct_df = all_results[
        (all_results["approach"] == "Direct Baseline") &
        (all_results["split"] == "test")
    ].copy()

    if direct_df.empty:
        print("[WARNING] Không có direct baseline để so sánh feature.")
        return pd.DataFrame()

    direct_df = direct_df.sort_values(
        by=["feature_set", "macro_f1", "accuracy"],
        ascending=[True, False, False]
    )

    best_by_feature = (
        direct_df
        .groupby("feature_set", as_index=False)
        .first()
        .sort_values(by=["macro_f1", "accuracy"], ascending=False)
    )

    best_by_feature.to_csv(
        FEATURE_COMPARISON_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SAVE] {FEATURE_COMPARISON_OUTPUT}")

    return best_by_feature


# =========================
# 12. So sánh model
# =========================

def create_model_comparison(all_results):
    """
    Tạo bảng so sánh model dựa trên direct baseline.

    Mục tiêu:
    - Xem Linear SVM, RBF SVM, Random Forest, KNN, Logistic model nào tốt hơn.
    """
    direct_df = all_results[
        (all_results["approach"] == "Direct Baseline") &
        (all_results["split"] == "test")
    ].copy()

    if direct_df.empty:
        print("[WARNING] Không có direct baseline để so sánh model.")
        return pd.DataFrame()

    direct_df = direct_df.sort_values(
        by=["model", "macro_f1", "accuracy"],
        ascending=[True, False, False]
    )

    best_by_model = (
        direct_df
        .groupby("model", as_index=False)
        .first()
        .sort_values(by=["macro_f1", "accuracy"], ascending=False)
    )

    best_by_model.to_csv(
        MODEL_COMPARISON_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SAVE] {MODEL_COMPARISON_OUTPUT}")

    return best_by_model


# =========================
# 13. So sánh approach
# =========================

def create_approach_comparison(all_results):
    """
    Tạo bảng so sánh các hướng chính:
    - Direct baseline tốt nhất
    - Coarse SVM tốt nhất
    - Hierarchical
    - Hierarchical + SVM/RF Fusion
    """
    rows = []

    # Best direct baseline
    direct_df = all_results[
        (all_results["approach"] == "Direct Baseline") &
        (all_results["split"] == "test")
    ].copy()

    if not direct_df.empty:
        best_direct = direct_df.sort_values(
            by=["macro_f1", "accuracy"],
            ascending=False
        ).iloc[0]

        rows.append(best_direct.to_dict())

    # Best coarse SVM
    coarse_df = all_results[
        (all_results["approach"] == "Coarse SVM") &
        (all_results["split"] == "test")
    ].copy()

    if not coarse_df.empty:
        best_coarse = coarse_df.sort_values(
            by=["macro_f1", "accuracy"],
            ascending=False
        ).iloc[0]

        rows.append(best_coarse.to_dict())

    # Hierarchical test
    hierarchical_df = all_results[
        (all_results["approach"] == "Hierarchical") &
        (all_results["split"] == "test")
    ].copy()

    if not hierarchical_df.empty:
        rows.append(hierarchical_df.iloc[0].to_dict())

    # Fusion test
    fusion_df = all_results[
        (all_results["approach"] == "Hierarchical + SVM/RF Fusion") &
        (all_results["split"] == "test")
    ].copy()

    if not fusion_df.empty:
        rows.append(fusion_df.iloc[0].to_dict())

    if len(rows) == 0:
        print("[WARNING] Không có approach nào để so sánh.")
        return pd.DataFrame()

    approach_df = pd.DataFrame(rows)

    approach_df = approach_df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False
    )

    approach_df.to_csv(
        APPROACH_COMPARISON_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SAVE] {APPROACH_COMPARISON_OUTPUT}")

    return approach_df


# =========================
# 14. Chọn best overall
# =========================

def create_best_overall(approach_df):
    """
    Chọn model tốt nhất tổng thể dựa trên Macro-F1.
    """
    if approach_df.empty:
        return pd.DataFrame()

    best_df = approach_df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False
    ).head(1)

    best_df.to_csv(
        BEST_OVERALL_OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SAVE] {BEST_OVERALL_OUTPUT}")

    return best_df


# =========================
# 15. Re-evaluate từ prediction file
# =========================

def evaluate_prediction_csv(prediction_csv_path, name):
    """
    Tính lại metric từ file prediction csv nếu có.

    File prediction cần có:
    - true_class_id
    - pred_class_id
    - true_superclass_id
    - pred_superclass_id
    """
    if not prediction_csv_path.exists():
        print(f"[SKIP] Không tìm thấy prediction file: {prediction_csv_path}")
        return None

    df = pd.read_csv(prediction_csv_path)

    required_cols = [
        "true_class_id",
        "pred_class_id",
        "true_superclass_id",
        "pred_superclass_id"
    ]

    for col in required_cols:
        if col not in df.columns:
            print(f"[SKIP] {prediction_csv_path} thiếu cột {col}")
            return None

    y_true = df["true_class_id"].astype(int)
    y_pred = df["pred_class_id"].astype(int)

    y_true_super = df["true_superclass_id"].astype(int)
    y_pred_super = df["pred_superclass_id"].astype(int)

    result = {
        "name": name,
        "class_accuracy": accuracy_score(y_true, y_pred),
        "class_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "class_weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "superclass_accuracy": accuracy_score(y_true_super, y_pred_super),
        "superclass_macro_f1": f1_score(
            y_true_super,
            y_pred_super,
            average="macro",
            zero_division=0
        ),
        "num_samples": len(df)
    }

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = REPORT_DIR / f"{name}_recomputed_classification_report.csv"
    report_df.to_csv(report_path, encoding="utf-8-sig")

    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm)

    cm_path = METRIC_DIR / f"{name}_recomputed_confusion_matrix.csv"
    cm_df.to_csv(cm_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {report_path}")
    print(f"[SAVE] {cm_path}")

    return result


def recompute_prediction_metrics():
    """
    Tính lại metric từ các file prediction nếu có.
    """
    results = []

    hierarchical_result = evaluate_prediction_csv(
        HIERARCHICAL_TEST_PRED_PATH,
        "hierarchical_test"
    )

    if hierarchical_result is not None:
        results.append(hierarchical_result)

    fusion_result = evaluate_prediction_csv(
        FUSION_TEST_PRED_PATH,
        "fusion_svm_rf_test"
    )

    if fusion_result is not None:
        results.append(fusion_result)

    if len(results) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    output_path = METRIC_DIR / "evaluation_recomputed_prediction_metrics.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")

    return df


# =========================
# 16. Tính improvement
# =========================

def calculate_improvement(base_row, target_row):
    """
    Tính cải thiện giữa 2 dòng kết quả.
    """
    if base_row is None or target_row is None:
        return {
            "accuracy_diff": np.nan,
            "macro_f1_diff": np.nan,
            "roc_auc_diff": np.nan
        }

    base_acc = safe_float(base_row.get("accuracy", np.nan))
    target_acc = safe_float(target_row.get("accuracy", np.nan))

    base_f1 = safe_float(base_row.get("macro_f1", np.nan))
    target_f1 = safe_float(target_row.get("macro_f1", np.nan))

    base_auc = safe_float(base_row.get("roc_auc", np.nan))
    target_auc = safe_float(target_row.get("roc_auc", np.nan))

    return {
        "accuracy_diff": target_acc - base_acc if not np.isnan(base_acc) and not np.isnan(target_acc) else np.nan,
        "macro_f1_diff": target_f1 - base_f1 if not np.isnan(base_f1) and not np.isnan(target_f1) else np.nan,
        "roc_auc_diff": target_auc - base_auc if not np.isnan(base_auc) and not np.isnan(target_auc) else np.nan
    }


# =========================
# 17. Markdown table không cần tabulate
# =========================

def dataframe_to_markdown(df, columns):
    """
    Tạo markdown table thủ công, không cần thư viện tabulate.
    """
    if df.empty:
        return "Không có dữ liệu."

    available_cols = [col for col in columns if col in df.columns]

    if len(available_cols) == 0:
        return "Không có cột phù hợp."

    table_df = df[available_cols].copy()

    for col in table_df.columns:
        if col in ["accuracy", "macro_f1", "weighted_f1", "roc_auc", "superclass_accuracy", "superclass_macro_f1"]:
            table_df[col] = table_df[col].apply(format_metric)

    header = "| " + " | ".join(available_cols) + " |"
    separator = "| " + " | ".join(["---"] * len(available_cols)) + " |"

    rows = []

    for _, row in table_df.iterrows():
        row_values = [str(row[col]) for col in available_cols]
        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header, separator] + rows)


# =========================
# 18. Tạo report markdown
# =========================

def create_evaluation_report(
    feature_df,
    model_df,
    approach_df,
    best_df,
    recomputed_df
):
    """
    Tạo report markdown cuối cùng.
    """
    lines = []

    lines.append("# Evaluation Summary Report")
    lines.append("")
    lines.append("## 1. Mục tiêu đánh giá")
    lines.append("")
    lines.append("File này tổng hợp kết quả đánh giá của project nhận diện biển báo giao thông Việt Nam bằng Machine Learning truyền thống.")
    lines.append("")
    lines.append("Các hướng được so sánh:")
    lines.append("")
    lines.append("- Direct Baseline: phân loại trực tiếp từ feature sang class chi tiết.")
    lines.append("- Coarse SVM: phân loại nhóm lớn / superclass.")
    lines.append("- Hierarchical: phân loại phân cấp coarse-to-fine.")
    lines.append("- Hierarchical + SVM/RF Fusion: phân loại phân cấp kết hợp SVM và Random Forest.")
    lines.append("")

    lines.append("## 2. So sánh feature")
    lines.append("")
    lines.append(dataframe_to_markdown(
        feature_df,
        ["feature_set", "model", "accuracy", "macro_f1", "roc_auc", "feature_dim"]
    ))
    lines.append("")

    lines.append("## 3. So sánh model")
    lines.append("")
    lines.append(dataframe_to_markdown(
        model_df,
        ["model", "feature_set", "accuracy", "macro_f1", "roc_auc"]
    ))
    lines.append("")

    lines.append("## 4. So sánh các hướng chính")
    lines.append("")
    lines.append(dataframe_to_markdown(
        approach_df,
        ["approach", "stage", "feature_set", "model", "accuracy", "macro_f1", "roc_auc", "superclass_accuracy"]
    ))
    lines.append("")

    lines.append("## 5. Best Overall")
    lines.append("")
    lines.append(dataframe_to_markdown(
        best_df,
        ["approach", "feature_set", "model", "accuracy", "macro_f1", "roc_auc"]
    ))
    lines.append("")

    if not approach_df.empty:
        direct_df = approach_df[approach_df["approach"] == "Direct Baseline"]
        hierarchical_df = approach_df[approach_df["approach"] == "Hierarchical"]
        fusion_df = approach_df[approach_df["approach"] == "Hierarchical + SVM/RF Fusion"]

        best_direct = direct_df.iloc[0].to_dict() if not direct_df.empty else None
        hierarchical = hierarchical_df.iloc[0].to_dict() if not hierarchical_df.empty else None
        fusion = fusion_df.iloc[0].to_dict() if not fusion_df.empty else None

        direct_to_hier = calculate_improvement(best_direct, hierarchical)
        direct_to_fusion = calculate_improvement(best_direct, fusion)
        hier_to_fusion = calculate_improvement(hierarchical, fusion)

        lines.append("## 6. So sánh cải thiện")
        lines.append("")

        lines.append("### Hierarchical so với Direct Baseline")
        lines.append("")
        lines.append(f"- Accuracy diff: {format_metric(direct_to_hier['accuracy_diff'])}")
        lines.append(f"- Macro-F1 diff: {format_metric(direct_to_hier['macro_f1_diff'])}")
        lines.append(f"- ROC-AUC diff: {format_metric(direct_to_hier['roc_auc_diff'])}")
        lines.append("")

        lines.append("### SVM/RF Fusion so với Direct Baseline")
        lines.append("")
        lines.append(f"- Accuracy diff: {format_metric(direct_to_fusion['accuracy_diff'])}")
        lines.append(f"- Macro-F1 diff: {format_metric(direct_to_fusion['macro_f1_diff'])}")
        lines.append(f"- ROC-AUC diff: {format_metric(direct_to_fusion['roc_auc_diff'])}")
        lines.append("")

        lines.append("### SVM/RF Fusion so với Hierarchical")
        lines.append("")
        lines.append(f"- Accuracy diff: {format_metric(hier_to_fusion['accuracy_diff'])}")
        lines.append(f"- Macro-F1 diff: {format_metric(hier_to_fusion['macro_f1_diff'])}")
        lines.append(f"- ROC-AUC diff: {format_metric(hier_to_fusion['roc_auc_diff'])}")
        lines.append("")

    lines.append("## 7. Recomputed metrics từ prediction file")
    lines.append("")
    if recomputed_df.empty:
        lines.append("Không có prediction file để tính lại metric.")
    else:
        lines.append(dataframe_to_markdown(
            recomputed_df,
            [
                "name",
                "class_accuracy",
                "class_macro_f1",
                "class_weighted_f1",
                "superclass_accuracy",
                "superclass_macro_f1",
                "num_samples"
            ]
        ))
    lines.append("")

    lines.append("## 8. Gợi ý trình bày trong báo cáo")
    lines.append("")
    lines.append("Có thể trình bày theo thứ tự:")
    lines.append("")
    lines.append("1. Trình bày kết quả Direct Baseline để có mốc so sánh.")
    lines.append("2. Trình bày kết quả Coarse SVM để chứng minh tầng phân loại nhóm lớn hoạt động tốt hay chưa.")
    lines.append("3. Trình bày kết quả Hierarchical để kiểm tra logic coarse-to-fine.")
    lines.append("4. Trình bày kết quả SVM/RF Fusion để kiểm tra multi-classifier fusion.")
    lines.append("5. Phân tích confusion matrix để chỉ ra các class dễ nhầm.")
    lines.append("")

    lines.append("## 9. Lưu ý phân tích")
    lines.append("")
    lines.append("- Nếu Hierarchical kém hơn Direct, có thể do lỗi tầng coarse lan xuống tầng fine.")
    lines.append("- Nếu Fusion tốt hơn SVM hoặc RF riêng lẻ, có thể nói fusion giúp tận dụng điểm mạnh của nhiều classifier.")
    lines.append("- Nếu Macro-F1 thấp hơn Accuracy nhiều, có thể dataset bị mất cân bằng class.")
    lines.append("- Nếu một số class có recall thấp, cần phân tích thêm confusion matrix.")
    lines.append("")

    report_text = "\n".join(lines)

    with open(EVALUATION_REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[SAVE] {EVALUATION_REPORT_OUTPUT}")


# =========================
# 19. In kết quả ra terminal
# =========================

def print_summary(feature_df, model_df, approach_df, best_df):
    """
    In tóm tắt kết quả ra terminal.
    """
    print("\n========== FEATURE COMPARISON ==========")
    if feature_df.empty:
        print("Không có dữ liệu.")
    else:
        print(feature_df[
            ["feature_set", "model", "accuracy", "macro_f1", "roc_auc"]
        ].to_string(index=False))
    print("========================================\n")

    print("\n========== MODEL COMPARISON ==========")
    if model_df.empty:
        print("Không có dữ liệu.")
    else:
        print(model_df[
            ["model", "feature_set", "accuracy", "macro_f1", "roc_auc"]
        ].to_string(index=False))
    print("======================================\n")

    print("\n========== APPROACH COMPARISON ==========")
    if approach_df.empty:
        print("Không có dữ liệu.")
    else:
        display_cols = [
            "approach",
            "model",
            "accuracy",
            "macro_f1",
            "roc_auc"
        ]

        available_cols = [
            col for col in display_cols
            if col in approach_df.columns
        ]

        print(approach_df[available_cols].to_string(index=False))
    print("=========================================\n")

    print("\n========== BEST OVERALL ==========")
    if best_df.empty:
        print("Không có dữ liệu.")
    else:
        print(best_df[
            ["approach", "feature_set", "model", "accuracy", "macro_f1", "roc_auc"]
        ].to_string(index=False))
    print("==================================\n")


# =========================
# 20. Hàm main
# =========================

def main():
    print("========== EVALUATE MODELS ==========")

    all_results = create_all_results_table()

    if all_results.empty:
        print("[DONE] Không có kết quả để đánh giá.")
        return

    feature_df = create_feature_comparison(all_results)
    model_df = create_model_comparison(all_results)
    approach_df = create_approach_comparison(all_results)
    best_df = create_best_overall(approach_df)

    recomputed_df = recompute_prediction_metrics()

    create_evaluation_report(
        feature_df=feature_df,
        model_df=model_df,
        approach_df=approach_df,
        best_df=best_df,
        recomputed_df=recomputed_df
    )

    print_summary(
        feature_df=feature_df,
        model_df=model_df,
        approach_df=approach_df,
        best_df=best_df
    )

    print("[DONE] Hoàn thành đánh giá model.")


if __name__ == "__main__":
    main()