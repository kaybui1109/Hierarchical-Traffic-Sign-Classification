from pathlib import Path
import numpy as np
import pandas as pd


# =========================================================
# compare_experiments.py
#
# Nhiệm vụ:
# - Đọc các file kết quả trong outputs/metrics/
# - Tổng hợp kết quả của:
#   1. Direct baseline
#   2. Coarse SVM
#   3. Hierarchical classification
#   4. Hierarchical + SVM/RF fusion
#
# - Tạo bảng so sánh cuối cùng để đưa vào báo cáo.
#
# Output:
# - outputs/metrics/final_experiment_comparison.csv
# - outputs/metrics/best_models_summary.csv
# - outputs/reports/final_experiment_summary.md
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

METRIC_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. File input
# =========================

DIRECT_RESULTS_PATH = METRIC_DIR / "direct_baseline_results.csv"
COARSE_RESULTS_PATH = METRIC_DIR / "coarse_svm_results.csv"
HIERARCHICAL_RESULTS_PATH = METRIC_DIR / "hierarchical_results.csv"
FUSION_RESULTS_PATH = METRIC_DIR / "fusion_svm_rf_results.csv"

FINAL_COMPARISON_PATH = METRIC_DIR / "final_experiment_comparison.csv"
BEST_MODELS_PATH = METRIC_DIR / "best_models_summary.csv"
SUMMARY_REPORT_PATH = REPORT_DIR / "final_experiment_summary.md"


# =========================
# 3. Hàm đọc csv an toàn
# =========================

def safe_read_csv(path):
    """
    Đọc file csv nếu tồn tại.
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
# 4. Chuẩn hóa kết quả Direct Baseline
# =========================

def normalize_direct_results():
    """
    Chuẩn hóa kết quả direct baseline.

    Input:
        direct_baseline_results.csv

    Output dạng chung:
        experiment_type
        split
        feature_set
        model
        accuracy
        macro_f1
        roc_auc
        train_time_sec
        predict_time_sec
    """
    df = safe_read_csv(DIRECT_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "experiment_type": "direct_baseline",
            "stage": "direct",
            "split": "test",
            "feature_set": row.get("feature_set", "unknown"),
            "model": row.get("model", "unknown"),
            "accuracy": row.get("test_accuracy", np.nan),
            "macro_f1": row.get("test_macro_f1", np.nan),
            "weighted_f1": row.get("test_weighted_f1", np.nan),
            "roc_auc_macro_ovr": row.get("test_roc_auc_macro_ovr", np.nan),
            "train_time_sec": row.get("train_time_sec", np.nan),
            "predict_time_sec": row.get("test_predict_time_sec", np.nan),
            "feature_dim": row.get("feature_dim", np.nan),
            "num_classes": row.get("num_classes", np.nan),
            "note": "Phân loại trực tiếp từ feature sang class_id"
        })

    return pd.DataFrame(rows)


# =========================
# 5. Chuẩn hóa kết quả Coarse SVM
# =========================

def normalize_coarse_results():
    """
    Chuẩn hóa kết quả coarse SVM.

    Coarse SVM chỉ đánh giá tầng 1:
        feature -> superclass

    Đây không phải kết quả class_id cuối cùng,
    nhưng cần đưa vào báo cáo để chứng minh tầng 1 hoạt động tốt không.
    """
    df = safe_read_csv(COARSE_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "experiment_type": "coarse_svm",
            "stage": "coarse_superclass",
            "split": "test",
            "feature_set": row.get("feature_set", "hog"),
            "model": row.get("model", "unknown"),
            "accuracy": row.get("test_accuracy", np.nan),
            "macro_f1": row.get("test_macro_f1", np.nan),
            "weighted_f1": row.get("test_weighted_f1", np.nan),
            "roc_auc_macro_ovr": row.get("test_roc_auc_macro_ovr", np.nan),
            "train_time_sec": row.get("train_time_sec", np.nan),
            "predict_time_sec": row.get("test_predict_time_sec", np.nan),
            "feature_dim": row.get("feature_dim", np.nan),
            "num_classes": row.get("num_superclasses", np.nan),
            "note": "Tầng 1: phân loại nhóm lớn / superclass"
        })

    return pd.DataFrame(rows)


# =========================
# 6. Chuẩn hóa kết quả Hierarchical
# =========================

def normalize_hierarchical_results():
    """
    Chuẩn hóa kết quả hierarchical.

    Đây là kết quả cuối cùng:
        coarse -> fine -> class_id
    """
    df = safe_read_csv(HIERARCHICAL_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "experiment_type": "hierarchical",
            "stage": "coarse_to_fine",
            "split": row.get("split", "unknown"),
            "feature_set": "coarse_hog + fine_fused_hog_lbp_gabor",
            "model": "best_coarse + best_fine",
            "accuracy": row.get("class_accuracy", np.nan),
            "macro_f1": row.get("class_macro_f1", np.nan),
            "weighted_f1": row.get("class_weighted_f1", np.nan),
            "roc_auc_macro_ovr": row.get("class_roc_auc_macro_ovr", np.nan),
            "train_time_sec": np.nan,
            "predict_time_sec": row.get("total_predict_time_sec", np.nan),
            "feature_dim": np.nan,
            "num_classes": row.get("num_classes", np.nan),
            "superclass_accuracy": row.get("superclass_accuracy", np.nan),
            "superclass_macro_f1": row.get("superclass_macro_f1", np.nan),
            "note": "Mô hình phân cấp: superclass trước, class chi tiết sau"
        })

    return pd.DataFrame(rows)


# =========================
# 7. Chuẩn hóa kết quả SVM + RF Fusion
# =========================

def normalize_fusion_results():
    """
    Chuẩn hóa kết quả hierarchical + SVM/RF fusion.

    Đây là kết quả cuối cùng theo logic bài báo:
        coarse SVM -> fine SVM score + RF score -> class_id
    """
    df = safe_read_csv(FUSION_RESULTS_PATH)

    if df.empty:
        return pd.DataFrame()

    rows = []

    for _, row in df.iterrows():
        rows.append({
            "experiment_type": "hierarchical_svm_rf_fusion",
            "stage": "coarse_to_fine_classifier_fusion",
            "split": row.get("split", "unknown"),
            "feature_set": "coarse_hog + fine_fused_hog_lbp_gabor",
            "model": "coarse_svm + fine_svm_rf_fusion",
            "accuracy": row.get("class_accuracy", np.nan),
            "macro_f1": row.get("class_macro_f1", np.nan),
            "weighted_f1": row.get("class_weighted_f1", np.nan),
            "roc_auc_macro_ovr": row.get("class_roc_auc_macro_ovr", np.nan),
            "train_time_sec": np.nan,
            "predict_time_sec": row.get("total_predict_time_sec", np.nan),
            "feature_dim": np.nan,
            "num_classes": row.get("num_classes", np.nan),
            "superclass_accuracy": row.get("superclass_accuracy", np.nan),
            "superclass_macro_f1": row.get("superclass_macro_f1", np.nan),
            "note": "Mô hình phân cấp + fusion SVM và Random Forest"
        })

    return pd.DataFrame(rows)


# =========================
# 8. Tạo bảng so sánh cuối cùng
# =========================

def create_final_comparison():
    """
    Gộp tất cả kết quả thành một bảng chung.
    """
    direct_df = normalize_direct_results()
    coarse_df = normalize_coarse_results()
    hierarchical_df = normalize_hierarchical_results()
    fusion_df = normalize_fusion_results()

    all_dfs = [
        direct_df,
        coarse_df,
        hierarchical_df,
        fusion_df
    ]

    all_dfs = [df for df in all_dfs if not df.empty]

    if len(all_dfs) == 0:
        print("[WARNING] Không có kết quả nào để so sánh.")
        return pd.DataFrame()

    comparison_df = pd.concat(all_dfs, ignore_index=True)

    # Sắp xếp để test nằm trước, macro_f1 cao hơn nằm trên
    if "macro_f1" in comparison_df.columns:
        comparison_df = comparison_df.sort_values(
            by=["split", "macro_f1", "accuracy"],
            ascending=[False, False, False]
        )

    comparison_df.to_csv(FINAL_COMPARISON_PATH, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {FINAL_COMPARISON_PATH}")

    return comparison_df


# =========================
# 9. Lấy best direct model
# =========================

def get_best_direct_model(comparison_df):
    """
    Lấy model direct baseline tốt nhất trên test set.
    """
    df = comparison_df[
        (comparison_df["experiment_type"] == "direct_baseline") &
        (comparison_df["split"] == "test")
    ].copy()

    if df.empty:
        return None

    df = df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False
    )

    return df.iloc[0].to_dict()


# =========================
# 10. Lấy best coarse model
# =========================

def get_best_coarse_model(comparison_df):
    """
    Lấy coarse model tốt nhất trên test set.
    """
    df = comparison_df[
        (comparison_df["experiment_type"] == "coarse_svm") &
        (comparison_df["split"] == "test")
    ].copy()

    if df.empty:
        return None

    df = df.sort_values(
        by=["macro_f1", "accuracy"],
        ascending=False
    )

    return df.iloc[0].to_dict()


# =========================
# 11. Lấy hierarchical result
# =========================

def get_hierarchical_test_result(comparison_df):
    """
    Lấy kết quả hierarchical trên test set.
    """
    df = comparison_df[
        (comparison_df["experiment_type"] == "hierarchical") &
        (comparison_df["split"] == "test")
    ].copy()

    if df.empty:
        return None

    return df.iloc[0].to_dict()


# =========================
# 12. Lấy fusion result
# =========================

def get_fusion_test_result(comparison_df):
    """
    Lấy kết quả fusion SVM + RF trên test set.
    """
    df = comparison_df[
        (comparison_df["experiment_type"] == "hierarchical_svm_rf_fusion") &
        (comparison_df["split"] == "test")
    ].copy()

    if df.empty:
        return None

    return df.iloc[0].to_dict()


# =========================
# 13. Tạo best model summary
# =========================

def create_best_models_summary(comparison_df):
    """
    Tạo bảng tóm tắt các model quan trọng nhất.
    """
    if comparison_df.empty:
        return pd.DataFrame()

    summary_rows = []

    best_direct = get_best_direct_model(comparison_df)
    best_coarse = get_best_coarse_model(comparison_df)
    hierarchical = get_hierarchical_test_result(comparison_df)
    fusion = get_fusion_test_result(comparison_df)

    if best_direct is not None:
        best_direct["summary_name"] = "Best Direct Baseline"
        summary_rows.append(best_direct)

    if best_coarse is not None:
        best_coarse["summary_name"] = "Best Coarse SVM"
        summary_rows.append(best_coarse)

    if hierarchical is not None:
        hierarchical["summary_name"] = "Hierarchical"
        summary_rows.append(hierarchical)

    if fusion is not None:
        fusion["summary_name"] = "Hierarchical + SVM/RF Fusion"
        summary_rows.append(fusion)

    if len(summary_rows) == 0:
        return pd.DataFrame()

    summary_df = pd.DataFrame(summary_rows)

    # Đưa summary_name lên đầu
    cols = ["summary_name"] + [
        col for col in summary_df.columns
        if col != "summary_name"
    ]

    summary_df = summary_df[cols]

    summary_df.to_csv(BEST_MODELS_PATH, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {BEST_MODELS_PATH}")

    return summary_df


# =========================
# 14. Tính cải thiện
# =========================

def safe_float(value):
    """
    Chuyển value sang float an toàn.
    """
    try:
        if pd.isna(value):
            return np.nan

        return float(value)

    except Exception:
        return np.nan


def calculate_improvement(base_result, new_result):
    """
    Tính mức cải thiện giữa hai kết quả.
    """
    if base_result is None or new_result is None:
        return {
            "accuracy_diff": np.nan,
            "macro_f1_diff": np.nan,
            "roc_auc_diff": np.nan,
        }

    base_acc = safe_float(base_result.get("accuracy", np.nan))
    new_acc = safe_float(new_result.get("accuracy", np.nan))

    base_f1 = safe_float(base_result.get("macro_f1", np.nan))
    new_f1 = safe_float(new_result.get("macro_f1", np.nan))

    base_auc = safe_float(base_result.get("roc_auc_macro_ovr", np.nan))
    new_auc = safe_float(new_result.get("roc_auc_macro_ovr", np.nan))

    return {
        "accuracy_diff": new_acc - base_acc if not np.isnan(base_acc) and not np.isnan(new_acc) else np.nan,
        "macro_f1_diff": new_f1 - base_f1 if not np.isnan(base_f1) and not np.isnan(new_f1) else np.nan,
        "roc_auc_diff": new_auc - base_auc if not np.isnan(base_auc) and not np.isnan(new_auc) else np.nan,
    }


# =========================
# 15. Tạo report markdown
# =========================

def format_metric(value):
    """
    Format metric cho dễ đọc.
    """
    try:
        if pd.isna(value):
            return "N/A"

        return f"{float(value):.4f}"

    except Exception:
        return str(value)


def create_markdown_report(comparison_df, summary_df):
    """
    Tạo file markdown tóm tắt kết quả.
    """
    if comparison_df.empty:
        print("[WARNING] Không tạo report vì comparison_df rỗng.")
        return

    best_direct = get_best_direct_model(comparison_df)
    best_coarse = get_best_coarse_model(comparison_df)
    hierarchical = get_hierarchical_test_result(comparison_df)
    fusion = get_fusion_test_result(comparison_df)

    direct_to_hier = calculate_improvement(best_direct, hierarchical)
    direct_to_fusion = calculate_improvement(best_direct, fusion)
    hier_to_fusion = calculate_improvement(hierarchical, fusion)

    lines = []

    lines.append("# Final Experiment Summary")
    lines.append("")
    lines.append("## 1. Mục tiêu so sánh")
    lines.append("")
    lines.append("Báo cáo này tổng hợp kết quả của các hướng thí nghiệm:")
    lines.append("")
    lines.append("- Direct baseline: phân loại trực tiếp từ feature sang class chi tiết.")
    lines.append("- Coarse SVM: tầng 1 phân loại nhóm lớn / superclass.")
    lines.append("- Hierarchical: phân loại phân cấp coarse-to-fine.")
    lines.append("- Hierarchical + SVM/RF Fusion: phân loại phân cấp kết hợp SVM và Random Forest ở tầng fine.")
    lines.append("")

    lines.append("## 2. Best Models Summary")
    lines.append("")

    if not summary_df.empty:
        display_cols = [
            "summary_name",
            "experiment_type",
            "feature_set",
            "model",
            "accuracy",
            "macro_f1",
            "roc_auc_macro_ovr"
        ]

        available_cols = [
            col for col in display_cols
            if col in summary_df.columns
        ]

        markdown_table = summary_df[available_cols].to_markdown(index=False)
        lines.append(markdown_table)
    else:
        lines.append("Không có dữ liệu best model.")

    lines.append("")
    lines.append("## 3. Kết quả chính")
    lines.append("")

    if best_direct is not None:
        lines.append("### Best Direct Baseline")
        lines.append("")
        lines.append(f"- Feature set: `{best_direct.get('feature_set', 'N/A')}`")
        lines.append(f"- Model: `{best_direct.get('model', 'N/A')}`")
        lines.append(f"- Accuracy: {format_metric(best_direct.get('accuracy', np.nan))}")
        lines.append(f"- Macro-F1: {format_metric(best_direct.get('macro_f1', np.nan))}")
        lines.append(f"- ROC-AUC: {format_metric(best_direct.get('roc_auc_macro_ovr', np.nan))}")
        lines.append("")

    if best_coarse is not None:
        lines.append("### Best Coarse SVM")
        lines.append("")
        lines.append(f"- Model: `{best_coarse.get('model', 'N/A')}`")
        lines.append(f"- Superclass Accuracy: {format_metric(best_coarse.get('accuracy', np.nan))}")
        lines.append(f"- Superclass Macro-F1: {format_metric(best_coarse.get('macro_f1', np.nan))}")
        lines.append("")

    if hierarchical is not None:
        lines.append("### Hierarchical Classification")
        lines.append("")
        lines.append(f"- Accuracy: {format_metric(hierarchical.get('accuracy', np.nan))}")
        lines.append(f"- Macro-F1: {format_metric(hierarchical.get('macro_f1', np.nan))}")
        lines.append(f"- ROC-AUC: {format_metric(hierarchical.get('roc_auc_macro_ovr', np.nan))}")
        lines.append(f"- Superclass Accuracy: {format_metric(hierarchical.get('superclass_accuracy', np.nan))}")
        lines.append("")

    if fusion is not None:
        lines.append("### Hierarchical + SVM/RF Fusion")
        lines.append("")
        lines.append(f"- Accuracy: {format_metric(fusion.get('accuracy', np.nan))}")
        lines.append(f"- Macro-F1: {format_metric(fusion.get('macro_f1', np.nan))}")
        lines.append(f"- ROC-AUC: {format_metric(fusion.get('roc_auc_macro_ovr', np.nan))}")
        lines.append(f"- Superclass Accuracy: {format_metric(fusion.get('superclass_accuracy', np.nan))}")
        lines.append("")

    lines.append("## 4. So sánh cải thiện")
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

    lines.append("## 5. Ý nghĩa khi báo cáo")
    lines.append("")
    lines.append("Có thể trình bày theo hướng:")
    lines.append("")
    lines.append("- Direct baseline cho biết nếu phân loại thẳng thì kết quả đạt mức nào.")
    lines.append("- Coarse SVM cho biết tầng phân loại nhóm lớn có đáng tin cậy không.")
    lines.append("- Hierarchical kiểm tra ý tưởng coarse-to-fine giống bài báo.")
    lines.append("- SVM/RF Fusion kiểm tra ý tưởng multi-classifier fusion giống bài báo.")
    lines.append("")
    lines.append("Nếu Fusion tốt hơn Direct hoặc Hierarchical, có thể nói fusion giúp tận dụng điểm mạnh của nhiều classifier.")
    lines.append("")
    lines.append("Nếu Fusion không tốt hơn, có thể phân tích rằng sai số ở tầng coarse sẽ lan truyền xuống tầng fine, hoặc superclass mapping chưa tối ưu.")
    lines.append("")

    report_text = "\n".join(lines)

    with open(SUMMARY_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[SAVE] {SUMMARY_REPORT_PATH}")


# =========================
# 16. In kết quả ra terminal
# =========================

def print_final_summary(comparison_df, summary_df):
    """
    In bảng tóm tắt ra terminal.
    """
    print("\n========== FINAL EXPERIMENT COMPARISON ==========")

    if comparison_df.empty:
        print("Không có dữ liệu.")
        return

    display_cols = [
        "experiment_type",
        "split",
        "feature_set",
        "model",
        "accuracy",
        "macro_f1",
        "roc_auc_macro_ovr"
    ]

    available_cols = [
        col for col in display_cols
        if col in comparison_df.columns
    ]

    print(comparison_df[available_cols].to_string(index=False))

    print("=================================================\n")

    print("\n========== BEST MODELS SUMMARY ==========")

    if summary_df.empty:
        print("Không có dữ liệu best model.")
        return

    display_cols = [
        "summary_name",
        "accuracy",
        "macro_f1",
        "roc_auc_macro_ovr",
        "model"
    ]

    available_cols = [
        col for col in display_cols
        if col in summary_df.columns
    ]

    print(summary_df[available_cols].to_string(index=False))

    print("=========================================\n")


# =========================
# 17. Hàm main
# =========================

def main():
    print("========== COMPARE EXPERIMENTS ==========")

    comparison_df = create_final_comparison()

    if comparison_df.empty:
        print("[DONE] Không có kết quả để so sánh.")
        return

    summary_df = create_best_models_summary(comparison_df)

    create_markdown_report(comparison_df, summary_df)

    print_final_summary(comparison_df, summary_df)

    print("[DONE] Hoàn thành so sánh thí nghiệm.")


if __name__ == "__main__":
    main()