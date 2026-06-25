from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

warnings.filterwarnings("ignore")


# =========================================================
# train_coarse_svm.py
#
# Nhiệm vụ:
# - Train tầng 1 của mô hình hierarchical
# - Input: HOG feature
# - Output: superclass_id
#
# Logic giống bài báo:
#
# Ảnh biển báo
# ↓
# HOG feature
# ↓
# Linear SVM
# ↓
# Nhóm lớn / superclass
#
# Ví dụ superclass:
# - speed_limit
# - prohibitory
# - warning
# - mandatory
# - guide
# - other
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. Input feature và label
# =========================
#
# Coarse stage dùng HOG là chính.
# Vì tầng này cần bắt hình dạng tổng quát, cạnh và cấu trúc của biển báo.
# =========================

X_TRAIN_PATH = FEATURE_DIR / "X_train_hog.npy"
X_VAL_PATH = FEATURE_DIR / "X_val_hog.npy"
X_TEST_PATH = FEATURE_DIR / "X_test_hog.npy"

Y_TRAIN_SUPERCLASS_PATH = FEATURE_DIR / "y_train_superclass.npy"
Y_VAL_SUPERCLASS_PATH = FEATURE_DIR / "y_val_superclass.npy"
Y_TEST_SUPERCLASS_PATH = FEATURE_DIR / "y_test_superclass.npy"


# =========================
# 3. Tên superclass
# =========================

SUPERCLASS_NAMES = {
    0: "speed_limit",
    1: "prohibitory",
    2: "warning",
    3: "mandatory",
    4: "guide",
    5: "other",
}


# =========================
# 4. Tạo các SVM model cần so sánh
# =========================

def build_coarse_svm_models():
    """
    Tạo các SVM model cho tầng coarse.

    Bài báo so sánh nhiều kernel và Linear SVM cho kết quả tốt.
    Vì vậy file này cũng thử:
    - Linear SVM
    - RBF SVM
    - Polynomial SVM
    - Sigmoid SVM
    """

    models = {
        "linear_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(
                C=1.0,
                max_iter=10000,
                random_state=42
            ))
        ]),

        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "poly_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="poly",
                degree=3,
                C=10.0,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "sigmoid_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="sigmoid",
                C=10.0,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),
    }

    return models


# =========================
# 5. Kiểm tra file input
# =========================

def check_required_files():
    """
    Kiểm tra các file cần thiết đã tồn tại chưa.
    """

    required_files = [
        X_TRAIN_PATH,
        X_VAL_PATH,
        X_TEST_PATH,
        Y_TRAIN_SUPERCLASS_PATH,
        Y_VAL_SUPERCLASS_PATH,
        Y_TEST_SUPERCLASS_PATH,
    ]

    missing_files = []

    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(file_path)

    if len(missing_files) > 0:
        print("[ERROR] Thiếu các file sau:")

        for file_path in missing_files:
            print(f"       - {file_path}")

        raise FileNotFoundError(
            "Thiếu file input. Hãy chạy extract_hog.py và 05_add_superclass.py trước."
        )


# =========================
# 6. Load data
# =========================

def load_data():
    """
    Load HOG feature và superclass label.
    """

    X_train = np.load(X_TRAIN_PATH)
    X_val = np.load(X_VAL_PATH)
    X_test = np.load(X_TEST_PATH)

    y_train = np.load(Y_TRAIN_SUPERCLASS_PATH)
    y_val = np.load(Y_VAL_SUPERCLASS_PATH)
    y_test = np.load(Y_TEST_SUPERCLASS_PATH)

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(f"X_train và y_train_superclass không khớp: {X_train.shape}, {y_train.shape}")

    if X_val.shape[0] != y_val.shape[0]:
        raise ValueError(f"X_val và y_val_superclass không khớp: {X_val.shape}, {y_val.shape}")

    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(f"X_test và y_test_superclass không khớp: {X_test.shape}, {y_test.shape}")

    print("========== LOAD COARSE DATA ==========")
    print(f"X_train_hog: {X_train.shape}")
    print(f"y_train_superclass: {y_train.shape}")
    print(f"X_val_hog: {X_val.shape}")
    print(f"y_val_superclass: {y_val.shape}")
    print(f"X_test_hog: {X_test.shape}")
    print(f"y_test_superclass: {y_test.shape}")
    print("======================================\n")

    return X_train, X_val, X_test, y_train, y_val, y_test


# =========================
# 7. Lấy score để tính ROC-AUC
# =========================

def get_model_scores(model, X):
    """
    Lấy predict_proba hoặc decision_function để tính ROC-AUC.
    """

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    return None


# =========================
# 8. Tính ROC-AUC multi-class
# =========================

def compute_multiclass_auc(y_true, y_score, classes):
    """
    Tính ROC-AUC macro One-vs-Rest cho multi-class.
    Nếu không tính được thì trả về NaN.
    """

    if y_score is None:
        return np.nan

    try:
        y_true_bin = label_binarize(y_true, classes=classes)

        if y_true_bin.shape[1] == 1:
            return np.nan

        return roc_auc_score(
            y_true_bin,
            y_score,
            average="macro",
            multi_class="ovr"
        )

    except Exception:
        return np.nan


# =========================
# 9. Đánh giá model
# =========================

def evaluate_model(model, X, y, classes, split_name):
    """
    Đánh giá model trên validation hoặc test.
    """

    start_time = time.time()

    y_pred = model.predict(X)

    predict_time = time.time() - start_time

    y_score = get_model_scores(model, X)

    accuracy = accuracy_score(y, y_pred)
    macro_f1 = f1_score(y, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y, y_pred, average="weighted", zero_division=0)
    roc_auc = compute_multiclass_auc(y, y_score, classes)

    result = {
        f"{split_name}_accuracy": accuracy,
        f"{split_name}_macro_f1": macro_f1,
        f"{split_name}_weighted_f1": weighted_f1,
        f"{split_name}_roc_auc_macro_ovr": roc_auc,
        f"{split_name}_predict_time_sec": predict_time,
    }

    return result, y_pred


# =========================
# 10. Lưu classification report
# =========================

def save_classification_report(y_true, y_pred, model_name, split_name):
    """
    Lưu classification report cho coarse model.
    """

    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    target_names = [
        SUPERCLASS_NAMES.get(int(label), f"superclass_{label}")
        for label in labels
    ]

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    output_path = REPORT_DIR / f"coarse_{model_name}_{split_name}_classification_report.csv"
    report_df.to_csv(output_path, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 11. Lưu confusion matrix
# =========================

def save_confusion_matrix(y_true, y_pred, model_name, split_name):
    """
    Lưu confusion matrix cho coarse model.
    """

    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    label_names = [
        SUPERCLASS_NAMES.get(int(label), f"superclass_{label}")
        for label in labels
    ]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(
        cm,
        index=label_names,
        columns=label_names
    )

    output_path = METRIC_DIR / f"coarse_{model_name}_{split_name}_confusion_matrix.csv"
    cm_df.to_csv(output_path, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 12. Train một coarse model
# =========================

def train_one_coarse_model(
    model,
    model_name,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    classes
):
    """
    Train một model SVM cho tầng coarse.
    """

    print(f"\n========== TRAIN COARSE MODEL: {model_name.upper()} ==========")

    start_train = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start_train

    val_result, y_val_pred = evaluate_model(
        model=model,
        X=X_val,
        y=y_val,
        classes=classes,
        split_name="val"
    )

    test_result, y_test_pred = evaluate_model(
        model=model,
        X=X_test,
        y=y_test,
        classes=classes,
        split_name="test"
    )

    result = {
        "task": "coarse_superclass_classification",
        "feature_set": "hog",
        "model": model_name,
        "train_samples": X_train.shape[0],
        "val_samples": X_val.shape[0],
        "test_samples": X_test.shape[0],
        "feature_dim": X_train.shape[1],
        "num_superclasses": len(classes),
        "train_time_sec": train_time,
    }

    result.update(val_result)
    result.update(test_result)

    model_output_path = MODEL_DIR / f"coarse_{model_name}.pkl"
    joblib.dump(model, model_output_path)

    print(f"[SAVE] {model_output_path}")

    save_classification_report(
        y_true=y_test,
        y_pred=y_test_pred,
        model_name=model_name,
        split_name="test"
    )

    save_confusion_matrix(
        y_true=y_test,
        y_pred=y_test_pred,
        model_name=model_name,
        split_name="test"
    )

    print(f"[RESULT] Val Accuracy:   {result['val_accuracy']:.4f}")
    print(f"[RESULT] Val Macro-F1:   {result['val_macro_f1']:.4f}")
    print(f"[RESULT] Test Accuracy:  {result['test_accuracy']:.4f}")
    print(f"[RESULT] Test Macro-F1:  {result['test_macro_f1']:.4f}")
    print(f"[RESULT] Train time sec: {result['train_time_sec']:.4f}")

    return result


# =========================
# 13. Lưu kết quả tổng hợp
# =========================

def save_results(results):
    """
    Lưu kết quả coarse SVM.
    """

    if len(results) == 0:
        print("[WARNING] Không có kết quả nào để lưu.")
        return None

    results_df = pd.DataFrame(results)

    output_path = METRIC_DIR / "coarse_svm_results.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    sorted_df = results_df.sort_values(
        by=["val_macro_f1", "val_accuracy"],
        ascending=False
    )

    sorted_output_path = METRIC_DIR / "coarse_svm_results_sorted.csv"
    sorted_df.to_csv(sorted_output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")
    print(f"[SAVE] {sorted_output_path}")

    print("\n========== COARSE SVM RESULTS ==========")

    display_cols = [
        "model",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "test_roc_auc_macro_ovr",
        "train_time_sec"
    ]

    print(sorted_df[display_cols].to_string(index=False))

    print("========================================\n")

    return sorted_df


# =========================
# 14. Lưu best model name
# =========================

def save_best_model_info(sorted_df):
    """
    Lưu thông tin model tốt nhất theo validation Macro-F1.
    """

    if sorted_df is None or sorted_df.empty:
        return

    best_row = sorted_df.iloc[0]

    best_model_name = best_row["model"]

    info = {
        "best_model": [best_model_name],
        "selection_metric": ["val_macro_f1"],
        "val_accuracy": [best_row["val_accuracy"]],
        "val_macro_f1": [best_row["val_macro_f1"]],
        "test_accuracy": [best_row["test_accuracy"]],
        "test_macro_f1": [best_row["test_macro_f1"]],
        "model_path": [str(MODEL_DIR / f"coarse_{best_model_name}.pkl")]
    }

    info_df = pd.DataFrame(info)

    output_path = METRIC_DIR / "coarse_best_model_info.csv"
    info_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")
    print(f"[BEST] Coarse model tốt nhất: {best_model_name}")


# =========================
# 15. Hàm main
# =========================

def main():
    print("========== TRAIN COARSE SVM ==========")

    check_required_files()

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    classes = np.unique(np.concatenate([y_train, y_val, y_test]))

    print(f"[INFO] Superclass IDs: {classes}")
    print("[INFO] Superclass names:")

    for class_id in classes:
        print(f"       {class_id}: {SUPERCLASS_NAMES.get(int(class_id), 'unknown')}")

    models = build_coarse_svm_models()

    results = []

    for model_name, model in models.items():
        try:
            result = train_one_coarse_model(
                model=model,
                model_name=model_name,
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                y_train=y_train,
                y_val=y_val,
                y_test=y_test,
                classes=classes
            )

            results.append(result)

        except Exception as e:
            print(f"[ERROR] Lỗi khi train coarse model {model_name}: {e}")
            continue

    sorted_df = save_results(results)

    save_best_model_info(sorted_df)

    print("\n[DONE] Hoàn thành train coarse SVM.")


if __name__ == "__main__":
    main()