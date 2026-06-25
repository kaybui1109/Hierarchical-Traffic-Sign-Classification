from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

warnings.filterwarnings("ignore")


# =========================================================
# train_fine_classifiers.py
#
# Nhiệm vụ:
# - Train tầng 2 của mô hình hierarchical.
# - Mỗi superclass sẽ có một fine classifier riêng.
#
# Flow:
#
# Ảnh biển báo
# ↓
# Coarse model dự đoán superclass
# ↓
# Fine model tương ứng với superclass đó dự đoán class_id chi tiết
#
# Ví dụ:
# superclass = prohibitory
# ↓
# fine classifier của prohibitory
# ↓
# class_id = cấm ô tô / cấm xe máy / cấm rẽ trái / ...
#
# Feature dùng ở tầng fine:
# - HOG + LBP + Gabor
# - Đây là feature fusion, giúp phân biệt các biển báo giống nhau hơn.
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
# 2. Feature dùng cho fine stage
# =========================
#
# Mặc định dùng fused feature:
# HOG + LBP + Gabor
# =========================

X_TRAIN_PATH = FEATURE_DIR / "X_train_fused.npy"
X_VAL_PATH = FEATURE_DIR / "X_val_fused.npy"
X_TEST_PATH = FEATURE_DIR / "X_test_fused.npy"

Y_TRAIN_PATH = FEATURE_DIR / "y_train.npy"
Y_VAL_PATH = FEATURE_DIR / "y_val.npy"
Y_TEST_PATH = FEATURE_DIR / "y_test.npy"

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
# 4. Kiểm tra file input
# =========================

def check_required_files():
    """
    Kiểm tra các file cần thiết trước khi train fine classifiers.
    """
    required_files = [
        X_TRAIN_PATH,
        X_VAL_PATH,
        X_TEST_PATH,
        Y_TRAIN_PATH,
        Y_VAL_PATH,
        Y_TEST_PATH,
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
            "Thiếu file input. Hãy chạy extract_hog.py, extract_lbp.py, "
            "extract_gabor.py, fuse_features.py và 05_add_superclass.py trước."
        )


# =========================
# 5. Load data
# =========================

def load_data():
    """
    Load fused feature, class_id và superclass_id.
    """
    X_train = np.load(X_TRAIN_PATH)
    X_val = np.load(X_VAL_PATH)
    X_test = np.load(X_TEST_PATH)

    y_train = np.load(Y_TRAIN_PATH)
    y_val = np.load(Y_VAL_PATH)
    y_test = np.load(Y_TEST_PATH)

    y_train_super = np.load(Y_TRAIN_SUPERCLASS_PATH)
    y_val_super = np.load(Y_VAL_SUPERCLASS_PATH)
    y_test_super = np.load(Y_TEST_SUPERCLASS_PATH)

    checks = [
        ("train", X_train, y_train, y_train_super),
        ("val", X_val, y_val, y_val_super),
        ("test", X_test, y_test, y_test_super),
    ]

    for split_name, X, y, y_super in checks:
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"{split_name}: X và y không khớp: {X.shape}, {y.shape}")

        if X.shape[0] != y_super.shape[0]:
            raise ValueError(f"{split_name}: X và y_superclass không khớp: {X.shape}, {y_super.shape}")

    print("========== LOAD FINE DATA ==========")
    print(f"X_train_fused: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_train_superclass: {y_train_super.shape}")
    print(f"X_val_fused: {X_val.shape}")
    print(f"y_val: {y_val.shape}")
    print(f"y_val_superclass: {y_val_super.shape}")
    print(f"X_test_fused: {X_test.shape}")
    print(f"y_test: {y_test.shape}")
    print(f"y_test_superclass: {y_test_super.shape}")
    print("====================================\n")

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_train_super, y_val_super, y_test_super
    )


# =========================
# 6. Tạo fine models
# =========================

def build_fine_models(num_classes_in_superclass):
    """
    Tạo model cho tầng fine.

    Nếu superclass chỉ có 1 class chi tiết:
    - Không cần train SVM/RF.
    - Dùng DummyClassifier để luôn dự đoán class duy nhất đó.

    Nếu superclass có từ 2 class trở lên:
    - Train Linear SVM.
    - Train Random Forest.
    """

    if num_classes_in_superclass <= 1:
        return {
            "dummy": DummyClassifier(strategy="most_frequent")
        }

    models = {
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="linear",
                C=1.0,
                probability=True,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )
    }

    return models


# =========================
# 7. Lấy score để tính ROC-AUC
# =========================

def get_model_scores(model, X):
    """
    Lấy xác suất hoặc decision score để tính ROC-AUC.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    return None


# =========================
# 8. Tính ROC-AUC trong từng superclass
# =========================

def compute_multiclass_auc(y_true, y_score, classes):
    """
    Tính ROC-AUC macro One-vs-Rest.

    Nếu chỉ có 1 class hoặc không tính được, trả về NaN.
    """
    if y_score is None:
        return np.nan

    if len(classes) <= 1:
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
# 9. Đánh giá fine model
# =========================

def evaluate_model(model, X, y, classes, split_name):
    """
    Đánh giá fine model trên val/test của superclass đó.
    """
    if X.shape[0] == 0:
        return {
            f"{split_name}_accuracy": np.nan,
            f"{split_name}_macro_f1": np.nan,
            f"{split_name}_weighted_f1": np.nan,
            f"{split_name}_roc_auc_macro_ovr": np.nan,
            f"{split_name}_predict_time_sec": np.nan,
        }, np.array([])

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

def save_classification_report(y_true, y_pred, superclass_id, superclass_name, model_name, split_name):
    """
    Lưu classification report cho fine model.
    """
    if len(y_true) == 0:
        return

    report_dict = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    output_path = (
        REPORT_DIR /
        f"fine_superclass_{superclass_id}_{superclass_name}_{model_name}_{split_name}_classification_report.csv"
    )

    report_df.to_csv(output_path, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 11. Lưu confusion matrix
# =========================

def save_confusion_matrix(y_true, y_pred, superclass_id, superclass_name, model_name, split_name):
    """
    Lưu confusion matrix cho fine model.
    """
    if len(y_true) == 0:
        return

    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    output_path = (
        METRIC_DIR /
        f"fine_superclass_{superclass_id}_{superclass_name}_{model_name}_{split_name}_confusion_matrix.csv"
    )

    cm_df.to_csv(output_path, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 12. Train một fine model
# =========================

def train_one_fine_model(
    model,
    model_name,
    superclass_id,
    superclass_name,
    X_train_sub,
    y_train_sub,
    X_val_sub,
    y_val_sub,
    X_test_sub,
    y_test_sub,
    classes
):
    """
    Train một model cho một superclass.
    """
    print(
        f"\n----- Train fine model: {model_name} | "
        f"superclass={superclass_id} ({superclass_name}) -----"
    )

    start_train = time.time()

    model.fit(X_train_sub, y_train_sub)

    train_time = time.time() - start_train

    val_result, y_val_pred = evaluate_model(
        model=model,
        X=X_val_sub,
        y=y_val_sub,
        classes=classes,
        split_name="val"
    )

    test_result, y_test_pred = evaluate_model(
        model=model,
        X=X_test_sub,
        y=y_test_sub,
        classes=classes,
        split_name="test"
    )

    result = {
        "task": "fine_classification",
        "superclass_id": int(superclass_id),
        "superclass_name": superclass_name,
        "model": model_name,
        "feature_set": "fused_hog_lbp_gabor",
        "train_samples": X_train_sub.shape[0],
        "val_samples": X_val_sub.shape[0],
        "test_samples": X_test_sub.shape[0],
        "feature_dim": X_train_sub.shape[1],
        "num_classes_in_superclass": len(classes),
        "classes_in_superclass": str(list(map(int, classes))),
        "train_time_sec": train_time,
    }

    result.update(val_result)
    result.update(test_result)

    model_output_path = (
        MODEL_DIR /
        f"fine_superclass_{superclass_id}_{superclass_name}_{model_name}.pkl"
    )

    joblib.dump(model, model_output_path)

    print(f"[SAVE] {model_output_path}")

    save_classification_report(
        y_true=y_test_sub,
        y_pred=y_test_pred,
        superclass_id=superclass_id,
        superclass_name=superclass_name,
        model_name=model_name,
        split_name="test"
    )

    save_confusion_matrix(
        y_true=y_test_sub,
        y_pred=y_test_pred,
        superclass_id=superclass_id,
        superclass_name=superclass_name,
        model_name=model_name,
        split_name="test"
    )

    print(f"[RESULT] Val Accuracy:  {result['val_accuracy']}")
    print(f"[RESULT] Val Macro-F1:  {result['val_macro_f1']}")
    print(f"[RESULT] Test Accuracy: {result['test_accuracy']}")
    print(f"[RESULT] Test Macro-F1: {result['test_macro_f1']}")

    return result


# =========================
# 13. Lấy subset theo superclass
# =========================

def get_subset_by_superclass(X, y, y_super, superclass_id):
    """
    Lấy dữ liệu thuộc một superclass cụ thể.
    """
    indices = np.where(y_super == superclass_id)[0]

    X_sub = X[indices]
    y_sub = y[indices]

    return X_sub, y_sub, indices


# =========================
# 14. Train fine classifiers cho một superclass
# =========================

def train_for_one_superclass(
    superclass_id,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    y_train_super,
    y_val_super,
    y_test_super
):
    """
    Train các fine models cho một superclass.
    """
    superclass_name = SUPERCLASS_NAMES.get(int(superclass_id), f"superclass_{superclass_id}")

    print(
        f"\n\n========== SUPERCLASS {superclass_id}: {superclass_name.upper()} =========="
    )

    X_train_sub, y_train_sub, train_indices = get_subset_by_superclass(
        X_train,
        y_train,
        y_train_super,
        superclass_id
    )

    X_val_sub, y_val_sub, val_indices = get_subset_by_superclass(
        X_val,
        y_val,
        y_val_super,
        superclass_id
    )

    X_test_sub, y_test_sub, test_indices = get_subset_by_superclass(
        X_test,
        y_test,
        y_test_super,
        superclass_id
    )

    print(f"Train samples: {X_train_sub.shape[0]}")
    print(f"Val samples:   {X_val_sub.shape[0]}")
    print(f"Test samples:  {X_test_sub.shape[0]}")

    if X_train_sub.shape[0] == 0:
        print(f"[SKIP] Superclass {superclass_id} không có sample train.")
        return []

    classes = np.unique(y_train_sub)

    print(f"Classes in superclass: {classes}")
    print(f"Number of classes: {len(classes)}")

    models = build_fine_models(num_classes_in_superclass=len(classes))

    results = []

    for model_name, model in models.items():
        try:
            result = train_one_fine_model(
                model=model,
                model_name=model_name,
                superclass_id=superclass_id,
                superclass_name=superclass_name,
                X_train_sub=X_train_sub,
                y_train_sub=y_train_sub,
                X_val_sub=X_val_sub,
                y_val_sub=y_val_sub,
                X_test_sub=X_test_sub,
                y_test_sub=y_test_sub,
                classes=classes
            )

            results.append(result)

        except Exception as e:
            print(
                f"[ERROR] Lỗi khi train fine model {model_name} "
                f"cho superclass {superclass_id}: {e}"
            )
            continue

    return results


# =========================
# 15. Lưu kết quả tổng hợp
# =========================

def save_fine_results(results):
    """
    Lưu bảng kết quả fine classifiers.
    """
    if len(results) == 0:
        print("[WARNING] Không có kết quả fine nào để lưu.")
        return None

    results_df = pd.DataFrame(results)

    output_path = METRIC_DIR / "fine_classifiers_results.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    sorted_df = results_df.sort_values(
        by=["superclass_id", "val_macro_f1", "val_accuracy"],
        ascending=[True, False, False]
    )

    sorted_output_path = METRIC_DIR / "fine_classifiers_results_sorted.csv"
    sorted_df.to_csv(sorted_output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")
    print(f"[SAVE] {sorted_output_path}")

    print("\n========== FINE CLASSIFIERS RESULTS ==========")

    display_cols = [
        "superclass_id",
        "superclass_name",
        "model",
        "num_classes_in_superclass",
        "train_samples",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "train_time_sec"
    ]

    print(sorted_df[display_cols].to_string(index=False))

    print("==============================================\n")

    return sorted_df


# =========================
# 16. Chọn best fine model cho từng superclass
# =========================

def save_best_fine_model_info(sorted_df):
    """
    Chọn model tốt nhất cho từng superclass dựa trên val_macro_f1.

    Output:
        outputs/metrics/fine_best_model_info.csv
    """
    if sorted_df is None or sorted_df.empty:
        return

    best_rows = []

    for superclass_id, group_df in sorted_df.groupby("superclass_id"):
        group_sorted = group_df.sort_values(
            by=["val_macro_f1", "val_accuracy"],
            ascending=False
        )

        best_row = group_sorted.iloc[0].to_dict()

        superclass_name = best_row["superclass_name"]
        model_name = best_row["model"]

        model_path = MODEL_DIR / f"fine_superclass_{superclass_id}_{superclass_name}_{model_name}.pkl"

        best_row["model_path"] = str(model_path)
        best_row["selection_metric"] = "val_macro_f1"

        best_rows.append(best_row)

    best_df = pd.DataFrame(best_rows)

    output_path = METRIC_DIR / "fine_best_model_info.csv"
    best_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")

    print("\n========== BEST FINE MODELS ==========")

    display_cols = [
        "superclass_id",
        "superclass_name",
        "model",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "model_path"
    ]

    print(best_df[display_cols].to_string(index=False))

    print("======================================\n")


# =========================
# 17. Hàm main
# =========================

def main():
    print("========== TRAIN FINE CLASSIFIERS ==========")

    check_required_files()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_train_super, y_val_super, y_test_super
    ) = load_data()

    superclass_ids = sorted(np.unique(y_train_super))

    print(f"[INFO] Superclass IDs in train: {superclass_ids}")

    all_results = []

    for superclass_id in superclass_ids:
        results = train_for_one_superclass(
            superclass_id=superclass_id,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            y_train_super=y_train_super,
            y_val_super=y_val_super,
            y_test_super=y_test_super
        )

        all_results.extend(results)

    sorted_df = save_fine_results(all_results)

    save_best_fine_model_info(sorted_df)

    print("\n[DONE] Hoàn thành train fine classifiers.")


if __name__ == "__main__":
    main()