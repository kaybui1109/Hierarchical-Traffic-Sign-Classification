from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")


# =========================================================
# predict_hierarchical.py
#
# Nhiệm vụ:
# - Load best coarse model
# - Load best fine model cho từng superclass
# - Dự đoán theo flow hierarchical:
#
#   image
#   ↓
#   HOG feature
#   ↓
#   Coarse model dự đoán superclass
#   ↓
#   Chọn fine model tương ứng
#   ↓
#   Fused feature
#   ↓
#   Fine model dự đoán class_id chi tiết
#
# - Đánh giá kết quả cuối cùng bằng:
#   Accuracy
#   Macro-F1
#   Weighted-F1
#   ROC-AUC macro One-vs-Rest nếu tính được
#   Confusion Matrix
#   Classification Report
# =========================================================


# =========================
# 1. Cấu hình đường dẫn
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "outputs" / "features"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

METRIC_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. Input feature
# =========================
#
# Coarse stage dùng HOG
# Fine stage dùng fused feature: HOG + LBP + Gabor
# =========================

X_HOG_FILES = {
    "val": FEATURE_DIR / "X_val_hog.npy",
    "test": FEATURE_DIR / "X_test_hog.npy",
}

X_FUSED_FILES = {
    "val": FEATURE_DIR / "X_val_fused.npy",
    "test": FEATURE_DIR / "X_test_fused.npy",
}

Y_CLASS_FILES = {
    "val": FEATURE_DIR / "y_val.npy",
    "test": FEATURE_DIR / "y_test.npy",
}

Y_SUPERCLASS_FILES = {
    "val": FEATURE_DIR / "y_val_superclass.npy",
    "test": FEATURE_DIR / "y_test_superclass.npy",
}


# =========================
# 3. Best model info
# =========================

COARSE_BEST_INFO_PATH = METRIC_DIR / "coarse_best_model_info.csv"
FINE_BEST_INFO_PATH = METRIC_DIR / "fine_best_model_info.csv"

SUPERCLASS_MAPPING_PATH = METADATA_DIR / "superclass_mapping.csv"
TRAIN_SPLIT_PATH = SPLIT_DIR / "train.csv"


# =========================
# 4. Tên superclass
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
# 5. Kiểm tra file cần thiết
# =========================

def check_required_files():
    """
    Kiểm tra các file cần thiết.
    """
    required_files = [
        COARSE_BEST_INFO_PATH,
        FINE_BEST_INFO_PATH,
        SUPERCLASS_MAPPING_PATH,
    ]

    for split_name in ["val", "test"]:
        required_files.extend([
            X_HOG_FILES[split_name],
            X_FUSED_FILES[split_name],
            Y_CLASS_FILES[split_name],
            Y_SUPERCLASS_FILES[split_name],
        ])

    missing_files = []

    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(file_path)

    if len(missing_files) > 0:
        print("[ERROR] Thiếu các file sau:")

        for file_path in missing_files:
            print(f"       - {file_path}")

        raise FileNotFoundError(
            "Thiếu file input. Hãy chạy các file sau trước:\n"
            "1. train_coarse_svm.py\n"
            "2. train_fine_classifiers.py"
        )


# =========================
# 6. Resolve model path
# =========================

def resolve_model_path(path_value):
    """
    Đọc đường dẫn model từ file csv.

    Nếu đường dẫn là absolute path thì giữ nguyên.
    Nếu là relative path thì ghép với PROJECT_ROOT.
    """
    model_path = Path(str(path_value))

    if model_path.is_absolute():
        return model_path

    return PROJECT_ROOT / model_path


# =========================
# 7. Load best coarse model
# =========================

def load_best_coarse_model():
    """
    Load coarse model tốt nhất từ coarse_best_model_info.csv.
    """
    info_df = pd.read_csv(COARSE_BEST_INFO_PATH)

    if info_df.empty:
        raise ValueError(f"File rỗng: {COARSE_BEST_INFO_PATH}")

    row = info_df.iloc[0]

    model_name = row["best_model"]
    model_path = resolve_model_path(row["model_path"])

    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy coarse model: {model_path}")

    model = joblib.load(model_path)

    print("========== LOAD BEST COARSE MODEL ==========")
    print(f"Model name: {model_name}")
    print(f"Model path: {model_path}")
    print("============================================\n")

    return model, model_name, model_path


# =========================
# 8. Load best fine models
# =========================

def load_best_fine_models():
    """
    Load fine model tốt nhất cho từng superclass.
    """
    fine_info_df = pd.read_csv(FINE_BEST_INFO_PATH)

    if fine_info_df.empty:
        raise ValueError(f"File rỗng: {FINE_BEST_INFO_PATH}")

    fine_models = {}

    print("========== LOAD BEST FINE MODELS ==========")

    for _, row in fine_info_df.iterrows():
        superclass_id = int(row["superclass_id"])
        superclass_name = str(row["superclass_name"])
        model_name = str(row["model"])
        model_path = resolve_model_path(row["model_path"])

        if not model_path.exists():
            print(f"[WARNING] Không tìm thấy fine model: {model_path}")
            continue

        model = joblib.load(model_path)

        fine_models[superclass_id] = {
            "model": model,
            "model_name": model_name,
            "model_path": model_path,
            "superclass_name": superclass_name,
        }

        print(
            f"Superclass {superclass_id} ({superclass_name}) "
            f"-> {model_name} | {model_path}"
        )

    print("===========================================\n")

    if len(fine_models) == 0:
        raise ValueError("Không load được fine model nào.")

    return fine_models


# =========================
# 9. Load class -> superclass mapping
# =========================

def load_class_to_superclass_mapping():
    """
    Load mapping class_id -> superclass_id.
    """
    mapping_df = pd.read_csv(SUPERCLASS_MAPPING_PATH)

    required_cols = ["class_id", "superclass_id"]

    for col in required_cols:
        if col not in mapping_df.columns:
            raise ValueError(f"{SUPERCLASS_MAPPING_PATH} thiếu cột {col}")

    mapping_df["class_id"] = mapping_df["class_id"].astype(int)
    mapping_df["superclass_id"] = mapping_df["superclass_id"].astype(int)

    class_to_superclass = dict(
        zip(mapping_df["class_id"], mapping_df["superclass_id"])
    )

    superclass_to_classes = (
        mapping_df
        .groupby("superclass_id")["class_id"]
        .apply(lambda x: sorted(list(map(int, x))))
        .to_dict()
    )

    return class_to_superclass, superclass_to_classes


# =========================
# 10. Tạo fallback class
# =========================

def build_fallback_class_by_superclass():
    """
    Tạo fallback class cho từng superclass.

    Nếu một fine model bị thiếu hoặc lỗi,
    ta dự đoán class phổ biến nhất trong superclass đó ở train.csv.
    """
    fallback = {}

    if not TRAIN_SPLIT_PATH.exists():
        return fallback

    train_df = pd.read_csv(TRAIN_SPLIT_PATH)

    if "class_id" not in train_df.columns or "superclass_id" not in train_df.columns:
        return fallback

    for superclass_id, group_df in train_df.groupby("superclass_id"):
        class_counts = group_df["class_id"].value_counts()

        if len(class_counts) > 0:
            fallback[int(superclass_id)] = int(class_counts.index[0])

    return fallback


# =========================
# 11. Load data theo split
# =========================

def load_split_data(split_name):
    """
    Load X_hog, X_fused, y_class, y_superclass cho val hoặc test.
    """
    X_hog = np.load(X_HOG_FILES[split_name])
    X_fused = np.load(X_FUSED_FILES[split_name])

    y_class = np.load(Y_CLASS_FILES[split_name])
    y_superclass = np.load(Y_SUPERCLASS_FILES[split_name])

    if X_hog.shape[0] != X_fused.shape[0]:
        raise ValueError(f"{split_name}: X_hog và X_fused không khớp.")

    if X_hog.shape[0] != y_class.shape[0]:
        raise ValueError(f"{split_name}: X_hog và y_class không khớp.")

    if X_hog.shape[0] != y_superclass.shape[0]:
        raise ValueError(f"{split_name}: X_hog và y_superclass không khớp.")

    print(f"========== LOAD {split_name.upper()} DATA ==========")
    print(f"X_{split_name}_hog: {X_hog.shape}")
    print(f"X_{split_name}_fused: {X_fused.shape}")
    print(f"y_{split_name}: {y_class.shape}")
    print(f"y_{split_name}_superclass: {y_superclass.shape}")
    print("========================================\n")

    return X_hog, X_fused, y_class, y_superclass


# =========================
# 12. Lấy classes_ từ model
# =========================

def get_model_classes(model):
    """
    Lấy danh sách class của model.

    Nếu model là Pipeline thì class nằm trong bước model cuối.
    """
    if hasattr(model, "classes_"):
        return model.classes_

    if hasattr(model, "named_steps"):
        last_step = list(model.named_steps.values())[-1]

        if hasattr(last_step, "classes_"):
            return last_step.classes_

    return None


# =========================
# 13. Chuyển score thành probability-like
# =========================

def softmax(scores):
    """
    Chuyển decision score thành dạng gần giống probability.
    """
    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    sum_exp = np.sum(exp_scores, axis=1, keepdims=True)

    return exp_scores / np.maximum(sum_exp, 1e-12)


def get_probability_like_scores(model, X):
    """
    Lấy score dạng probability-like.

    Ưu tiên:
    1. predict_proba
    2. decision_function + softmax
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T

        return softmax(scores)

    return None


# =========================
# 14. Lấy score cho 1 model và map vào class
# =========================

def build_score_dict(model, X_one):
    """
    Với một sample, lấy score của model và trả về dict:

        class_label -> score
    """
    classes = get_model_classes(model)

    if classes is None:
        return {}

    scores = get_probability_like_scores(model, X_one)

    if scores is None:
        return {}

    scores = scores[0]

    return {
        int(class_label): float(score)
        for class_label, score in zip(classes, scores)
    }


# =========================
# 15. Dự đoán hierarchical cho một sample
# =========================

def predict_one_sample(
    coarse_model,
    fine_models,
    X_hog_one,
    X_fused_one,
    fallback_class_by_superclass
):
    """
    Dự đoán một sample theo hard hierarchical flow:

    1. Coarse model dự đoán superclass
    2. Chọn fine model của superclass đó
    3. Fine model dự đoán class_id
    """
    pred_superclass = int(coarse_model.predict(X_hog_one)[0])

    if pred_superclass in fine_models:
        fine_model = fine_models[pred_superclass]["model"]
        pred_class = int(fine_model.predict(X_fused_one)[0])
        fine_model_name = fine_models[pred_superclass]["model_name"]
    else:
        pred_class = fallback_class_by_superclass.get(pred_superclass, -1)
        fine_model_name = "fallback_most_frequent"

    return pred_superclass, pred_class, fine_model_name


# =========================
# 16. Tạo soft hierarchical score matrix
# =========================

def compute_soft_hierarchical_scores(
    coarse_model,
    fine_models,
    X_hog,
    X_fused,
    global_classes,
    class_to_superclass
):
    """
    Tạo score matrix cho toàn bộ class để tính ROC-AUC.

    Công thức ý tưởng:

        Score(class) = Score(superclass) * Score(class | superclass)

    Lưu ý:
    - Score này dùng để đánh giá ROC-AUC.
    - Prediction chính vẫn dùng hard hierarchical flow.
    """
    n_samples = X_hog.shape[0]
    n_classes = len(global_classes)

    class_index = {
        int(class_id): idx
        for idx, class_id in enumerate(global_classes)
    }

    score_matrix = np.zeros((n_samples, n_classes), dtype=np.float32)

    for i in range(n_samples):
        X_hog_one = X_hog[i:i + 1]
        X_fused_one = X_fused[i:i + 1]

        coarse_score_dict = build_score_dict(coarse_model, X_hog_one)

        for superclass_id, fine_info in fine_models.items():
            fine_model = fine_info["model"]

            fine_score_dict = build_score_dict(fine_model, X_fused_one)

            superclass_score = coarse_score_dict.get(int(superclass_id), 0.0)

            for class_id, fine_score in fine_score_dict.items():
                true_superclass = class_to_superclass.get(int(class_id), None)

                if true_superclass != int(superclass_id):
                    continue

                if int(class_id) not in class_index:
                    continue

                col_idx = class_index[int(class_id)]

                score_matrix[i, col_idx] = superclass_score * fine_score

        row_sum = score_matrix[i].sum()

        if row_sum > 0:
            score_matrix[i] = score_matrix[i] / row_sum

    return score_matrix


# =========================
# 17. Predict toàn bộ split
# =========================

def predict_hierarchical_split(
    split_name,
    coarse_model,
    fine_models,
    fallback_class_by_superclass,
    class_to_superclass,
    global_classes
):
    """
    Predict hierarchical cho val hoặc test.
    """
    X_hog, X_fused, y_true_class, y_true_superclass = load_split_data(split_name)

    pred_superclasses = []
    pred_classes = []
    fine_model_names = []

    start_time = time.time()

    for i in range(X_hog.shape[0]):
        X_hog_one = X_hog[i:i + 1]
        X_fused_one = X_fused[i:i + 1]

        pred_superclass, pred_class, fine_model_name = predict_one_sample(
            coarse_model=coarse_model,
            fine_models=fine_models,
            X_hog_one=X_hog_one,
            X_fused_one=X_fused_one,
            fallback_class_by_superclass=fallback_class_by_superclass
        )

        pred_superclasses.append(pred_superclass)
        pred_classes.append(pred_class)
        fine_model_names.append(fine_model_name)

    total_predict_time = time.time() - start_time

    pred_superclasses = np.array(pred_superclasses, dtype=np.int64)
    pred_classes = np.array(pred_classes, dtype=np.int64)

    score_matrix = compute_soft_hierarchical_scores(
        coarse_model=coarse_model,
        fine_models=fine_models,
        X_hog=X_hog,
        X_fused=X_fused,
        global_classes=global_classes,
        class_to_superclass=class_to_superclass
    )

    return {
        "split_name": split_name,
        "X_hog": X_hog,
        "X_fused": X_fused,
        "y_true_class": y_true_class,
        "y_true_superclass": y_true_superclass,
        "pred_superclass": pred_superclasses,
        "pred_class": pred_classes,
        "fine_model_names": fine_model_names,
        "score_matrix": score_matrix,
        "total_predict_time": total_predict_time,
    }


# =========================
# 18. Tính ROC-AUC
# =========================

def compute_roc_auc(y_true, score_matrix, global_classes):
    """
    Tính ROC-AUC macro One-vs-Rest cho class chi tiết.

    Nếu không tính được thì trả về NaN.
    """
    try:
        y_true_bin = label_binarize(y_true, classes=global_classes)

        if y_true_bin.shape[1] <= 1:
            return np.nan

        if score_matrix.shape[1] != y_true_bin.shape[1]:
            return np.nan

        return roc_auc_score(
            y_true_bin,
            score_matrix,
            average="macro",
            multi_class="ovr"
        )

    except Exception:
        return np.nan


# =========================
# 19. Evaluate split
# =========================

def evaluate_prediction_result(prediction_result, global_classes):
    """
    Đánh giá hierarchical prediction.
    """
    split_name = prediction_result["split_name"]

    y_true_class = prediction_result["y_true_class"]
    y_true_superclass = prediction_result["y_true_superclass"]

    pred_class = prediction_result["pred_class"]
    pred_superclass = prediction_result["pred_superclass"]

    score_matrix = prediction_result["score_matrix"]

    class_accuracy = accuracy_score(y_true_class, pred_class)
    class_macro_f1 = f1_score(y_true_class, pred_class, average="macro", zero_division=0)
    class_weighted_f1 = f1_score(y_true_class, pred_class, average="weighted", zero_division=0)

    superclass_accuracy = accuracy_score(y_true_superclass, pred_superclass)
    superclass_macro_f1 = f1_score(
        y_true_superclass,
        pred_superclass,
        average="macro",
        zero_division=0
    )

    roc_auc = compute_roc_auc(
        y_true=y_true_class,
        score_matrix=score_matrix,
        global_classes=global_classes
    )

    result = {
        "task": "hierarchical_classification",
        "split": split_name,
        "num_samples": len(y_true_class),
        "num_classes": len(global_classes),
        "class_accuracy": class_accuracy,
        "class_macro_f1": class_macro_f1,
        "class_weighted_f1": class_weighted_f1,
        "class_roc_auc_macro_ovr": roc_auc,
        "superclass_accuracy": superclass_accuracy,
        "superclass_macro_f1": superclass_macro_f1,
        "total_predict_time_sec": prediction_result["total_predict_time"],
        "avg_predict_time_per_sample_sec": prediction_result["total_predict_time"] / max(len(y_true_class), 1),
    }

    return result


# =========================
# 20. Lưu prediction csv
# =========================

def save_prediction_csv(prediction_result):
    """
    Lưu prediction chi tiết từng sample.
    """
    split_name = prediction_result["split_name"]

    df = pd.DataFrame({
        "true_class_id": prediction_result["y_true_class"],
        "pred_class_id": prediction_result["pred_class"],
        "true_superclass_id": prediction_result["y_true_superclass"],
        "pred_superclass_id": prediction_result["pred_superclass"],
        "fine_model_used": prediction_result["fine_model_names"],
    })

    df["class_correct"] = df["true_class_id"] == df["pred_class_id"]
    df["superclass_correct"] = df["true_superclass_id"] == df["pred_superclass_id"]

    output_path = REPORT_DIR / f"hierarchical_{split_name}_predictions.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 21. Lưu classification report
# =========================

def save_classification_reports(prediction_result):
    """
    Lưu classification report cho class_id và superclass_id.
    """
    split_name = prediction_result["split_name"]

    y_true_class = prediction_result["y_true_class"]
    pred_class = prediction_result["pred_class"]

    y_true_superclass = prediction_result["y_true_superclass"]
    pred_superclass = prediction_result["pred_superclass"]

    class_report = classification_report(
        y_true_class,
        pred_class,
        output_dict=True,
        zero_division=0
    )

    class_report_df = pd.DataFrame(class_report).transpose()

    class_report_path = REPORT_DIR / f"hierarchical_{split_name}_class_report.csv"
    class_report_df.to_csv(class_report_path, encoding="utf-8-sig")

    print(f"[SAVE] {class_report_path}")

    superclass_report = classification_report(
        y_true_superclass,
        pred_superclass,
        output_dict=True,
        zero_division=0
    )

    superclass_report_df = pd.DataFrame(superclass_report).transpose()

    superclass_report_path = REPORT_DIR / f"hierarchical_{split_name}_superclass_report.csv"
    superclass_report_df.to_csv(superclass_report_path, encoding="utf-8-sig")

    print(f"[SAVE] {superclass_report_path}")


# =========================
# 22. Lưu confusion matrix
# =========================

def save_confusion_matrices(prediction_result):
    """
    Lưu confusion matrix cho class_id và superclass_id.
    """
    split_name = prediction_result["split_name"]

    y_true_class = prediction_result["y_true_class"]
    pred_class = prediction_result["pred_class"]

    y_true_superclass = prediction_result["y_true_superclass"]
    pred_superclass = prediction_result["pred_superclass"]

    class_labels = sorted(np.unique(np.concatenate([y_true_class, pred_class])))

    class_cm = confusion_matrix(
        y_true_class,
        pred_class,
        labels=class_labels
    )

    class_cm_df = pd.DataFrame(
        class_cm,
        index=class_labels,
        columns=class_labels
    )

    class_cm_path = METRIC_DIR / f"hierarchical_{split_name}_class_confusion_matrix.csv"
    class_cm_df.to_csv(class_cm_path, encoding="utf-8-sig")

    print(f"[SAVE] {class_cm_path}")

    super_labels = sorted(np.unique(np.concatenate([y_true_superclass, pred_superclass])))

    super_names = [
        SUPERCLASS_NAMES.get(int(label), f"superclass_{label}")
        for label in super_labels
    ]

    super_cm = confusion_matrix(
        y_true_superclass,
        pred_superclass,
        labels=super_labels
    )

    super_cm_df = pd.DataFrame(
        super_cm,
        index=super_names,
        columns=super_names
    )

    super_cm_path = METRIC_DIR / f"hierarchical_{split_name}_superclass_confusion_matrix.csv"
    super_cm_df.to_csv(super_cm_path, encoding="utf-8-sig")

    print(f"[SAVE] {super_cm_path}")


# =========================
# 23. Lưu numpy prediction
# =========================

def save_numpy_predictions(prediction_result):
    """
    Lưu y_pred class và superclass dạng .npy.
    """
    split_name = prediction_result["split_name"]

    pred_class_path = FEATURE_DIR / f"y_{split_name}_pred_hierarchical.npy"
    pred_super_path = FEATURE_DIR / f"y_{split_name}_pred_superclass_hierarchical.npy"

    np.save(pred_class_path, prediction_result["pred_class"])
    np.save(pred_super_path, prediction_result["pred_superclass"])

    print(f"[SAVE] {pred_class_path}")
    print(f"[SAVE] {pred_super_path}")


# =========================
# 24. Lưu kết quả tổng hợp
# =========================

def save_summary_results(results):
    """
    Lưu kết quả hierarchical val/test.
    """
    results_df = pd.DataFrame(results)

    output_path = METRIC_DIR / "hierarchical_results.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")

    print("\n========== HIERARCHICAL RESULTS ==========")

    display_cols = [
        "split",
        "class_accuracy",
        "class_macro_f1",
        "class_roc_auc_macro_ovr",
        "superclass_accuracy",
        "superclass_macro_f1",
        "avg_predict_time_per_sample_sec",
    ]

    print(results_df[display_cols].to_string(index=False))

    print("==========================================\n")


# =========================
# 25. Xử lý một split
# =========================

def process_split(
    split_name,
    coarse_model,
    fine_models,
    fallback_class_by_superclass,
    class_to_superclass,
    global_classes
):
    """
    Predict + evaluate + save cho một split.
    """
    print(f"\n\n========== HIERARCHICAL PREDICT: {split_name.upper()} ==========")

    prediction_result = predict_hierarchical_split(
        split_name=split_name,
        coarse_model=coarse_model,
        fine_models=fine_models,
        fallback_class_by_superclass=fallback_class_by_superclass,
        class_to_superclass=class_to_superclass,
        global_classes=global_classes
    )

    result = evaluate_prediction_result(
        prediction_result=prediction_result,
        global_classes=global_classes
    )

    save_prediction_csv(prediction_result)
    save_classification_reports(prediction_result)
    save_confusion_matrices(prediction_result)
    save_numpy_predictions(prediction_result)

    print(f"[RESULT] Split: {split_name}")
    print(f"         Class Accuracy:      {result['class_accuracy']:.4f}")
    print(f"         Class Macro-F1:      {result['class_macro_f1']:.4f}")
    print(f"         Class ROC-AUC:       {result['class_roc_auc_macro_ovr']}")
    print(f"         Superclass Accuracy: {result['superclass_accuracy']:.4f}")
    print(f"         Superclass Macro-F1: {result['superclass_macro_f1']:.4f}")

    return result


# =========================
# 26. Hàm main
# =========================

def main():
    print("========== PREDICT HIERARCHICAL MODEL ==========")

    check_required_files()

    coarse_model, coarse_model_name, coarse_model_path = load_best_coarse_model()
    fine_models = load_best_fine_models()

    class_to_superclass, superclass_to_classes = load_class_to_superclass_mapping()
    fallback_class_by_superclass = build_fallback_class_by_superclass()

    y_val = np.load(Y_CLASS_FILES["val"])
    y_test = np.load(Y_CLASS_FILES["test"])

    global_classes = sorted(np.unique(np.concatenate([y_val, y_test])))

    print("========== GLOBAL INFO ==========")
    print(f"Global classes: {global_classes}")
    print(f"Number of global classes: {len(global_classes)}")
    print(f"Superclass to classes: {superclass_to_classes}")
    print(f"Fallback class by superclass: {fallback_class_by_superclass}")
    print("=================================\n")

    results = []

    for split_name in ["val", "test"]:
        result = process_split(
            split_name=split_name,
            coarse_model=coarse_model,
            fine_models=fine_models,
            fallback_class_by_superclass=fallback_class_by_superclass,
            class_to_superclass=class_to_superclass,
            global_classes=global_classes
        )

        results.append(result)

    save_summary_results(results)

    print("\n[DONE] Hoàn thành hierarchical prediction.")


if __name__ == "__main__":
    main()