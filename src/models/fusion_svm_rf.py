from pathlib import Path
import time
import warnings
from collections import defaultdict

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
# fusion_svm_rf.py
#
# Nhiệm vụ:
# - Load coarse model tốt nhất
# - Load fine SVM và fine Random Forest của từng superclass
# - Dự đoán theo hướng hierarchical + classifier fusion:
#
#   image
#   ↓
#   HOG feature
#   ↓
#   Coarse SVM dự đoán superclass
#   ↓
#   Chọn fine SVM + fine RF của superclass đó
#   ↓
#   Fused feature: HOG + LBP + Gabor
#   ↓
#   SVM score + RF score
#   ↓
#   class_id cuối cùng
#
# Đây là phần multi-classifier fusion giống ý tưởng bài báo.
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
# 2. Feature input
# =========================
#
# Coarse stage:
# - dùng HOG
#
# Fine stage:
# - dùng fused feature: HOG + LBP + Gabor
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
# 3. File model info
# =========================

COARSE_BEST_INFO_PATH = METRIC_DIR / "coarse_best_model_info.csv"
FINE_RESULTS_PATH = METRIC_DIR / "fine_classifiers_results.csv"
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
    required_files = [
        COARSE_BEST_INFO_PATH,
        FINE_RESULTS_PATH,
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
            "Thiếu file input. Hãy chạy trước:\n"
            "1. train_coarse_svm.py\n"
            "2. train_fine_classifiers.py"
        )


# =========================
# 6. Resolve model path
# =========================

def resolve_model_path(path_value):
    model_path = Path(str(path_value))

    if model_path.is_absolute():
        return model_path

    return PROJECT_ROOT / model_path


# =========================
# 7. Load best coarse model
# =========================

def load_best_coarse_model():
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

    return model, model_name


# =========================
# 8. Load fine SVM + RF models
# =========================

def load_fine_svm_rf_models():
    """
    Load fine SVM và Random Forest cho từng superclass.

    File train_fine_classifiers.py đã tạo các model dạng:

    fine_superclass_1_prohibitory_svm.pkl
    fine_superclass_1_prohibitory_random_forest.pkl
    """
    results_df = pd.read_csv(FINE_RESULTS_PATH)

    if results_df.empty:
        raise ValueError(f"File rỗng: {FINE_RESULTS_PATH}")

    fine_models = {}

    print("========== LOAD FINE SVM + RF MODELS ==========")

    for _, row in results_df.iterrows():
        superclass_id = int(row["superclass_id"])
        superclass_name = str(row["superclass_name"])
        model_name = str(row["model"])

        if model_name not in ["svm", "random_forest", "dummy"]:
            continue

        model_path = MODEL_DIR / f"fine_superclass_{superclass_id}_{superclass_name}_{model_name}.pkl"

        if not model_path.exists():
            print(f"[WARNING] Không tìm thấy model: {model_path}")
            continue

        model = joblib.load(model_path)

        if superclass_id not in fine_models:
            fine_models[superclass_id] = {
                "superclass_name": superclass_name,
                "models": {}
            }

        fine_models[superclass_id]["models"][model_name] = model

        print(
            f"Superclass {superclass_id} ({superclass_name}) "
            f"-> {model_name} | {model_path}"
        )

    print("================================================\n")

    if len(fine_models) == 0:
        raise ValueError("Không load được fine model nào.")

    return fine_models


# =========================
# 9. Load mapping class -> superclass
# =========================

def load_class_to_superclass_mapping():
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
# 10. Fallback class
# =========================

def build_fallback_class_by_superclass():
    """
    Nếu thiếu fine model ở một superclass nào đó,
    dùng class phổ biến nhất trong superclass đó ở train.csv.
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
# 11. Load data split
# =========================

def load_split_data(split_name):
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
# 12. Lấy classes từ model
# =========================

def get_model_classes(model):
    if hasattr(model, "classes_"):
        return model.classes_

    if hasattr(model, "named_steps"):
        last_step = list(model.named_steps.values())[-1]

        if hasattr(last_step, "classes_"):
            return last_step.classes_

    return None


# =========================
# 13. Softmax cho decision score
# =========================

def softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    scores = scores - np.max(scores, axis=1, keepdims=True)

    exp_scores = np.exp(scores)
    sum_exp = np.sum(exp_scores, axis=1, keepdims=True)

    return exp_scores / np.maximum(sum_exp, 1e-12)


# =========================
# 14. Lấy score dạng probability-like
# =========================

def get_probability_like_scores(model, X):
    """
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
# 15. Tạo score dict cho 1 model
# =========================

def build_score_dict(model, X_one):
    """
    Trả về:
        class_label -> score
    """
    classes = get_model_classes(model)

    if classes is None:
        return {}

    scores = get_probability_like_scores(model, X_one)

    if scores is None:
        pred = int(model.predict(X_one)[0])
        return {pred: 1.0}

    scores = scores[0]

    score_dict = {
        int(class_label): float(score)
        for class_label, score in zip(classes, scores)
    }

    total = sum(score_dict.values())

    if total > 0:
        score_dict = {
            class_id: score / total
            for class_id, score in score_dict.items()
        }

    return score_dict


# =========================
# 16. Fusion score của SVM + RF
# =========================

def fuse_svm_rf_scores(model_group, X_one):
    """
    Cộng score của SVM và Random Forest.

    Nếu có cả hai:
        final_score = svm_score + rf_score

    Nếu chỉ có một:
        dùng score của model đó

    Nếu chỉ có dummy:
        dùng dummy prediction.
    """
    models = model_group["models"]

    score_dicts = []

    if "svm" in models:
        score_dicts.append(build_score_dict(models["svm"], X_one))

    if "random_forest" in models:
        score_dicts.append(build_score_dict(models["random_forest"], X_one))

    if len(score_dicts) == 0 and "dummy" in models:
        score_dicts.append(build_score_dict(models["dummy"], X_one))

    fused_scores = defaultdict(float)

    for score_dict in score_dicts:
        for class_id, score in score_dict.items():
            fused_scores[int(class_id)] += float(score)

    fused_scores = dict(fused_scores)

    total = sum(fused_scores.values())

    if total > 0:
        fused_scores = {
            class_id: score / total
            for class_id, score in fused_scores.items()
        }

    return fused_scores


# =========================
# 17. Predict fine bằng SVM + RF fusion
# =========================

def predict_fine_with_fusion(
    pred_superclass,
    fine_models,
    X_fused_one,
    fallback_class_by_superclass
):
    """
    Dự đoán class chi tiết bằng fusion SVM + RF
    trong superclass đã được coarse model dự đoán.
    """
    if pred_superclass not in fine_models:
        fallback_class = fallback_class_by_superclass.get(pred_superclass, -1)
        return fallback_class, "fallback_most_frequent", {fallback_class: 1.0}

    model_group = fine_models[pred_superclass]

    fused_scores = fuse_svm_rf_scores(model_group, X_fused_one)

    if len(fused_scores) == 0:
        fallback_class = fallback_class_by_superclass.get(pred_superclass, -1)
        return fallback_class, "fallback_most_frequent", {fallback_class: 1.0}

    pred_class = max(fused_scores, key=fused_scores.get)

    available_models = list(model_group["models"].keys())
    fusion_name = "+".join(available_models)

    return int(pred_class), fusion_name, fused_scores


# =========================
# 18. Predict một sample
# =========================

def predict_one_sample(
    coarse_model,
    fine_models,
    X_hog_one,
    X_fused_one,
    fallback_class_by_superclass
):
    pred_superclass = int(coarse_model.predict(X_hog_one)[0])

    pred_class, fusion_name, fused_scores = predict_fine_with_fusion(
        pred_superclass=pred_superclass,
        fine_models=fine_models,
        X_fused_one=X_fused_one,
        fallback_class_by_superclass=fallback_class_by_superclass
    )

    return pred_superclass, pred_class, fusion_name, fused_scores


# =========================
# 19. Score matrix để tính ROC-AUC
# =========================

def compute_fusion_score_matrix(
    coarse_model,
    fine_models,
    X_hog,
    X_fused,
    global_classes,
    class_to_superclass
):
    """
    Tạo score matrix cho tất cả class.

    Công thức:

        Score(class) = Score(superclass) * FusionScore(class | superclass)

    Trong đó:

        FusionScore = SVM score + RF score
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

        for superclass_id, model_group in fine_models.items():
            superclass_score = coarse_score_dict.get(int(superclass_id), 0.0)

            fine_score_dict = fuse_svm_rf_scores(model_group, X_fused_one)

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
# 20. Predict toàn bộ split
# =========================

def predict_fusion_split(
    split_name,
    coarse_model,
    fine_models,
    fallback_class_by_superclass,
    class_to_superclass,
    global_classes
):
    X_hog, X_fused, y_true_class, y_true_superclass = load_split_data(split_name)

    pred_superclasses = []
    pred_classes = []
    fusion_names = []

    start_time = time.time()

    for i in range(X_hog.shape[0]):
        X_hog_one = X_hog[i:i + 1]
        X_fused_one = X_fused[i:i + 1]

        pred_superclass, pred_class, fusion_name, fused_scores = predict_one_sample(
            coarse_model=coarse_model,
            fine_models=fine_models,
            X_hog_one=X_hog_one,
            X_fused_one=X_fused_one,
            fallback_class_by_superclass=fallback_class_by_superclass
        )

        pred_superclasses.append(pred_superclass)
        pred_classes.append(pred_class)
        fusion_names.append(fusion_name)

    total_predict_time = time.time() - start_time

    pred_superclasses = np.array(pred_superclasses, dtype=np.int64)
    pred_classes = np.array(pred_classes, dtype=np.int64)

    score_matrix = compute_fusion_score_matrix(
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
        "fusion_used": fusion_names,
        "score_matrix": score_matrix,
        "total_predict_time": total_predict_time,
    }


# =========================
# 21. Tính ROC-AUC
# =========================

def compute_roc_auc(y_true, score_matrix, global_classes):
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
# 22. Evaluate prediction
# =========================

def evaluate_prediction_result(prediction_result, global_classes):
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
        "task": "hierarchical_svm_rf_fusion",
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
# 23. Lưu prediction csv
# =========================

def save_prediction_csv(prediction_result):
    split_name = prediction_result["split_name"]

    df = pd.DataFrame({
        "true_class_id": prediction_result["y_true_class"],
        "pred_class_id": prediction_result["pred_class"],
        "true_superclass_id": prediction_result["y_true_superclass"],
        "pred_superclass_id": prediction_result["pred_superclass"],
        "fusion_used": prediction_result["fusion_used"],
    })

    df["class_correct"] = df["true_class_id"] == df["pred_class_id"]
    df["superclass_correct"] = df["true_superclass_id"] == df["pred_superclass_id"]

    output_path = REPORT_DIR / f"fusion_svm_rf_{split_name}_predictions.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {output_path}")


# =========================
# 24. Lưu classification report
# =========================

def save_classification_reports(prediction_result):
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

    class_report_path = REPORT_DIR / f"fusion_svm_rf_{split_name}_class_report.csv"
    class_report_df.to_csv(class_report_path, encoding="utf-8-sig")

    print(f"[SAVE] {class_report_path}")

    superclass_report = classification_report(
        y_true_superclass,
        pred_superclass,
        output_dict=True,
        zero_division=0
    )

    superclass_report_df = pd.DataFrame(superclass_report).transpose()

    superclass_report_path = REPORT_DIR / f"fusion_svm_rf_{split_name}_superclass_report.csv"
    superclass_report_df.to_csv(superclass_report_path, encoding="utf-8-sig")

    print(f"[SAVE] {superclass_report_path}")


# =========================
# 25. Lưu confusion matrix
# =========================

def save_confusion_matrices(prediction_result):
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

    class_cm_path = METRIC_DIR / f"fusion_svm_rf_{split_name}_class_confusion_matrix.csv"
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

    super_cm_path = METRIC_DIR / f"fusion_svm_rf_{split_name}_superclass_confusion_matrix.csv"
    super_cm_df.to_csv(super_cm_path, encoding="utf-8-sig")

    print(f"[SAVE] {super_cm_path}")


# =========================
# 26. Lưu numpy prediction
# =========================

def save_numpy_predictions(prediction_result):
    split_name = prediction_result["split_name"]

    pred_class_path = FEATURE_DIR / f"y_{split_name}_pred_fusion_svm_rf.npy"
    pred_super_path = FEATURE_DIR / f"y_{split_name}_pred_superclass_fusion_svm_rf.npy"

    np.save(pred_class_path, prediction_result["pred_class"])
    np.save(pred_super_path, prediction_result["pred_superclass"])

    print(f"[SAVE] {pred_class_path}")
    print(f"[SAVE] {pred_super_path}")


# =========================
# 27. Lưu kết quả tổng hợp
# =========================

def save_summary_results(results):
    results_df = pd.DataFrame(results)

    output_path = METRIC_DIR / "fusion_svm_rf_results.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n[SAVE] {output_path}")

    print("\n========== SVM + RF FUSION RESULTS ==========")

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

    print("=============================================\n")


# =========================
# 28. Xử lý một split
# =========================

def process_split(
    split_name,
    coarse_model,
    fine_models,
    fallback_class_by_superclass,
    class_to_superclass,
    global_classes
):
    print(f"\n\n========== SVM + RF FUSION PREDICT: {split_name.upper()} ==========")

    prediction_result = predict_fusion_split(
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
# 29. Hàm main
# =========================

def main():
    print("========== SVM + RANDOM FOREST FUSION ==========")

    check_required_files()

    coarse_model, coarse_model_name = load_best_coarse_model()
    fine_models = load_fine_svm_rf_models()

    class_to_superclass, superclass_to_classes = load_class_to_superclass_mapping()
    fallback_class_by_superclass = build_fallback_class_by_superclass()

    y_val = np.load(Y_CLASS_FILES["val"])
    y_test = np.load(Y_CLASS_FILES["test"])

    global_classes = sorted(np.unique(np.concatenate([y_val, y_test])))

    print("========== GLOBAL INFO ==========")
    print(f"Coarse model: {coarse_model_name}")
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

    print("\n[DONE] Hoàn thành SVM + RF fusion.")


if __name__ == "__main__":
    main()