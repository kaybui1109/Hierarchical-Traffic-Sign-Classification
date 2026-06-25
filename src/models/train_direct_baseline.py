from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# =========================
# PATH UTILS
# =========================

def get_project_root():
    """
    File này nằm ở: src/models/train_direct_baseline.py
    Project root = parents[2]
    """
    return Path(__file__).resolve().parents[2]


def make_output_dirs(root):
    output_dirs = {
        "models": root / "outputs" / "models",
        "reports": root / "outputs" / "reports",
        "metrics": root / "outputs" / "metrics",
        "summary": root / "outputs" / "summary",
    }

    for folder in output_dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    return output_dirs


# =========================
# FIND AND LOAD FEATURES
# =========================

def find_feature_file(root, feature_name, split_name):
    """
    Tự tìm X_train / X_val / X_test theo feature.
    """

    patterns = [
        f"**/{feature_name}/X_{split_name}.npy",
        f"**/{feature_name}_X_{split_name}.npy",
        f"**/X_{split_name}_{feature_name}.npy",
        f"**/*{feature_name}*X_{split_name}*.npy",
    ]

    candidates = []

    for pattern in patterns:
        candidates.extend(list(root.glob(pattern)))

    candidates = [
        p for p in candidates
        if feature_name.lower() in str(p).lower()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy X_{split_name}.npy cho feature: {feature_name}"
        )

    candidates = sorted(candidates, key=lambda p: len(str(p)))
    return candidates[0]


def find_label_file(root, feature_name, split_name):
    """
    Tự tìm y_train / y_val / y_test.
    Nếu label không nằm riêng theo feature thì lấy label chung.
    """

    patterns = [
        f"**/{feature_name}/y_{split_name}.npy",
        f"**/{feature_name}_y_{split_name}.npy",
        f"**/y_{split_name}_{feature_name}.npy",
        f"**/*{feature_name}*y_{split_name}*.npy",
        f"**/y_{split_name}.npy",
    ]

    candidates = []

    for pattern in patterns:
        candidates.extend(list(root.glob(pattern)))

    # Ưu tiên file label có liên quan feature
    feature_candidates = [
        p for p in candidates
        if feature_name.lower() in str(p).lower()
    ]

    if feature_candidates:
        feature_candidates = sorted(feature_candidates, key=lambda p: len(str(p)))
        return feature_candidates[0]

    # Nếu không có label theo feature thì lấy label chung
    generic_candidates = list(root.glob(f"**/y_{split_name}.npy"))

    if not generic_candidates:
        raise FileNotFoundError(
            f"Không tìm thấy y_{split_name}.npy"
        )

    generic_candidates = sorted(generic_candidates, key=lambda p: len(str(p)))
    return generic_candidates[0]


def load_feature_set(feature_name):
    root = get_project_root()

    X_train_path = find_feature_file(root, feature_name, "train")
    X_val_path = find_feature_file(root, feature_name, "val")
    X_test_path = find_feature_file(root, feature_name, "test")

    y_train_path = find_label_file(root, feature_name, "train")
    y_val_path = find_label_file(root, feature_name, "val")
    y_test_path = find_label_file(root, feature_name, "test")

    X_train = np.load(X_train_path, allow_pickle=True)
    X_val = np.load(X_val_path, allow_pickle=True)
    X_test = np.load(X_test_path, allow_pickle=True)

    y_train = np.load(y_train_path, allow_pickle=True)
    y_val = np.load(y_val_path, allow_pickle=True)
    y_test = np.load(y_test_path, allow_pickle=True)

    print(f"[LOAD] Feature set: {feature_name}", flush=True)
    print(f"       X_train: {X_train.shape}, y_train: {y_train.shape}", flush=True)
    print(f"       X_val:   {X_val.shape}, y_val:   {y_val.shape}", flush=True)
    print(f"       X_test:  {X_test.shape}, y_test:  {y_test.shape}", flush=True)

    return X_train, X_val, X_test, y_train, y_val, y_test


# =========================
# MODELS
# =========================

def build_models():
    """
    Bản fast baseline.
    Có RBF SVM trong dict nhưng sẽ skip khi chạy để tránh quá lâu.
    """

    models = {
        "linear_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(
                C=1.0,
                dual=False,
                max_iter=3000,
                tol=1e-3,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        ),

        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1
            ))
        ]),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                max_iter=1000,
                solver="saga",
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            ))
        ])
    }

    return models


def should_skip_model(feature_name, model_name):
    """
    Skip các tổ hợp chạy lâu để lấy kết quả nhanh.
    """

    feature_name = feature_name.lower()
    model_name = model_name.lower()

    if model_name == "rbf_svm":
        return True, "RBF SVM chạy lâu nên skip trong bản fast baseline"

    if feature_name == "gabor" and model_name == "linear_svm":
        return True, "Gabor + Linear SVM bị bottleneck thời gian huấn luyện"

    if feature_name == "gabor" and model_name == "knn":
        return True, "Gabor + KNN predict chậm do số chiều feature cao"

    return False, ""


# =========================
# TRAIN AND EVALUATE
# =========================

def train_and_evaluate(
    model,
    model_name,
    feature_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test
):
    root = get_project_root()
    output_dirs = make_output_dirs(root)

    print(
        f"\n----- Training model: {model_name} | Feature: {feature_name} -----",
        flush=True
    )

    start_time = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start_time

    print(f"[TIME] Training done in {train_time:.2f} seconds", flush=True)

    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    val_acc = accuracy_score(y_val, y_val_pred)
    val_macro_f1 = f1_score(y_val, y_val_pred, average="macro")

    test_acc = accuracy_score(y_test, y_test_pred)
    test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")

    save_name = f"direct_{feature_name}_{model_name}"

    model_path = output_dirs["models"] / f"{save_name}.pkl"
    report_path = output_dirs["reports"] / f"{save_name}_test_classification_report.csv"
    cm_path = output_dirs["metrics"] / f"{save_name}_test_confusion_matrix.csv"

    joblib.dump(model, model_path)

    report = classification_report(
        y_test,
        y_test_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(report_path, index=True, encoding="utf-8-sig")

    cm = confusion_matrix(y_test, y_test_pred)
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(cm_path, index=False, encoding="utf-8-sig")

    print(f"[SAVE] {model_path}", flush=True)
    print(f"[SAVE] {report_path}", flush=True)
    print(f"[SAVE] {cm_path}", flush=True)

    print(f"[RESULT] Val Accuracy:  {val_acc:.4f}", flush=True)
    print(f"[RESULT] Val Macro-F1:  {val_macro_f1:.4f}", flush=True)
    print(f"[RESULT] Test Accuracy: {test_acc:.4f}", flush=True)
    print(f"[RESULT] Test Macro-F1: {test_macro_f1:.4f}", flush=True)

    return {
        "feature": feature_name,
        "model": model_name,
        "status": "done",
        "reason": "",
        "train_time_sec": round(train_time, 2),
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "model_path": str(model_path),
        "report_path": str(report_path),
        "confusion_matrix_path": str(cm_path)
    }


# =========================
# MAIN
# =========================

def main():
    print("========== TRAIN DIRECT BASELINE MODELS ==========", flush=True)

    root = get_project_root()
    output_dirs = make_output_dirs(root)

    feature_sets = ["hog", "lbp", "gabor"]
    models = build_models()

    all_results = []

    for feature_name in feature_sets:
        print(
            f"\n\n================ FEATURE SET: {feature_name.upper()} ================",
            flush=True
        )

        try:
            X_train, X_val, X_test, y_train, y_val, y_test = load_feature_set(feature_name)
        except Exception as e:
            print(f"[ERROR] Không load được feature set: {feature_name}", flush=True)
            print(f"[ERROR] {e}", flush=True)

            all_results.append({
                "feature": feature_name,
                "model": "",
                "status": "load_error",
                "reason": str(e)
            })
            continue

        for model_name, model in models.items():
            skip, reason = should_skip_model(feature_name, model_name)

            if skip:
                print(
                    f"\n[SKIP] {model_name} | Feature: {feature_name} | Reason: {reason}",
                    flush=True
                )

                all_results.append({
                    "feature": feature_name,
                    "model": model_name,
                    "status": "skipped",
                    "reason": reason
                })
                continue

            try:
                result = train_and_evaluate(
                    model=model,
                    model_name=model_name,
                    feature_name=feature_name,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    X_test=X_test,
                    y_test=y_test
                )

                all_results.append(result)

            except KeyboardInterrupt:
                print("\n[STOP] Người dùng dừng chương trình bằng Ctrl + C.", flush=True)

                partial_df = pd.DataFrame(all_results)
                partial_path = output_dirs["summary"] / "direct_baseline_summary_partial.csv"
                partial_df.to_csv(partial_path, index=False, encoding="utf-8-sig")

                print(f"[SAVE] Partial summary: {partial_path}", flush=True)
                return

            except Exception as e:
                print(f"[ERROR] Lỗi khi train {model_name} với {feature_name}", flush=True)
                print(f"[ERROR] {e}", flush=True)

                all_results.append({
                    "feature": feature_name,
                    "model": model_name,
                    "status": "error",
                    "reason": str(e)
                })

    summary_df = pd.DataFrame(all_results)

    summary_path = output_dirs["summary"] / "direct_baseline_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n========== DONE TRAIN DIRECT BASELINE ==========", flush=True)
    print(f"[SAVE] Summary: {summary_path}", flush=True)

    done_df = summary_df[summary_df["status"] == "done"].copy()

    if not done_df.empty:
        done_df = done_df.sort_values(
            by=["test_macro_f1", "test_accuracy"],
            ascending=False
        )

        best_path = output_dirs["summary"] / "direct_baseline_best_results.csv"
        done_df.to_csv(best_path, index=False, encoding="utf-8-sig")

        print(f"[SAVE] Best results: {best_path}", flush=True)

        print("\n========== TOP RESULTS ==========", flush=True)
        print(
            done_df[
                [
                    "feature",
                    "model",
                    "test_accuracy",
                    "test_macro_f1",
                    "train_time_sec"
                ]
            ].head(10).to_string(index=False),
            flush=True
        )


if __name__ == "__main__":
    main()