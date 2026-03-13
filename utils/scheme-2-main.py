import os
import json
import numpy as np
from itertools import product
from collections import Counter
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# ==========================================================
# PATHS
# ==========================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
GOLD_DIR = os.path.join(REPO_ROOT, "gold_labels")

LABEL_NAMES = ["HD", "CV", "VO"]


# ==========================================================
# Helpers
# ==========================================================
def normalize_combo_label(label_row):
    """
    Convert label row into a 3-char string like '110'.
    Supports:
      - strings like '110'
      - arrays/lists like [1,1,0]
    """
    if isinstance(label_row, str):
        label_row = label_row.strip()
        if len(label_row) != 3 or any(ch not in {"0", "1"} for ch in label_row):
            raise ValueError(f"Invalid combo label string: {label_row}")
        return label_row

    if isinstance(label_row, np.ndarray):
        label_row = label_row.tolist()

    if isinstance(label_row, (list, tuple)):
        if len(label_row) != 3:
            raise ValueError(f"Expected 3 labels, got {label_row}")
        return "".join(str(int(x)) for x in label_row)

    raise ValueError(f"Unsupported label type: {type(label_row)}")


def combo_to_multihot(combo_str):
    """
    '110' -> [1,1,0]
    """
    return np.array([int(ch) for ch in combo_str], dtype=np.int8)


def combos_to_multihot(combo_list):
    return np.array([combo_to_multihot(c) for c in combo_list], dtype=np.int8)


def evaluate_predictions(preds, gold, label_names):
    preds = np.asarray(preds)
    gold = np.asarray(gold)

    min_labels = min(preds.shape[1], gold.shape[1])
    preds = preds[:, :min_labels]
    gold = gold[:, :min_labels]

    per_label_metrics = {}
    for i, label in enumerate(label_names[:min_labels]):
        tp = np.sum((preds[:, i] == 1) & (gold[:, i] == 1))
        fp = np.sum((preds[:, i] == 1) & (gold[:, i] == 0))
        fn = np.sum((preds[:, i] == 0) & (gold[:, i] == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_label_metrics[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "predicted_positive": int(np.sum(preds[:, i] == 1)),
            "gold_positive": int(np.sum(gold[:, i] == 1)),
        }

    avg_precision = float(np.mean([m["precision"] for m in per_label_metrics.values()]))
    avg_recall = float(np.mean([m["recall"] for m in per_label_metrics.values()]))
    avg_f1 = float(np.mean([m["f1"] for m in per_label_metrics.values()]))

    micro_f1 = float(f1_score(gold, preds, average="micro", zero_division=0))
    macro_f1 = float(f1_score(gold, preds, average="macro", zero_division=0))
    accuracy = float(np.mean(np.all(preds == gold, axis=1)))

    return {
        "per_label": per_label_metrics,
        "avg_precision": avg_precision,
        "avg_recall": avg_recall,
        "avg_f1": avg_f1,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
    }


def is_valid_linear_svc_config(loss, dual):
    if loss == "hinge" and dual is False:
        return False
    return True


def save_predictions_npz(path, pred_combo_strings, pred_multihot, gold_multihot):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        pred_combo_strings=np.array(pred_combo_strings, dtype=object),
        pred_multihot=np.asarray(pred_multihot, dtype=np.int8),
        gold_multihot=np.asarray(gold_multihot, dtype=np.int8),
    )


def write_method_report(report_path, result):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w") as f:
        f.write("**METHOD**\n")
        f.write(f"{result['method_name']}\n\n")

        f.write("**BEST HYPERPARAMETERS**\n")
        f.write(json.dumps(result["best_hyperparameters"], indent=2))
        f.write("\n\n")

        f.write("**DATA COUNTS**\n")
        f.write(f"Train samples: {result['num_train_samples']}\n")
        f.write(f"Dev samples: {result['num_dev_samples']}\n")
        f.write(f"Test samples: {result['num_test_samples']}\n\n")

        f.write("**DEV RESULTS**\n")
        f.write(f"Best dev macro F1 (multi-label): {result['best_dev_macro_f1']:.6f}\n")
        f.write(f"Best dev joint accuracy:        {result['best_dev_joint_accuracy']:.6f}\n\n")

        f.write("**FINAL TEST METRICS (MULTI-LABEL / PARTIAL CREDIT)**\n")
        summary = {
            "macro_f1": result["macro_f1"],
            "micro_f1": result["micro_f1"],
            "avg_f1": result["avg_f1"],
            "avg_precision": result["avg_precision"],
            "avg_recall": result["avg_recall"],
            "subset_accuracy": result["accuracy"],
            "joint_class_accuracy": result["joint_class_accuracy"],
        }
        f.write(json.dumps(summary, indent=2))
        f.write("\n\n")

        f.write("**PER-LABEL TEST METRICS**\n")
        f.write(json.dumps(result["per_label"], indent=2))
        f.write("\n")


def write_combined_report(report_path, all_results):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w") as f:
        f.write("**COMBINED COMPLEX-LABEL RESULTS**\n\n")

        for scheme_name, scheme_results in all_results.items():
            f.write(f"**SCHEME: {scheme_name}**\n\n")

            for method_name, result in scheme_results.items():
                f.write(f"**METHOD: {method_name}**\n")
                f.write(f"Macro F1:           {result['macro_f1']:.6f}\n")
                f.write(f"Micro F1:           {result['micro_f1']:.6f}\n")
                f.write(f"Avg F1:             {result['avg_f1']:.6f}\n")
                f.write(f"Subset Accuracy:    {result['accuracy']:.6f}\n")
                f.write(f"Joint Class Acc.:   {result['joint_class_accuracy']:.6f}\n")
                f.write(f"Best hyperparams:   {json.dumps(result['best_hyperparameters'])}\n")
                f.write("\n")


# ==========================================================
# Core run for one method
# ==========================================================
def run_method(
    method_name,
    emb_file,
    lab_file,
    test_embeddings,
    test_labels_raw,
    param_grid,
    predictions_dir,
    reports_dir,
    random_state=42,
):
    print(f"  Running method: {method_name}")

    X_all = np.load(emb_file)
    y_all_raw = np.load(lab_file, allow_pickle=True)

    y_combo = np.array([normalize_combo_label(row) for row in y_all_raw], dtype=object)
    y_multihot = combos_to_multihot(y_combo)

    # Split for hyperparameter tuning
    combo_counts = Counter(y_combo)
    stratify_labels = None
    if len(combo_counts) > 1 and min(combo_counts.values()) >= 2:
        stratify_labels = y_combo

    X_train, X_dev, y_train_combo, y_dev_combo, y_train_multi, y_dev_multi = train_test_split(
        X_all,
        y_combo,
        y_multihot,
        test_size=0.222,
        random_state=random_state,
        stratify=stratify_labels,
    )

    best_params = None
    best_dev_macro_f1 = -1.0
    best_dev_joint_accuracy = -1.0

    print("    Tuning hyperparameters on dev set...")

    for C, tol, loss, dual in product(
        param_grid["C"], param_grid["tol"], param_grid["loss"], param_grid["dual"]
    ):
        if not is_valid_linear_svc_config(loss, dual):
            continue

        params = {
            "C": C,
            "tol": tol,
            "loss": loss,
            "penalty": "l2",
            "dual": dual,
        }

        try:
            clf = LinearSVC(**params, max_iter=10000, random_state=random_state)
            clf.fit(X_train, y_train_combo)

            pred_dev_combo = clf.predict(X_dev)
            pred_dev_multi = combos_to_multihot(pred_dev_combo)

            dev_metrics = evaluate_predictions(pred_dev_multi, y_dev_multi, LABEL_NAMES)
            dev_macro_f1 = dev_metrics["macro_f1"]
            dev_joint_accuracy = float(np.mean(pred_dev_combo == y_dev_combo))

            if dev_macro_f1 > best_dev_macro_f1:
                best_dev_macro_f1 = dev_macro_f1
                best_dev_joint_accuracy = dev_joint_accuracy
                best_params = params

        except Exception as e:
            print(f"    [WARN] Skipping params {params} due to error: {e}")
            continue

    if best_params is None:
        raise RuntimeError(f"No valid hyperparameter setting succeeded for method: {method_name}")

    print(f"    Best hyperparameters: {best_params}")
    print(f"    Best dev macro F1: {best_dev_macro_f1:.4f}")

    # Train final model on all training data
    final_clf = LinearSVC(**best_params, max_iter=10000, random_state=random_state)
    final_clf.fit(X_all, y_combo)

    # Predict on test
    pred_test_combo = final_clf.predict(test_embeddings)
    pred_test_multi = combos_to_multihot(pred_test_combo)
    gold_test_multi = test_labels_raw.astype(np.int8)

    # Multi-label metrics for partial credit
    metrics = evaluate_predictions(pred_test_multi, gold_test_multi, LABEL_NAMES)

    # Joint exact class accuracy (extra)
    gold_test_combo = np.array([normalize_combo_label(row) for row in test_labels_raw], dtype=object)
    joint_class_accuracy = float(np.mean(pred_test_combo == gold_test_combo))

    predictions_path = os.path.join(predictions_dir, f"{method_name}_test_outputs.npz")
    save_predictions_npz(predictions_path, pred_test_combo, pred_test_multi, gold_test_multi)

    result = {
        "method_name": method_name,
        "best_hyperparameters": best_params,
        "num_train_samples": int(len(X_train)),
        "num_dev_samples": int(len(X_dev)),
        "num_test_samples": int(len(test_embeddings)),
        "best_dev_macro_f1": float(best_dev_macro_f1),
        "best_dev_joint_accuracy": float(best_dev_joint_accuracy),
        "joint_class_accuracy": joint_class_accuracy,
        "saved_test_outputs_npz": os.path.relpath(predictions_path, REPO_ROOT),
    }
    result.update(metrics)

    report_path = os.path.join(reports_dir, f"{method_name}_report.txt")
    write_method_report(report_path, result)
    result["saved_method_report_txt"] = os.path.relpath(report_path, REPO_ROOT)

    return result


# ==========================================================
# Run one scheme directory
# ==========================================================
def run_directory(data_dir, scheme_name, results_root, param_grid):
    print(f"\nProcessing training directory: {data_dir}")

    test_embeddings = np.load(os.path.join(GOLD_DIR, "test_embeddings.npy"))
    test_labels_raw = np.load(os.path.join(GOLD_DIR, "test_labels.npy"))

    files = os.listdir(data_dir)
    methods = sorted(
        set(
            f.replace("multiclass_", "").replace("_embeddings.npy", "")
            for f in files
            if f.startswith("multiclass_") and f.endswith("_embeddings.npy")
        )
    )

    print(f"Methods found: {methods}")

    predictions_dir = os.path.join(results_root, "predictions", scheme_name)
    reports_dir = os.path.join(results_root, "reports", scheme_name)
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    scheme_results = {}

    for method in methods:
        emb_file = os.path.join(data_dir, f"multiclass_{method}_embeddings.npy")
        lab_file = os.path.join(data_dir, f"multiclass_{method}_labels.npy")

        if not (os.path.exists(emb_file) and os.path.exists(lab_file)):
            print(f"Skipping {method} (missing files)")
            continue

        result = run_method(
            method_name=method,
            emb_file=emb_file,
            lab_file=lab_file,
            test_embeddings=test_embeddings,
            test_labels_raw=test_labels_raw,
            param_grid=param_grid,
            predictions_dir=predictions_dir,
            reports_dir=reports_dir,
        )
        scheme_results[method] = result

    return scheme_results


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":
    base_configs = {
        "1_to_1": "data/resampled_data",
        "2_to_1": "data/resampled_data_multiclass21",
        "3_to_1": "data/resampled_data_multiclass31",
    }

    results_root = os.path.join(REPO_ROOT, "results", "complex_label")
    os.makedirs(results_root, exist_ok=True)

    param_grid = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "tol": [1e-4, 1e-3, 1e-2],
        "loss": ["hinge", "squared_hinge"],
        "dual": [True, False],
    }

    all_results = {}

    for scheme_name, data_dir in base_configs.items():
        scheme_results = run_directory(
            data_dir=data_dir,
            scheme_name=scheme_name,
            results_root=results_root,
            param_grid=param_grid,
        )
        all_results[scheme_name] = scheme_results

        scheme_json = os.path.join(results_root, f"{scheme_name}.json")
        with open(scheme_json, "w") as f:
            json.dump(scheme_results, f, indent=2)

        scheme_txt = os.path.join(results_root, f"{scheme_name}_summary.txt")
        write_combined_report(scheme_txt, {scheme_name: scheme_results})

        print(f"[INFO] Saved scheme JSON to: {scheme_json}")
        print(f"[INFO] Saved scheme TXT  to: {scheme_txt}")

    combined_json = os.path.join(results_root, "all_schemes_combined.json")
    with open(combined_json, "w") as f:
        json.dump(all_results, f, indent=2)

    combined_txt = os.path.join(results_root, "all_schemes_combined.txt")
    write_combined_report(combined_txt, all_results)

    print(f"[INFO] Saved combined JSON to: {combined_json}")
    print(f"[INFO] Saved combined TXT  to: {combined_txt}")
    print("\nAll experiments completed.")
