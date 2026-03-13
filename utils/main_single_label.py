import os
import json
import numpy as np
from itertools import product
from collections import Counter
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# -----------------------------
# Paths
# -----------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

LABEL_NAMES = ["HD", "CV", "VO"]


# -----------------------------
# Helpers
# -----------------------------
def is_valid_linear_svc_config(loss, dual):
    if loss == "hinge" and dual is False:
        return False
    return True


def ensure_2d_scores(scores):
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    return scores


def predict_with_thresholds(model, X, thresholds):
    scores = ensure_2d_scores(model.decision_function(X))
    thresholds = np.asarray(thresholds, dtype=float).reshape(1, -1)
    preds = (scores >= thresholds).astype(int)
    return preds, scores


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


def load_single_label_file(path):
    """
    Load structured output from updated sing_label_method.py.
    """
    blob = np.load(path, allow_pickle=True).item()

    required_keys = {
        "sample_ids",
        "embeddings",
        "single_labels",
        "original_multilabels",
        "source_combos",
        "metadata",
    }
    missing = required_keys - set(blob.keys())
    if missing:
        raise ValueError(f"Missing keys in converted file {path}: {missing}")

    sample_ids_dup = np.asarray(blob["sample_ids"], dtype=np.int64)
    X_dup = np.asarray(blob["embeddings"], dtype=np.float32)
    single_labels = np.asarray(blob["single_labels"], dtype=object)
    original_multilabels_dup = np.asarray(blob["original_multilabels"], dtype=np.int8)
    metadata = blob["metadata"]

    if not (len(sample_ids_dup) == len(X_dup) == len(single_labels) == len(original_multilabels_dup)):
        raise ValueError(f"Inconsistent row counts in {path}")

    label_to_vec = {
        "HD": [1, 0, 0],
        "CV": [0, 1, 0],
        "VO": [0, 0, 1],
        "NONE": [0, 0, 0],
        "None": [0, 0, 0],
    }
    y_dup = np.array([label_to_vec.get(str(lbl), [0, 0, 0]) for lbl in single_labels], dtype=np.int8)

    first_idx_by_sample = {}
    for idx, sid in enumerate(sample_ids_dup):
        if sid not in first_idx_by_sample:
            first_idx_by_sample[sid] = idx

    unique_sample_ids = np.array(sorted(first_idx_by_sample.keys()), dtype=np.int64)
    unique_indices = np.array([first_idx_by_sample[sid] for sid in unique_sample_ids], dtype=np.int64)

    X_unique = X_dup[unique_indices]
    y_unique = original_multilabels_dup[unique_indices]

    return sample_ids_dup, X_dup, y_dup, unique_sample_ids, X_unique, y_unique, metadata


def split_train_dev_by_original_id(unique_sample_ids, y_unique, test_size=0.222, random_state=42):
    combo_strings = np.array(["".join(map(str, row.tolist())) for row in y_unique], dtype=object)
    combo_counts = Counter(combo_strings)

    stratify_labels = None
    if len(combo_counts) > 1 and min(combo_counts.values()) >= 2:
        stratify_labels = combo_strings

    train_ids, dev_ids = train_test_split(
        unique_sample_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )
    return np.array(train_ids), np.array(dev_ids)


def subset_unique_by_ids(unique_sample_ids, X_unique, y_unique, selected_ids):
    selected_ids = set(selected_ids.tolist())
    keep = np.array([sid in selected_ids for sid in unique_sample_ids], dtype=bool)
    return X_unique[keep], y_unique[keep]


def subset_duplicated_by_ids(sample_ids_dup, X_dup, y_dup, selected_ids):
    selected_ids = set(selected_ids.tolist())
    keep = np.array([sid in selected_ids for sid in sample_ids_dup], dtype=bool)
    return X_dup[keep], y_dup[keep]


def sweep_single_label_threshold(scores_col, gold_col, threshold_grid):
    rows = []
    best_thr = None
    best_f1 = -1.0

    for thr in threshold_grid:
        pred = (scores_col >= thr).astype(int)

        tp = np.sum((pred == 1) & (gold_col == 1))
        fp = np.sum((pred == 1) & (gold_col == 0))
        fn = np.sum((pred == 0) & (gold_col == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        row = {
            "threshold": float(thr),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "predicted_positive": int(np.sum(pred == 1)),
            "gold_positive": int(np.sum(gold_col == 1)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
        rows.append(row)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return rows, float(best_thr), float(best_f1)


def sweep_global_thresholds(model, X_dev, y_dev, threshold_grid):
    """
    Same threshold applied to all labels.
    Useful for showing how overall output changes by threshold.
    """
    rows = []

    for thr in threshold_grid:
        preds, _ = predict_with_thresholds(model, X_dev, [thr, thr, thr])
        metrics = evaluate_predictions(preds, y_dev, LABEL_NAMES)

        rows.append({
            "threshold": float(thr),
            "macro_f1": float(metrics["macro_f1"]),
            "micro_f1": float(metrics["micro_f1"]),
            "avg_f1": float(metrics["avg_f1"]),
            "predicted_positive_HD": int(np.sum(preds[:, 0] == 1)),
            "predicted_positive_CV": int(np.sum(preds[:, 1] == 1)),
            "predicted_positive_VO": int(np.sum(preds[:, 2] == 1)),
        })

    return rows


def tune_per_label_thresholds(model, X_dev, y_dev, threshold_grid):
    scores_dev = ensure_2d_scores(model.decision_function(X_dev))

    best_thresholds = []
    per_label_best_f1 = {}
    per_label_sweeps = {}

    for j, label_name in enumerate(LABEL_NAMES):
        sweep_rows, best_thr, best_f1 = sweep_single_label_threshold(
            scores_dev[:, j],
            y_dev[:, j],
            threshold_grid,
        )
        best_thresholds.append(best_thr)
        per_label_best_f1[label_name] = best_f1
        per_label_sweeps[label_name] = sweep_rows

    return best_thresholds, per_label_best_f1, per_label_sweeps


def save_predictions_npz(path, predictions, scores, gold_labels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        predictions=np.asarray(predictions, dtype=np.int8),
        scores=np.asarray(scores, dtype=np.float32),
        gold_labels=np.asarray(gold_labels, dtype=np.int8),
    )


def write_method_report(report_path, result):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w") as f:
        f.write(f"**METHOD**\n")
        f.write(f"{result['file']}\n\n")

        f.write("**BEST HYPERPARAMETERS**\n")
        f.write(json.dumps(result["best_hyperparameters"], indent=2))
        f.write("\n\n")

        f.write("**BEST THRESHOLDS**\n")
        f.write(json.dumps(result["best_thresholds"], indent=2))
        f.write("\n\n")

        f.write("**DATA COUNTS**\n")
        f.write(f"Original samples: {result['num_original_samples']}\n")
        f.write(f"Duplicated rows: {result['num_duplicated_rows']}\n\n")

        f.write("**DEV PERFORMANCE SUMMARY**\n")
        f.write(f"Macro F1 before threshold tuning: {result['dev_macro_f1_before_threshold_tuning']:.6f}\n")
        f.write(f"Macro F1 after threshold tuning:  {result['dev_macro_f1_after_threshold_tuning']:.6f}\n")
        f.write(json.dumps(result["dev_per_label_f1_after_threshold_tuning"], indent=2))
        f.write("\n\n")

        f.write("**DEV GLOBAL THRESHOLD SWEEP**\n")
        for row in result["dev_global_threshold_sweep"]:
            f.write(json.dumps(row) + "\n")
        f.write("\n")

        f.write("**DEV PER-LABEL THRESHOLD SWEEP**\n")
        for label in LABEL_NAMES:
            f.write(f"\n-- {label} --\n")
            for row in result["dev_per_label_threshold_sweep"][label]:
                f.write(json.dumps(row) + "\n")
        f.write("\n")

        f.write("**FINAL TEST METRICS**\n")
        summary = {
            "macro_f1": result["macro_f1"],
            "micro_f1": result["micro_f1"],
            "avg_f1": result["avg_f1"],
            "avg_precision": result["avg_precision"],
            "avg_recall": result["avg_recall"],
            "accuracy": result["accuracy"],
        }
        f.write(json.dumps(summary, indent=2))
        f.write("\n\n")

        f.write("**PER-LABEL TEST METRICS**\n")
        f.write(json.dumps(result["per_label"], indent=2))
        f.write("\n")


def write_combined_report(report_path, all_results):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w") as f:
        f.write("**COMBINED SINGLE-LABEL THRESHOLDING RESULTS**\n\n")

        for scheme_name, scheme_results in all_results.items():
            f.write(f"**SCHEME: {scheme_name}**\n\n")

            for method_name, result in scheme_results.items():
                f.write(f"**METHOD: {method_name}**\n")
                f.write(f"Macro F1: {result['macro_f1']:.6f}\n")
                f.write(f"Micro F1: {result['micro_f1']:.6f}\n")
                f.write(f"Avg F1:   {result['avg_f1']:.6f}\n")
                f.write(f"Accuracy: {result['accuracy']:.6f}\n")
                f.write(f"Best thresholds: {json.dumps(result['best_thresholds'])}\n")
                f.write("\n")


# -----------------------------
# Single file pipeline
# -----------------------------
def run_single_file(
    file_path,
    test_embeddings,
    test_labels,
    param_grid,
    threshold_grid,
    predictions_dir,
    reports_dir,
    random_state=42,
):
    print(f"\n[INFO] Loading single-label file: {file_path}")

    (
        sample_ids_dup,
        X_dup,
        y_dup,
        unique_sample_ids,
        X_unique,
        y_unique,
        metadata,
    ) = load_single_label_file(file_path)

    print(f"[INFO] Original samples: {len(unique_sample_ids)}")
    print(f"[INFO] Duplicated rows: {len(sample_ids_dup)}")
    print(f"[INFO] Label distribution: {metadata.get('label_distribution', {})}")

    train_ids, dev_ids = split_train_dev_by_original_id(
        unique_sample_ids,
        y_unique,
        test_size=0.222,
        random_state=random_state,
    )

    X_train_dup, y_train_dup = subset_duplicated_by_ids(sample_ids_dup, X_dup, y_dup, train_ids)
    X_dev_unique, y_dev_unique = subset_unique_by_ids(unique_sample_ids, X_unique, y_unique, dev_ids)

    print(f"[INFO] Train original samples: {len(train_ids)}")
    print(f"[INFO] Dev original samples: {len(dev_ids)}")
    print(f"[INFO] Train duplicated rows: {len(X_train_dup)}")
    print(f"[INFO] Dev unique rows: {len(X_dev_unique)}")
    print(f"[INFO] Test samples: {len(test_embeddings)}")

    # 1) Hyperparameter search
    best_params = None
    best_dev_macro_f1 = -1.0

    print("[INFO] Starting hyperparameter grid search on dev set...")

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
            base_model = LinearSVC(**params, max_iter=10000, random_state=random_state)
            ovr_model = OneVsRestClassifier(base_model)
            ovr_model.fit(X_train_dup, y_train_dup)

            preds_dev, _ = predict_with_thresholds(ovr_model, X_dev_unique, [0.0, 0.0, 0.0])
            dev_macro_f1 = f1_score(y_dev_unique, preds_dev, average="macro", zero_division=0)

            if dev_macro_f1 > best_dev_macro_f1:
                best_dev_macro_f1 = dev_macro_f1
                best_params = params

        except Exception as e:
            print(f"[WARN] Skipping params {params} due to error: {e}")
            continue

    if best_params is None:
        raise RuntimeError(f"No valid hyperparameter setting succeeded for file: {file_path}")

    print(f"[INFO] Best hyperparameters: {best_params}")
    print(f"[INFO] Best dev macro F1 before threshold tuning: {best_dev_macro_f1:.4f}")

    # 2) Train best dev model
    base_model = LinearSVC(**best_params, max_iter=10000, random_state=random_state)
    dev_model = OneVsRestClassifier(base_model)
    dev_model.fit(X_train_dup, y_train_dup)

    # 3) Threshold sweeps
    dev_global_threshold_sweep = sweep_global_thresholds(
        dev_model,
        X_dev_unique,
        y_dev_unique,
        threshold_grid,
    )

    best_thresholds, per_label_dev_f1, dev_per_label_threshold_sweep = tune_per_label_thresholds(
        dev_model,
        X_dev_unique,
        y_dev_unique,
        threshold_grid,
    )

    preds_dev_best, scores_dev_best = predict_with_thresholds(dev_model, X_dev_unique, best_thresholds)
    best_thr_macro_f1 = f1_score(y_dev_unique, preds_dev_best, average="macro", zero_division=0)

    print(f"[INFO] Best thresholds: {dict(zip(LABEL_NAMES, best_thresholds))}")
    print(f"[INFO] Best dev macro F1 after threshold tuning: {best_thr_macro_f1:.4f}")

    # 4) Final train on all duplicated rows
    final_base_model = LinearSVC(**best_params, max_iter=10000, random_state=random_state)
    final_model = OneVsRestClassifier(final_base_model)
    final_model.fit(X_dup, y_dup)

    # 5) Final test predictions
    preds_test, scores_test = predict_with_thresholds(final_model, test_embeddings, best_thresholds)
    metrics = evaluate_predictions(preds_test, test_labels, LABEL_NAMES)

    method_name = os.path.splitext(os.path.basename(file_path))[0]

    predictions_path = os.path.join(predictions_dir, f"{method_name}_test_outputs.npz")
    save_predictions_npz(predictions_path, preds_test, scores_test, test_labels)

    result = {
        "file": os.path.relpath(file_path, REPO_ROOT),
        "best_hyperparameters": best_params,
        "best_thresholds": {
            "HD": float(best_thresholds[0]),
            "CV": float(best_thresholds[1]),
            "VO": float(best_thresholds[2]),
        },
        "num_original_samples": int(len(unique_sample_ids)),
        "num_duplicated_rows": int(len(sample_ids_dup)),
        "dev_macro_f1_before_threshold_tuning": float(best_dev_macro_f1),
        "dev_macro_f1_after_threshold_tuning": float(best_thr_macro_f1),
        "dev_per_label_f1_after_threshold_tuning": per_label_dev_f1,
        "dev_global_threshold_sweep": dev_global_threshold_sweep,
        "dev_per_label_threshold_sweep": dev_per_label_threshold_sweep,
        "saved_test_outputs_npz": os.path.relpath(predictions_path, REPO_ROOT),
    }
    result.update(metrics)

    report_path = os.path.join(reports_dir, f"{method_name}_report.txt")
    write_method_report(report_path, result)
    result["saved_method_report_txt"] = os.path.relpath(report_path, REPO_ROOT)

    return result


# -----------------------------
# Scheme runner
# -----------------------------
def run_scheme(
    scheme_name,
    data_subdir,
    test_embeddings,
    test_labels,
    param_grid,
    threshold_grid,
    results_root,
):
    data_dir = os.path.join(REPO_ROOT, "data", data_subdir)

    if not os.path.isdir(data_dir):
        print(f"[WARN] Data directory does not exist for {scheme_name}: {data_dir}")
        return {}

    results = {}

    scheme_predictions_dir = os.path.join(results_root, "predictions", scheme_name)
    scheme_reports_dir = os.path.join(results_root, "reports", scheme_name)
    os.makedirs(scheme_predictions_dir, exist_ok=True)
    os.makedirs(scheme_reports_dir, exist_ok=True)

    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".npy"):
            continue
        if not fname.endswith("_single_label.npy"):
            continue

        fpath = os.path.join(data_dir, fname)
        method_name = os.path.splitext(fname)[0]

        print(f"\n[SCHEME: {scheme_name}] Processing method: {method_name}")

        res = run_single_file(
            fpath,
            test_embeddings,
            test_labels,
            param_grid,
            threshold_grid,
            predictions_dir=scheme_predictions_dir,
            reports_dir=scheme_reports_dir,
        )
        results[method_name] = res

    return results


# -----------------------------
# Main
# -----------------------------
def main():
    test_emb_file = os.path.join(REPO_ROOT, "gold_labels", "test_embeddings.npy")
    test_lbl_file = os.path.join(REPO_ROOT, "gold_labels", "test_labels.npy")

    if not (os.path.isfile(test_emb_file) and os.path.isfile(test_lbl_file)):
        raise FileNotFoundError("test_embeddings.npy or test_labels.npy not found in gold_labels/")

    test_embeddings = np.load(test_emb_file)
    test_labels = np.load(test_lbl_file)

    param_grid = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "tol": [1e-4, 1e-3, 1e-2],
        "loss": ["hinge", "squared_hinge"],
        "dual": [True, False],
    }

    # Decision-function thresholds to inspect
    threshold_grid = np.linspace(-2.0, 2.0, 17).tolist()

    schemes = {
        "1_to_1": "sing_label_data",
        "2_to_1": "sing_label_data2_1",
        "3_to_1": "sing_label_data3_1",
    }

    results_root = os.path.join(REPO_ROOT, "results", "single_label")
    os.makedirs(results_root, exist_ok=True)

    all_results = {}

    for scheme_name, subdir in schemes.items():
        print("\n=======================================")
        print(f"RUNNING SCHEME: {scheme_name} ({subdir})")
        print("=======================================")

        scheme_results = run_scheme(
            scheme_name,
            subdir,
            test_embeddings,
            test_labels,
            param_grid,
            threshold_grid,
            results_root,
        )

        all_results[scheme_name] = scheme_results

        # Per-scheme JSON
        out_json = os.path.join(results_root, f"{scheme_name}.json")
        with open(out_json, "w") as f:
            json.dump(scheme_results, f, indent=2)

        # Per-scheme TXT
        out_txt = os.path.join(results_root, f"{scheme_name}_summary.txt")
        write_combined_report(out_txt, {scheme_name: scheme_results})

        print(f"[INFO] Saved scheme JSON to: {out_json}")
        print(f"[INFO] Saved scheme TXT  to: {out_txt}")

    # Combined JSON
    combined_json = os.path.join(results_root, "all_schemes_combined.json")
    with open(combined_json, "w") as f:
        json.dump(all_results, f, indent=2)

    # Combined TXT
    combined_txt = os.path.join(results_root, "all_schemes_combined.txt")
    write_combined_report(combined_txt, all_results)

    print(f"[INFO] Saved combined JSON to: {combined_json}")
    print(f"[INFO] Saved combined TXT  to: {combined_txt}")


if __name__ == "__main__":
    main()
