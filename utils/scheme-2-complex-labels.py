import numpy as np
import os
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report


# ==========================================================
# PATHS
# ==========================================================
GOLD_DIR = "gold_labels"
# ==========================================================


def encode_multilabels(labels, encoder=None):
    if encoder is None:
        encoder = LabelEncoder()

    label_strings = ["_".join(map(str, row)) for row in labels]
    encoded = encoder.fit_transform(label_strings)

    return encoded, encoder


def run_directory(data_dir, output_path):
    print(f"\nProcessing training directory: {data_dir}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ---------- Load GOLD test data ----------
    test_embeddings = np.load(os.path.join(GOLD_DIR, "test_embeddings.npy"))
    test_labels_raw = np.load(os.path.join(GOLD_DIR, "test_labels.npy"))

    # ---------- Discover multiclass training files ----------
    files = os.listdir(data_dir)

    methods = sorted(
        set(
            f.replace("multiclass_", "").replace("_embeddings.npy", "")
            for f in files
            if f.startswith("multiclass_") and f.endswith("_embeddings.npy")
        )
    )

    print(f"Methods found: {methods}")

    with open(output_path, "w") as f:
        f.write(f"Training directory: {data_dir}\n")
        f.write(f"Gold test directory: {GOLD_DIR}\n")
        f.write(f"Methods run: {methods}\n")

        for method in methods:
            emb_file = os.path.join(data_dir, f"multiclass_{method}_embeddings.npy")
            lab_file = os.path.join(data_dir, f"multiclass_{method}_labels.npy")

            if not (os.path.exists(emb_file) and os.path.exists(lab_file)):
                print(f"Skipping {method} (missing files)")
                continue

            print(f"  Running method: {method}")
            f.write(f"\n--- Method: {method} ---\n")

            # ---------- Load training data ----------
            X_train = np.load(emb_file)
            y_train_raw = np.load(lab_file)

            # ---------- Encode labels (TRAIN → TEST) ----------
            y_train, encoder = encode_multilabels(y_train_raw)
            y_test = encoder.transform(
                ["_".join(map(str, row)) for row in test_labels_raw]
            )

            # ---------- Train ----------
            clf = LinearSVC()
            clf.fit(X_train, y_train)

            # ---------- Predict ----------
            preds = clf.predict(test_embeddings)

            # ---------- Metrics ----------
            report = classification_report(y_test, preds, output_dict=True)
            macro = report["macro avg"]
            accuracy = report["accuracy"]

            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Macro Precision: {macro['precision']:.4f}\n")
            f.write(f"Macro Recall: {macro['recall']:.4f}\n")
            f.write(f"Macro F1: {macro['f1-score']:.4f}\n")

            # ---------- Per-label metrics ----------
            f.write("\nPer-label metrics:\n")
            for label, scores in report.items():
                if label in ["accuracy", "macro avg", "weighted avg"]:
                    continue

                f.write(
                    f"Label {label}: "
                    f"P={scores['precision']:.4f}, "
                    f"R={scores['recall']:.4f}, "
                    f"F1={scores['f1-score']:.4f}\n"
                )


if __name__ == "__main__":
    base_configs = {
        "data/resampled_data": "results/multi-label/resampled_data.txt",
        "data/resampled_data_multiclass21": "results/multi-label/resampled_data_multiclass21.txt",
        "data/resampled_data_multiclass31": "results/multi-label/resampled_data_multiclass31.txt",
    }

    for data_dir, out_file in base_configs.items():
        run_directory(data_dir, out_file)

    print("\nAll experiments completed.")

