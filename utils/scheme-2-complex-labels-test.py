import os
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report


# ==========================================================
# EXPLICIT FILE SPECIFICATION (TEMPORARY TEST SET)
# ==========================================================
DATA_DIR = "data/resampled_data"
GOLD_DIR = "gold_labels"

METHOD_FILES = {
    "ADASYN": (
        "multiclass_ADASYN_embeddings.npy",
        "multiclass_ADASYN_labels.npy",
    ),
    "CondensedNearestNeighbour": (
        "multiclass_CondensedNearestNeighbour_embeddings.npy",
        "multiclass_CondensedNearestNeighbour_labels.npy",
    ),
    "RandomOverSampler": (
        "multiclass_RandomOverSampler_embeddings.npy",
        "multiclass_RandomOverSampler_labels.npy",
    ),
}

OUTPUT_FILE = "results/multi-label/resampled_data.txt"
# ==========================================================


def encode_multilabels(labels, encoder=None):
    if encoder is None:
        encoder = LabelEncoder()

    label_strings = ["_".join(map(str, row)) for row in labels]
    encoded = encoder.fit_transform(label_strings)

    return encoded, encoder


def main():
    print(f"Using training data directory: {DATA_DIR}")
    print(f"Using gold test data directory: {GOLD_DIR}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    # ---------- Load test (gold) data ----------
    test_embeddings = np.load(os.path.join(GOLD_DIR, "test_embeddings.npy"))
    test_labels_raw = np.load(os.path.join(GOLD_DIR, "test_labels.npy"))

    with open(OUTPUT_FILE, "w") as f:
        f.write(f"Training data directory: {DATA_DIR}\n")
        f.write(f"Gold test data directory: {GOLD_DIR}\n")
        f.write(f"Methods run: {list(METHOD_FILES.keys())}\n")

        for method, (emb_file, lab_file) in METHOD_FILES.items():
            print(f"\nRunning method: {method}")
            f.write(f"\n--- Method: {method} ---\n")

            emb_path = os.path.join(DATA_DIR, emb_file)
            lab_path = os.path.join(DATA_DIR, lab_file)

            if not os.path.exists(emb_path) or not os.path.exists(lab_path):
                print(f"Skipping {method} (files missing)")
                f.write("Skipped (missing files)\n")
                continue

            # ---------- Load training data ----------
            X_train = np.load(emb_path)
            y_train_raw = np.load(lab_path)

            # ---------- Encode labels ----------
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
    main()

