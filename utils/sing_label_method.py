import argparse
import json
import os
from collections import Counter

import numpy as np


LABEL_NAMES = ["HD", "CV", "VO"]


def normalize_label_row(label_row, expected_len=3):
    """
    Convert a label row into a length-3 integer vector.
    Supports:
      - strings like "110"
      - lists/arrays like [1, 1, 0]
      - tuples
    """
    if isinstance(label_row, str):
        label_row = label_row.strip()
        if len(label_row) != expected_len or any(ch not in {"0", "1"} for ch in label_row):
            raise ValueError(f"Invalid string label row: {label_row}")
        return np.array([int(ch) for ch in label_row], dtype=np.int8)

    if isinstance(label_row, np.ndarray):
        label_row = label_row.tolist()

    if isinstance(label_row, (list, tuple)):
        if len(label_row) != expected_len:
            raise ValueError(f"Expected label row length {expected_len}, got {len(label_row)}: {label_row}")
        try:
            return np.array([int(x) for x in label_row], dtype=np.int8)
        except Exception as e:
            raise ValueError(f"Could not convert label row to ints: {label_row}") from e

    raise ValueError(f"Unsupported label row type: {type(label_row)}")


def combo_string(label_vec):
    return "".join(str(int(x)) for x in label_vec)


def process_embeddings(embeddings, labels, tag_columns):
    """
    Keep duplication, but preserve original sample identity.

    For each original sample:
      [1,0,0] -> one row with label 'HD'
      [1,1,0] -> two rows: 'HD', 'CV'
      [0,0,0] -> one row with label 'NONE'

    Output is a structured dict with:
      - sample_ids
      - embeddings
      - single_labels
      - original_multilabels
      - source_combos
    """
    if embeddings.shape[0] != len(labels):
        raise ValueError(
            f"Embeddings and labels must have same number of rows. "
            f"Got embeddings={embeddings.shape[0]}, labels={len(labels)}"
        )

    sample_ids = []
    out_embeddings = []
    single_labels = []
    original_multilabels = []
    source_combos = []

    num_duplicates = 0
    num_none = 0
    label_counter = Counter()

    for sample_id in range(embeddings.shape[0]):
        emb = np.asarray(embeddings[sample_id], dtype=np.float32)
        label_vec = normalize_label_row(labels[sample_id], expected_len=len(tag_columns))
        combo = combo_string(label_vec)

        active_indices = [j for j, v in enumerate(label_vec) if int(v) == 1]

        if len(active_indices) == 0:
            sample_ids.append(sample_id)
            out_embeddings.append(emb)
            single_labels.append("NONE")
            original_multilabels.append(label_vec.copy())
            source_combos.append(combo)

            num_none += 1
            label_counter["NONE"] += 1
            continue

        if len(active_indices) > 1:
            num_duplicates += len(active_indices) - 1

        for j in active_indices:
            sample_ids.append(sample_id)
            out_embeddings.append(emb)
            single_labels.append(tag_columns[j])
            original_multilabels.append(label_vec.copy())
            source_combos.append(combo)

            label_counter[tag_columns[j]] += 1

    result = {
        "sample_ids": np.array(sample_ids, dtype=np.int64),
        "embeddings": np.vstack(out_embeddings).astype(np.float32),
        "single_labels": np.array(single_labels, dtype=object),
        "original_multilabels": np.vstack(original_multilabels).astype(np.int8),
        "source_combos": np.array(source_combos, dtype=object),
        "metadata": {
            "tag_columns": list(tag_columns),
            "num_original_samples": int(embeddings.shape[0]),
            "num_output_rows": int(len(sample_ids)),
            "num_duplicates_added": int(num_duplicates),
            "num_none_rows": int(num_none),
            "label_distribution": dict(label_counter),
        },
    }

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Convert resampled multi-label data into duplicated single-label rows while preserving sample IDs."
    )
    parser.add_argument("--train_embeddings", required=True, help="Path to .npy file of embeddings")
    parser.add_argument("--train_labels", required=True, help="Path to .npy file of labels")
    parser.add_argument("--output", required=True, help="Path to output .npy file")
    parser.add_argument(
        "--tag_columns",
        type=str,
        default='["HD", "CV", "VO"]',
        help='JSON-style list of tag column names (e.g. \'["HD", "CV", "VO"]\')',
    )

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    embeddings = np.load(args.train_embeddings, allow_pickle=True)
    labels = np.load(args.train_labels, allow_pickle=True)
    tag_columns = json.loads(args.tag_columns)

    if not isinstance(tag_columns, list) or len(tag_columns) != 3:
        raise ValueError(f"--tag_columns must be a JSON list of length 3. Got: {tag_columns}")

    result = process_embeddings(embeddings, labels, tag_columns)

    # Save as a single structured object in .npy
    np.save(args.output, result, allow_pickle=True)

    meta = result["metadata"]
    print(f"Saved converted file to: {args.output}")
    print(f"Original samples: {meta['num_original_samples']}")
    print(f"Output rows: {meta['num_output_rows']}")
    print(f"Duplicates added: {meta['num_duplicates_added']}")
    print(f"NONE rows: {meta['num_none_rows']}")
    print(f"Single-label distribution: {meta['label_distribution']}")


if __name__ == "__main__":
    main()
