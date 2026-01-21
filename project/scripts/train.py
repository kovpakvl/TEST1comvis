from __future__ import annotations

import argparse

from src.data.loader import build_tf_dataset, load_eye_movement_dataset
from src.utils.config import RAW_DATA_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare dataset for training.")
    parser.add_argument(
        "--raw-dir",
        default=str(RAW_DATA_DIR),
        help="Directory containing dataset_normalised_5mins.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit number of CSV files to load.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Limit number of rows per CSV file.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    df = load_eye_movement_dataset(
        raw_dir=args.raw_dir, max_files=args.max_files, sample_rows=args.sample_rows
    )
    print(f"Loaded dataframe with shape {df.shape}")
    print(f"Columns: {sorted(df.columns)}")

    dataset = build_tf_dataset(df, batch_size=args.batch_size, shuffle=True)

    for batch in dataset.take(1):
        if isinstance(batch, tuple):
            features, labels = batch
            print(f"Feature keys: {list(features.keys())}")
            print(f"Batch sizes: {[v.shape for v in features.values()]}")
            print(f"Labels shape: {labels.shape}")
        else:
            print(f"Batch feature keys: {list(batch.keys())}")
            print(f"Batch sizes: {[v.shape for v in batch.values()]}")

    print("Dataset pipeline is ready for model training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

