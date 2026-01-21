from __future__ import annotations

import argparse
from pathlib import Path

from src.data.loader import build_tf_dataset, load_csv_file, load_eye_movement_dataset
from src.utils.config import RAW_DATA_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare data for inference.")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to a single CSV file.",
    )
    parser.add_argument(
        "--raw-dir",
        default=str(RAW_DATA_DIR),
        help="Directory containing dataset_normalised_5mins.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    if args.csv:
        df = load_csv_file(Path(args.csv))
    else:
        df = load_eye_movement_dataset(raw_dir=args.raw_dir, max_files=1, sample_rows=500)

    if df.empty:
        print("No data available for inference.")
        return 1

    dataset = build_tf_dataset(
        df, label_column=None, batch_size=args.batch_size, shuffle=False
    )
    for batch in dataset.take(1):
        print(f"Inference batch feature keys: {list(batch.keys())}")
        print(f"Batch sizes: {[v.shape for v in batch.values()]}")
    print("Inference data pipeline is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

