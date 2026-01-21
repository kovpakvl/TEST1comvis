from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import tensorflow as tf

from src.data.features import get_feature_columns, split_features_labels, standardize_columns
from src.utils.config import DATASET_FOLDER_NAME, LABEL_COLUMN, RAW_DATA_DIR


def find_dataset_dir(raw_dir: Path, dataset_folder_name: str = DATASET_FOLDER_NAME) -> Path:
    raw_dir = Path(raw_dir)
    direct = raw_dir / dataset_folder_name
    if direct.is_dir():
        return direct

    matches = [path for path in raw_dir.rglob(dataset_folder_name) if path.is_dir()]
    if not matches:
        raise FileNotFoundError(
            f"Could not find '{dataset_folder_name}' under {raw_dir}. "
            "Run scripts/download_data.py first."
        )
    return matches[0]


def list_csv_files(dataset_dir: Path) -> list[Path]:
    return sorted(dataset_dir.glob("*.csv"))


def load_csv_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = standardize_columns(df)
    df["source_file"] = path.name
    return df


def load_eye_movement_dataset(
    raw_dir: Path | None = None,
    max_files: int | None = None,
    sample_rows: int | None = None,
) -> pd.DataFrame:
    raw_dir = Path(raw_dir) if raw_dir else RAW_DATA_DIR
    dataset_dir = find_dataset_dir(raw_dir)
    csv_files = list_csv_files(dataset_dir)

    if max_files is not None:
        csv_files = csv_files[: max(0, max_files)]

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df = load_csv_file(path)
        if sample_rows is not None:
            df = df.head(max(0, sample_rows))
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def build_tf_dataset(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
    label_column: str | None = LABEL_COLUMN,
    batch_size: int = 256,
    shuffle: bool = True,
) -> tf.data.Dataset:
    if feature_columns is None:
        feature_columns = get_feature_columns(df)
    feature_columns = list(feature_columns)
    if not feature_columns:
        raise ValueError("No feature columns available to build a dataset.")

    features_df, labels = split_features_labels(
        df, feature_columns=feature_columns, label_column=label_column
    )

    for col in feature_columns:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")
    features_df = features_df.astype("float32")

    features_tensor = {col: tf.convert_to_tensor(features_df[col].values) for col in feature_columns}

    if labels is not None:
        labels = labels.fillna("").astype("string")
        dataset = tf.data.Dataset.from_tensor_slices((features_tensor, labels.values))
    else:
        dataset = tf.data.Dataset.from_tensor_slices(features_tensor)

    if shuffle:
        buffer_size = min(len(features_df), 10_000)
        if buffer_size > 1:
            dataset = dataset.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

