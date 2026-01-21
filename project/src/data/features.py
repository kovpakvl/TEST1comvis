from __future__ import annotations

from typing import Iterable

import pandas as pd

from src.utils.config import EXPECTED_COLUMNS, FEATURE_COLUMNS, LABEL_COLUMN


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase and ensure expected columns exist."""
    rename_map = {col: col.strip().lower() for col in df.columns}
    df = df.rename(columns=rename_map)

    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("participant", "set", LABEL_COLUMN):
        if col in df.columns:
            df[col] = df[col].astype("string")

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in FEATURE_COLUMNS if col in df.columns]


def get_label_column(df: pd.DataFrame) -> str | None:
    return LABEL_COLUMN if LABEL_COLUMN in df.columns else None


def split_features_labels(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
    label_column: str | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    if feature_columns is None:
        feature_columns = get_feature_columns(df)
    if label_column is None:
        label_column = get_label_column(df)

    features_df = df[list(feature_columns)].copy()
    labels = df[label_column].copy() if label_column else None
    return features_df, labels

