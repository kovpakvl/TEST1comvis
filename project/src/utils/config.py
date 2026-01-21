from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DATASET_SLUG = "mohamedgouda/eye-movement-data-set-for-desktop-activities"
DATASET_FOLDER_NAME = "dataset_normalised_5mins"

EXPECTED_COLUMNS = ("participant", "set", "activity", "x", "y", "timestamp")
FEATURE_COLUMNS = ("x", "y", "timestamp")
LABEL_COLUMN = "activity"


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path = RAW_DATA_DIR
    processed_dir: Path = PROCESSED_DATA_DIR
    dataset_slug: str = DATASET_SLUG
    dataset_folder_name: str = DATASET_FOLDER_NAME
    expected_columns: tuple[str, ...] = EXPECTED_COLUMNS
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    label_column: str = LABEL_COLUMN


def ensure_data_dirs() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

