from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from src.utils.config import DATASET_FOLDER_NAME, DATASET_SLUG, RAW_DATA_DIR, ensure_data_dirs


def locate_dataset_folder(root: Path, folder_name: str) -> Path | None:
    direct = root / folder_name
    if direct.is_dir():
        return direct

    matches = [path for path in root.rglob(folder_name) if path.is_dir()]
    return matches[0] if matches else None


def copy_dataset(src_dir: Path, dest_dir: Path) -> None:
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if src_dir.resolve() == dest_dir.resolve():
        return
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)


def download_with_kagglehub(dataset_slug: str) -> Path:
    try:
        import kagglehub  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("kagglehub is not available") from exc

    return Path(kagglehub.dataset_download(dataset_slug))


def download_with_kaggle_cli(dataset_slug: str, raw_dir: Path) -> None:
    command = [
        "kaggle",
        "datasets",
        "download",
        dataset_slug,
        "--unzip",
        "-p",
        str(raw_dir),
    ]
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Eye Movement dataset.")
    parser.add_argument("--dataset", default=DATASET_SLUG, help="Kaggle dataset slug.")
    parser.add_argument(
        "--raw-dir",
        default=str(RAW_DATA_DIR),
        help="Directory for raw data storage.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if dataset already exists.",
    )
    args = parser.parse_args()

    ensure_data_dirs()
    raw_dir = Path(args.raw_dir)
    dataset_dir = raw_dir / DATASET_FOLDER_NAME

    if dataset_dir.is_dir() and list(dataset_dir.glob("*.csv")) and not args.force:
        print(f"Dataset already present at {dataset_dir}")
        return 0

    try:
        print("Attempting download via kagglehub...")
        hub_path = download_with_kagglehub(args.dataset)
        source_dir = locate_dataset_folder(hub_path, DATASET_FOLDER_NAME)
        if source_dir is None:
            raise FileNotFoundError(
                f"Could not locate {DATASET_FOLDER_NAME} under {hub_path}"
            )
        copy_dataset(source_dir, dataset_dir)
        print(f"Dataset copied to {dataset_dir}")
        return 0
    except Exception as exc:
        print(f"kagglehub failed: {exc}. Falling back to Kaggle CLI.")

    try:
        download_with_kaggle_cli(args.dataset, raw_dir)
        source_dir = locate_dataset_folder(raw_dir, DATASET_FOLDER_NAME)
        if source_dir is None:
            raise FileNotFoundError(
                f"Could not locate {DATASET_FOLDER_NAME} under {raw_dir}"
            )
        copy_dataset(source_dir, dataset_dir)
        print(f"Dataset available at {dataset_dir}")
        return 0
    except Exception as exc:
        print(
            "Kaggle CLI download failed. Ensure kaggle is installed and configured "
            "with API credentials.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

