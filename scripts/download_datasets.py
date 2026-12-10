"""Download the Kaggle datasets used in this project via the Kaggle CLI.

Prerequisites:
    pip install kaggle
    kaggle auth login   # or place kaggle.json in ~/.kaggle/

Usage:
    python scripts/download_datasets.py --test-only   # 236 MB (plan-doc)
    python scripts/download_datasets.py --train-only  # 3.53 GB (balanced-classifier-plantdoc)
    python scripts/download_datasets.py --all         # Both datasets
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASETS = {
    "train": {
        "slug": "mohamedgwad/balanced-classifier-plantdoc",
        "dir": "balanced-classifier-plantdoc",
        "size": "3.53 GB",
    },
    "test": {
        "slug": "mohamedgwad/plan-doc",
        "dir": "plan-doc",
        "size": "236 MB",
    },
}


def download(slug: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(out_dir), "--unzip"]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download project Kaggle datasets.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test-only", action="store_true", help="Download mohamedgwad/plan-doc only (236 MB).")
    group.add_argument("--train-only", action="store_true", help="Download mohamedgwad/balanced-classifier-plantdoc only (3.53 GB).")
    group.add_argument("--all", action="store_true", help="Download both train and test datasets.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets",
        help="Destination directory (default: ./datasets).",
    )
    args = parser.parse_args()

    if shutil.which("kaggle") is None:
        print("Error: 'kaggle' CLI not found on PATH. Install with: pip install kaggle", file=sys.stderr)
        sys.exit(1)

    targets = ["test"] if args.test_only else ["train"] if args.train_only else ["train", "test"]
    for key in targets:
        info = DATASETS[key]
        print(f"\n==> Downloading {info['slug']} ({info['size']}) ...")
        download(info["slug"], args.out / info["dir"])

    print("\nAll requested datasets downloaded and extracted successfully.")


if __name__ == "__main__":
    main()
