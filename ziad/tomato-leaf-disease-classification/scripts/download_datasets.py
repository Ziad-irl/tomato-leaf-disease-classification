"""Download the Kaggle datasets used across Phases I–IV of this project via the Kaggle CLI.

Prerequisites:
    pip install kaggle
    kaggle auth login   # or place kaggle.json in ~/.kaggle/

Usage:
    python scripts/download_datasets.py --test-only        # plan-doc only (236 MB)
    python scripts/download_datasets.py --phase1           # balanced-classifier-plantdoc + plan-doc
    python scripts/download_datasets.py --holdouts-only    # All 5 strict unseen holdout datasets
    python scripts/download_datasets.py --all-multidomain  # All 9 public multi-continent datasets
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASETS = {
    # Phase I & Multi-Continent Train Pool
    "balanced_orig": {
        "slug": "mohamedgwad/balanced-classifier-plantdoc",
        "dir": "balanced-classifier-plantdoc",
        "group": "train",
    },
    "ccmt_ghana": {
        "slug": "nirmalsankalana/crop-pest-and-disease-detection",
        "dir": "ccmt-ghana",
        "group": "train",
    },
    "sylhet_bd": {
        "slug": "farukalam/tomato-leaf-diseases-detection-computer-vision",
        "dir": "sylhet-bd",
        "group": "train",
    },
    "eng2026": {
        "slug": "jasonjunnanchen/eng-2026-712-701-tomato-transfer-data-and-code",
        "dir": "eng-2026",
        "group": "both",
    },
    "slif_srilanka": {
        "slug": "romiyalgeorge/slif-tomato-dataset",
        "dir": "slif-tomato",
        "group": "train",
    },
    # Strict Unseen Holdouts
    "plan_doc": {
        "slug": "mohamedgwad/plan-doc",
        "dir": "plan-doc",
        "group": "holdout",
    },
    "fieldplant_cm": {
        "slug": "manhhoangvan/fieldplant",
        "dir": "fieldplant-cameroon",
        "group": "holdout",
    },
    "plantwild": {
        "slug": "mariaboukhelf/plantwild",
        "dir": "plantwild",
        "group": "holdout",
    },
    "taiwan": {
        "slug": "nirmalsankalana/taiwan-tomato-leaves-dataset",
        "dir": "taiwan-tomato",
        "group": "holdout",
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
    group.add_argument("--test-only", action="store_true", help="Download mohamedgwad/plan-doc only.")
    group.add_argument("--phase1", action="store_true", help="Download Phase I datasets (balanced-classifier-plantdoc + plan-doc).")
    group.add_argument("--holdouts-only", action="store_true", help="Download all 5 strict unseen holdout benchmarks.")
    group.add_argument("--all-multidomain", "--all", dest="all_multidomain", action="store_true", help="Download all 9 public multi-continent datasets.")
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

    if args.test_only:
        keys = ["plan_doc"]
    elif args.phase1:
        keys = ["balanced_orig", "plan_doc"]
    elif args.holdouts_only:
        keys = ["plan_doc", "fieldplant_cm", "plantwild", "eng2026", "taiwan"]
    else:
        keys = list(DATASETS.keys())

    for key in keys:
        info = DATASETS[key]
        print(f"\n==> Downloading {info['slug']} -> {info['dir']} ...")
        download(info["slug"], args.out / info["dir"])

    print("\nAll requested datasets downloaded and extracted successfully.")


if __name__ == "__main__":
    main()
