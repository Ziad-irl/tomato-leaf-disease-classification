# Datasets

This project uses two Kaggle datasets for cross-domain tomato leaf disease classification. Raw image files are excluded from Git tracking due to GitHub repository size limits (3.53 GB training set), and can be reproduced cleanly using the Kaggle CLI downloader in [`scripts/download_datasets.py`](../scripts/download_datasets.py).

## Kaggle Sources

| Role | Kaggle Dataset | Size | Images | Notes |
|---|---|---:|---:|---|
| **Training & Val Pool** | [`mohamedgwad/balanced-classifier-plantdoc`](https://www.kaggle.com/datasets/mohamedgwad/balanced-classifier-plantdoc) | 3.53 GB | ~160k | Balanced 9-class tomato dataset; split 80/20 stratified (`seed=42`). Contains pre-augmented variants (see leakage note in report). |
| **Held-Out Field Test** | [`mohamedgwad/plan-doc`](https://www.kaggle.com/datasets/mohamedgwad/plan-doc) | 236.3 MB | 743 | Unsplit real-world field PlantDoc tomato subset across all 9 classes (0 corrupt images). |

## Verified 1-to-1 Class Mapping (`plan-doc` $\rightarrow$ Checkpoint)

The training dataset uses short class names whereas `mohamedgwad/plan-doc` prefixes each folder under `plantDoc/` with `tomato_`. All 9 classes map 1-to-1 (see [`class_mapping.json`](class_mapping.json)):

| `plan-doc` Folder (`plantDoc/...`) | Checkpoint Label | Test Images |
|---|---|---:|
| `tomato_bacterial_spot` | `bacterial_spot` | 110 |
| `tomato_early_blight` | `early_blight` | 88 |
| `tomato_healthy` | `healthy` | 63 |
| `tomato_late_blight` | `late_blight` | 111 |
| `tomato_leaf_mold` | `leaf_mold` | 91 |
| `tomato_septoria_leaf_spot` | `septoria_spot` | 149 |
| `tomato_spider_mites_two_spotted_spider_mite` | `spider_mites` | 2 |
| `tomato_tomato_mosaic_virus` | `mosaic_virus` | 54 |
| `tomato_tomato_yellow_leaf_curl_virus` | `yellow_leaf_curl` | 75 |
| **Total** | **9 classes** | **743** |

## Downloading via Kaggle CLI

1. Authenticate Kaggle CLI (`kaggle auth login` or place `kaggle.json` in `~/.kaggle/`).
2. Run:

```bash
# Download the held-out field test set only (236 MB)
python scripts/download_datasets.py --test-only

# Download both training (3.53 GB) and test (236 MB) datasets
python scripts/download_datasets.py --all
```
