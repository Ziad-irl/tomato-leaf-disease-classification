# Datasets & Zero-Leakage Data Integrity Inventory (`v2.0`)

Raw image archives are excluded from Git history due to size limits (>6 GB total) and can be reproduced cleanly via [`scripts/download_datasets.py`](../scripts/download_datasets.py). The exact frozen, zero-leakage manifest used by all Phase III–IV models is archived directly in this repository at [`results/stage_d2_d3/clean_multidomain_manifest_v1.json.gz`](../results/stage_d2_d3/clean_multidomain_manifest_v1.json.gz).

---

## 1. Audited Multi-Continent Corpus (10 Global Datasets + 1 Live Egyptian RGB-D Robot Set)

### A. Training Pool Domains (5 Sources — 0.00% Overlap with All 5 Holdouts After Stage D2+D3)

| Domain | Kaggle Slug | Region / Capture | Role & Stage D2+D3 Hygiene Summary |
|---|---|---|---|
| **Lab Baseline** | [`mohamedgwad/balanced-classifier-plantdoc`](https://www.kaggle.com/datasets/mohamedgwad/balanced-classifier-plantdoc) | Mixed Lab (`256×256` JPEGs) | Original 160,793 imgs → stripped `112,120` `_aug_` copies, `4,017` exact dups, & **408 DINOv2 + 695 dHash leaks** vs holdouts → **`43,497` clean originals**. See [`dataset_structure.txt`](dataset_structure.txt). |
| **West Africa** | [`nirmalsankalana/crop-pest-and-disease-detection`](https://www.kaggle.com/datasets/nirmalsankalana/crop-pest-and-disease-detection) (`CCMT Ghana`) | Ghana outdoor farms | `0` holdout leaks; removed `13` corrupt + `479` internal dups; clustered `5,294 → 4,475` groups; quarantined `9` mislabeled imgs. Includes merged `blight` (soft `[0.5, 0.5]`) & `verticillium_wilt` OOD. |
| **South Asia #1** | [`farukalam/tomato-leaf-diseases-detection-computer-vision`](https://www.kaggle.com/datasets/farukalam/tomato-leaf-diseases-detection-computer-vision) (`Sylhet BD`) | Bangladesh outdoor farms | `0` holdout leaks; clustered `327 → 92` unique scenes; removed `757` tiny `<64px` boxes in Crop. Includes `target_spot`/`black_spot` OOD. |
| **South Asia #2** | [`jasonjunnanchen/eng-2026-712-701-tomato-transfer-data-and-code`](https://www.kaggle.com/datasets/jasonjunnanchen/eng-2026-712-701-tomato-transfer-data-and-code) (`E1 + Target`) | Independent outdoor farm splits | `0` holdout leaks; `2,079` imgs; quarantined `21` visually confirmed mislabeled imgs. (`E2` split held out 100% unseen!) |
| **South Asia #3** | [`romiyalgeorge/slif-tomato-dataset`](https://www.kaggle.com/datasets/romiyalgeorge/slif-tomato-dataset) (`SLIF-Tomato`) | Sri Lanka outdoor farms | `0` holdout leaks; `888` imgs (`0` quarantined). `Mosaic` uses Soft-Viral `[0.5 mosaic, 0.5 YLCV]` target in Stages M3–M3b. Includes `wilt`/`mildew` OOD. |

### B. Strict Unseen Holdout Benchmarks (5 Regions — NEVER Used in Training!)

| Unseen Holdout | Kaggle Slug | Region | Exact Eval Count | Notes |
|---|---|---|---:|---|
| **`HOLDOUT_plan_doc`** | [`mohamedgwad/plan-doc`](https://www.kaggle.com/datasets/mohamedgwad/plan-doc) | Global web/field (`PlantDoc`) | `743` (9 cls) | **188 hidden cropped/rotated leaks** stripped from train pool in Stage D2! Exact mapping in [`class_mapping.json`](class_mapping.json). |
| **`HOLDOUT_FieldPlant_CM`** | [`manhhoangvan/fieldplant`](https://www.kaggle.com/datasets/manhhoangvan/fieldplant) | Cameroon (Central Africa) | `817` Crop / `322` Full + `400` OOD | True unseen African outdoor farms (`3120×3120` multi-leaf scenes + YOLO leaf boxes). |
| **`HOLDOUT_PlantWild`** | [`mariaboukhelf/plantwild`](https://www.kaggle.com/datasets/mariaboukhelf/plantwild) | Global in-the-wild | `1,881` (8 cls) | `88` train-pool leaks stripped in Stage D2. |
| **`HOLDOUT_Eng2026_E2`** | [`jasonjunnanchen/eng-2026-712-701-tomato-transfer-data-and-code`](https://www.kaggle.com/datasets/jasonjunnanchen/eng-2026-712-701-tomato-transfer-data-and-code) (`E2`) | Unseen South Asia Farm #3 | `1,324` (3 cls) | Completely independent environmental transfer split. |
| **`HOLDOUT_Taiwan`** | [`nirmalsankalana/taiwan-tomato-leaves-dataset`](https://www.kaggle.com/datasets/nirmalsankalana/taiwan-tomato-leaves-dataset) | Taiwan (East Asia) | `314` ID + `308` OOD | **879 hidden leaks** (`695 dHash + 184 DINOv2`) stripped from `balanced_orig` in Stage D2! |

### C. Live Egyptian RGB-D Greenhouse Robot Stress Test (Middle East — Private Deployment Validation)
- **Source:** Team's Intel RealSense RGB-D greenhouse robot captures (`Test_2.mp4`, `Test_3.mp4`, `Test_4.mp4`, 320 raw tracked crops; private Kaggle pack `ziadelkenawy/egypt-physical-farm-stress-test`).
- **Included Metadata CSVs:**
  - [`egypt_farm_clean_shortlist.csv`](egypt_farm_clean_shortlist.csv): `180` clean `FROZEN_STABLE` close-up (`Z ∈ [4, 45] cm`) leaf candidates ready for agronomist labeling.
  - [`egypt_stress_metadata.csv`](egypt_stress_metadata.csv): Exact 25-crop stress-test split (`18` close-up leaves + `7` far-distance/untracked greenhouse false positives) evaluated in Stage M4 Exp. D.

---

## 2. Rejected Trap Datasets (Stage D1 Provenance Audit)

To guarantee zero benchmark contamination, Stage D1 inspected and **rejected 9 public Kaggle datasets** marketed as field data that secretly contained `PlantDoc` (direct test leakage), `PlantVillage` copies, or restrictive non-commercial/web-scraped merges:
- `hassnain973/...pakistan`, `syedhashirali260/...`, `sebastianpalaciob/...`, `saniyaverma914/cropdg...`, `ahmednasser83/...`, `vasantharank/...`, `ibrahimagabardiop/...`, `nagabushan/...ai-challenger`, `weitianqi/plantseg`.

---

## 3. Reproducible Download via Kaggle CLI

```bash
pip install kaggle
kaggle auth login

# Phase I baseline datasets only (balanced-classifier-plantdoc + plan-doc)
python scripts/download_datasets.py --phase1

# All 5 strict unseen holdout benchmarks
python scripts/download_datasets.py --holdouts-only

# All 9 public multi-continent datasets (Train Pool + Unseen Holdouts)
python scripts/download_datasets.py --all-multidomain
```
