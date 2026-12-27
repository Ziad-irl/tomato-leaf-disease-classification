# ViT-MoE Cross-Dataset Evaluation Experiments (PlantDoc)

This directory contains organized cross-dataset evaluation experiments of **ViT-MoE** (Salman et al., 2025) models on the **PlantDoc tomato subset** (**743 images across 9 matching classes**; `target_spot` is absent in PlantDoc).

Each experiment lives in its own numbered subfolder containing:
- `eval_plantdoc.ipynb` — evaluation notebook with `CHECKPOINT_PATH` updated to point to the local checkpoint filename.
- `<experiment_name>.pt` — the corresponding PyTorch checkpoint.

> Note: Two redundant MambaVision checkpoint copies (`best_MambaVision_T_MoE_Tomato9_Kaggle.pt` and `best_MambaVision_T_MoE_V2_Tomato9_Kaggle.pt`) were previously sitting in `checkpoints/` with no evaluation notebook here. They were verified byte-identical (`cmp`) to the copies in `../vim-moe/checkpoints/` and `../vim-moe-reg/checkpoints/` and removed from this directory.

## Directory Layout & Results Summary

| Folder | Training Dataset | Classes | Split Protocol | Checkpoint File | Eval Protocol | PlantDoc Acc | Macro F1 | Weighted F1 |
|---|---|---:|---|---|---|---:|---:|---:|
| [00_summary/](00_summary/) | — | — | — | `results_log.txt`, `vit_moe_experiments.pdf` | Combined notes & PDF report | — | — | — |
| [01_vitmoe_ours10cls_leaky/](01_vitmoe_ours10cls_leaky/) | Custom dataset (10 cls by mistake, incl. `target_spot`) | 10 | Split after augmentation (leaky) | `vitmoe_ours10cls_leaky.pt` | 9 matching (0/743 `target_spot` pred.) | **81.70%** | **0.7238** | **0.8105** |
| [02_vitmoe_ours9cls_leaky/](02_vitmoe_ours9cls_leaky/) | Custom dataset | 9 | Split after augmentation (leaky) | `vitmoe_ours9cls_leaky.pt` | 9 matching | **79.27%** | **0.6978** | **0.7834** |
| [03_vitmoe_ours9cls_leakfree_last-ep15/](03_vitmoe_ours9cls_leakfree_last-ep15/) | Custom dataset | 9 | Split before augmentation (leak-free), epoch 15* | `vitmoe_ours9cls_leakfree_ep15.pt` | 9 matching | **77.79%** | **0.6852** | **0.7709** |
| [04_vitmoe_ours9cls_leakfree_best/](04_vitmoe_ours9cls_leakfree_best/) | Custom dataset | 9 | Split before augmentation (leak-free), best val ckpt* | `vitmoe_ours9cls_leakfree_best.pt` | 9 matching | **78.20%** | **0.6907** | **0.7737** |
| [05_vitmoe_ours9cls_leakfree_v2/](05_vitmoe_ours9cls_leakfree_v2/) | Custom dataset (Nov 21 retrain) | 9 | Leak-free | `vitmoe_ours9cls_leakfree_v2.pt` | 9 matching | **76.04%** | **0.6707** | **0.7530** |
| [06_vitmoe_plantvillage9cls/](06_vitmoe_plantvillage9cls/) | PlantVillage (tomato subset) | 9 | Standard | `vitmoe_plantvillage9cls.pt` | 9 matching | **32.03%** | **0.2045** | **0.2544** |
| [07_vitmoe_paper_pv38_reg/](07_vitmoe_paper_pv38_reg/) | PlantVillage PV_200 (all crops, Salman et al. w/ REG) | 38 | Paper weights | `vitmoe_paper_pv38_reg.pt` | 9 masked / 10 tomato / 38 exact | **28.26%** / 24.90% / 20.46% | **0.1222** / 0.1176 | **0.1632** / 0.1750 |
| [08_vitmoe_paper_pv38_noreg/](08_vitmoe_paper_pv38_noreg/) | PlantVillage PV_200 (all crops, Salman et al. no REG) | 38 | Paper weights | `vitmoe_paper_pv38_noreg.pt` | 9 masked / 10 tomato / 38 exact | **24.76%** / 19.52% / 13.19% | **0.1070** / 0.0937 | **0.1539** / 0.1481 |

\* See **Epoch-Label Discrepancy** below.

### Checkpoint Mapping (Old Name → New Name)

| Folder | Original Notebook | Original Checkpoint | New Checkpoint |
|---|---|---|---|
| `01_vitmoe_ours10cls_leaky` | `test_plantdoc_notebook_ours_10classes.ipynb` | `ours_10_classes.pt` | `vitmoe_ours10cls_leaky.pt` |
| `02_vitmoe_ours9cls_leaky` | `test_ours_9classes_best12epoch_datanot _splitted.ipynb` | `the matching 9 classes without splitting .pt` | `vitmoe_ours9cls_leaky.pt` |
| `03_vitmoe_ours9cls_leakfree_last-ep15` | `test_ours_9classes_15epoch.ipynb` | `9_classes_15_epochs_splitted_epoch15.pt` | `vitmoe_ours9cls_leakfree_ep15.pt` |
| `04_vitmoe_ours9cls_leakfree_best` | `test_ours_9classes_best12epoch.ipynb` | `best_9_classes_15_epochs_splitted.pt` | `vitmoe_ours9cls_leakfree_best.pt` |
| `05_vitmoe_ours9cls_leakfree_v2` | `antileak_vit-moe.ipynb` | `vit-moe-leakgefree.pt` | `vitmoe_ours9cls_leakfree_v2.pt` |
| `06_vitmoe_plantvillage9cls` | `test_plantdoc_notebook.ipynb` | `plantvillage.pt` | `vitmoe_plantvillage9cls.pt` |
| `07_vitmoe_paper_pv38_reg` | `test_plantdoc_moe_reg_pv200.ipynb` | `MOE_REG_PV200.pt` | `vitmoe_paper_pv38_reg.pt` |
| `08_vitmoe_paper_pv38_noreg` | `test_plantdoc_moe_noreg_pv200.ipynb` | `MOE_NOREG_PV200.pt` | `vitmoe_paper_pv38_noreg.pt` |

### MD5 Check (Same-Size Checkpoints)

`vitmoe_ours9cls_leaky.pt` and `vitmoe_ours9cls_leakfree_v2.pt` are both `353,210,087` bytes, so they were checked with `md5sum` and confirmed **distinct**:
- `vitmoe_ours9cls_leakfree_v2.pt` (formerly `vit-moe-leakgefree.pt`): `a27b5179daba69ec884d1f39120524b3`
- `vitmoe_ours9cls_leaky.pt` (formerly `the matching 9 classes without splitting .pt`): `c8c94734b3f354abd56a2cb4476b5097`

Both checkpoints are retained.

## Key Findings

1. **Leakage impact (~1–3 percentage points on PlantDoc):** Splitting after augmentation (`01`/`02`) yielded 79.27% (9-class) and 81.70% (10-class) on PlantDoc. Switching to a leak-free split before augmentation (`03`/`04`/`05`) yielded 76.04%–78.20%, proving the large jump over PlantVillage is genuinely driven by the custom dataset's visual diversity rather than train/val leakage.
2. **Severe PlantVillage → PlantDoc domain gap:** Models trained solely on PlantVillage collapse to **24.76%–32.03%** (constrained 9-class) on PlantDoc tomato images. Official 38-class paper weights also leak heavily into absent `target_spot`: **208/743 (27.99%)** with REG and **209/743 (28.13%)** without REG.
3. **Unreliable `spider_mites` class:** PlantDoc contains only **2** `spider_mites` images; every single ViT-MoE configuration scores **F1 = 0.0000** on it, pulling down Macro F1 substantially.
4. **Hardest major class (`bacterial_spot`):** Across the custom-dataset runs (`01`–`05`), `bacterial_spot` (110 images) consistently has the lowest recall among major classes (**~0.44–0.52**; F1 **0.5393–0.6196**).

## Discrepancy Note: Epoch-15 vs. Best-Epoch-12 Labels

`00_summary/results_log.txt` and `00_summary/vit_moe_experiments.pdf` swap the labels of folders `03` and `04` relative to the actual saved notebook `CHECKPOINT_PATH` → output pairs:
- **In the notebooks (ground truth followed here):**
  - `test_ours_9classes_15epoch.ipynb` loaded `9_classes_15_epochs_splitted_epoch15.pt` → **77.79%** Acc / **0.6852** Macro F1 (`03_vitmoe_ours9cls_leakfree_last-ep15/`)
  - `test_ours_9classes_best12epoch.ipynb` loaded `best_9_classes_15_epochs_splitted.pt` → **78.20%** Acc / **0.6907** Macro F1 (`04_vitmoe_ours9cls_leakfree_best/`)
- **In `results_log.txt` and `vit_moe_experiments.pdf`:** they label **78.20%** as "epoch 15" and **77.79%** as "best epoch 12".

## How to Run an Evaluation Notebook

1. `cd` into the specific experiment folder (e.g., `04_vitmoe_ours9cls_leakfree_best/`), so relative `CHECKPOINT_PATH = "<newname>.pt"` resolves correctly.
2. Update `PLANTDOC_ROOT = "plantDoc"` inside Cell 2 to point to your PlantDoc directory.
   - **Important:** For the paper-weight notebooks (`07`, `08`), `PLANTDOC_ROOT` should point to a **full 28-class PlantDoc** copy if you want to run the 38-class unconstrained benchmark cell. The repo's shared `/home/gwad/grad-2/data/plantDoc` contains **only the 9 tomato class folders** (743 images total).
3. Note that the saved markdown headers in several notebooks still mention "10 classes" from the original template even when evaluating 9-class checkpoints; the actual class definitions are in Cell 2.
