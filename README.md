# Vision Transformer (ViT-S/16) for Tomato Leaf Disease Classification

Graduation project repository for cross-domain tomato leaf disease classification using **Vision Transformers (`ViT-S/16`)**, trained on `balanced-classifier-plantdoc` and evaluated zero-shot on real-world field images from **PlantDoc (`mohamedgwad/plan-doc`)**.

Includes the training notebook, Kaggle CLI evaluation pipeline, full metrics & error-analysis artifacts, dataset download manifests, pre-trained checkpoint release, and a publication-grade **LaTeX technical report** covering model architecture, Multi-Head Self-Attention mechanics, results, improvement roadmap, and targetable research gaps.

---

## Headline Results (`mohamedgwad/plan-doc`, n = 743)

| Metric | Value | Notes |
|---|---:|---|
| **Architecture** | `vit_small_patch16_224.augreg_in21k_ft_in1k` | 21,669,129 params (12 blocks, 6 heads, $d_k=64$, fused SDPA) |
| **In-Domain Val Accuracy** | **99.87%** | Epoch 12 on 80/20 split of `balanced-classifier-plantdoc` (`val_loss = 0.4888`) |
| **Held-Out Test Top-1 Accuracy** | **80.48%** | 598 / 743 field images on full `plan-doc` |
| **Held-Out Test Top-2 Accuracy** | **88.69%** | +8.21 pts lift (strong underlying class ranking) |
| **Weighted F1** | **0.8002** | Across all 9 classes |
| **Macro F1 (All 9 / Excl. `spider_mites`)** | **0.7135 / 0.8027** | `spider_mites` has only $n=2$ images in `plan-doc` |

<p align="center">
  <img src="results/curves.png" alt="Training and Validation Curves" width="49%" />
  <img src="results/confusion_matrix.png" alt="Confusion Matrix on Plan-Doc" width="49%" />
</p>

### Per-Class Performance

| Class | Support | Precision | Top-1 Recall | Top-2 Recall | F1-Score |
|---|---:|---:|---:|---:|---:|
| `healthy` | 63 | 0.8310 | 0.9365 | 0.9365 | **0.8806** |
| `late_blight` | 111 | 0.8374 | 0.9279 | 0.9820 | **0.8803** |
| `septoria_spot` | 149 | 0.8037 | 0.8792 | 0.9530 | **0.8397** |
| `leaf_mold` | 91 | 0.9200 | 0.7582 | 0.8352 | **0.8313** |
| `early_blight` | 88 | 0.7524 | 0.8977 | 0.9886 | **0.8187** |
| `yellow_leaf_curl` | 75 | 0.9259 | 0.6667 | 0.8000 | **0.7752** |
| `mosaic_virus` | 54 | 0.7143 | 0.8333 | 0.8889 | **0.7692** |
| `bacterial_spot` | 110 | 0.7045 | 0.5636 | 0.7091 | **0.6263** |
| `spider_mites` | 2 | 0.0000 | 0.0000 | 0.0000 | **0.0000** |

---

## Repository Structure

```text
├── notebooks/
│   └── plantdoc_vit_s16_kaggle.ipynb      # Kaggle T4x2 training & evaluation notebook
├── scripts/
│   ├── download_datasets.py               # Reproducible Kaggle CLI dataset downloader
│   └── kaggle_eval/
│       ├── eval_plantdoc_vit_s16.py       # Held-out plan-doc evaluation script (1-to-1 class mapping)
│       └── kernel-metadata.json           # Kaggle CLI kernel push configuration
├── datasets/
│   ├── README.md                          # Dataset links, sizes, class mapping & leakage notes
│   └── class_mapping.json                 # Exact plan-doc folder -> checkpoint label mapping
├── results/
│   ├── history.csv                        # 12-epoch training/validation metrics
│   ├── curves.png                         # Loss & accuracy learning curves
│   ├── confusion_matrix.png               # Normalized confusion matrix with raw counts (n=743)
│   ├── test_metrics.json                  # Full JSON metrics & confusion matrix
│   ├── test_predictions.csv               # Per-image predictions, confidences & top-2 predictions
│   ├── classification_report.txt          # Full scikit-learn classification report
│   └── vit-s16-eval-on-plan-doc.log       # Kaggle GPU evaluation log
├── report/
│   ├── vit_s16_plantdoc_report.tex        # Reconstructed LaTeX source (TikZ, PGFPlots, tcolorbox)
│   └── vit_s16_plantdoc_report.pdf        # Compiled 6-page technical report & research gaps
├── requirements.txt
└── .gitignore
```

---

## Pretrained Checkpoint (`v1.0` Release)

The trained weights (`best_vit_s16.pth`, 82.7 MB, 21.67M parameters) are hosted as a GitHub Release asset to keep Git cloning fast:

- **GitHub Release (`v1.0`):** [Download `best_vit_s16.pth`](https://github.com/Ziad-irl/tomato-leaf-disease-classification-vit/releases/tag/v1.0)
- **Kaggle Training Notebook:** [notebook4d9b442284](https://www.kaggle.com/code/ziadelkenawy/notebook4d9b442284)
- **Kaggle Evaluation Kernel:** [vit-s16-eval-on-plan-doc](https://www.kaggle.com/code/ziadelkenawy/vit-s16-eval-on-plan-doc)

---

## Quickstart

### 1. Install Dependencies & Download Datasets
```bash
pip install -r requirements.txt
kaggle auth login

# Download held-out test set (236 MB) or --all for train (3.53 GB) + test
python scripts/download_datasets.py --test-only
```

### 2. Re-Run Evaluation on Kaggle via Kaggle CLI
```bash
kaggle kernels push -p scripts/kaggle_eval
kaggle kernels status ziadelkenawy/vit-s16-eval-on-plan-doc
kaggle kernels output ziadelkenawy/vit-s16-eval-on-plan-doc -p results/
```

### 3. Rebuild the LaTeX Report
```bash
cd report
pdflatex -interaction=nonstopmode vit_s16_plantdoc_report.tex
pdflatex -interaction=nonstopmode vit_s16_plantdoc_report.tex
```

---

## Technical Report & Targetable Research Gaps

Read the full 6-page LaTeX-compiled report in [`report/vit_s16_plantdoc_report.pdf`](report/vit_s16_plantdoc_report.pdf) (source: [`report/vit_s16_plantdoc_report.tex`](report/vit_s16_plantdoc_report.tex)). It covers:
1. **Model Architecture & Verified Parameter Breakdown** (`21,669,129` parameters across 152 tensors)
2. **Multi-Head Self-Attention & Fused SDPA Deep-Dive** ($H=6, d_k=64$, $\sqrt{d_k}$ scaling, Tesla T4 SRAM tiling)
3. **Training & Held-Out `plan-doc` Analysis** (label-smoothing Shannon entropy floor $H_{\min} \approx 0.4848$, Top-1 vs Top-2 lift, error clusters, and overconfidence audit)
4. **Prioritized Improvement Roadmap** (`P1`–`P7`: TTA, temperature scaling, $384\times 384$ / DINOv2 / ConvNeXt, leaf-crop detection, pHash deduplicated splits, LLRD/EMA, ViT+CNN ensemble)
5. **7 Research Gaps for the Graduation Thesis**:
   - Lab-to-field domain generalization & pHash leakage auditing
   - Attention-guided multi-scale zoom-in for fine necrotic micro-lesions
   - Uncertainty calibration, Split Conformal Prediction sets & OOD rejection
   - Long-tail / rare pathogen recognition via symptom-prompted Vision-Language Models (BioCLIP/SigLIP)
   - Background-shortcut suppression via lesion-faithful attention regularization
   - Multi-leaf, co-infection (multi-label) & disease severity grading
   - Cross-architecture knowledge distillation for offline edge/mobile farming
