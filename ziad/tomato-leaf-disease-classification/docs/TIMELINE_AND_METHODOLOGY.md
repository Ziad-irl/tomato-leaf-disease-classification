# Complete Project Timeline & Scientific Thinking Process (`Stages 0 → M4`)

This document records the exact chronological timeline, hypotheses, dead ends (kept honestly), forensic breakthroughs, and engineering decisions across all **19 executed Kaggle GPU runs** of the **E-JUST Graduation Project: General Field Tomato Leaf Disease Diagnosis**.

---

## Phase I — Lab-to-Field Scaling & The Native-224px Resolution Law (`Stages 0 → 6`)

| Stage | Goal & Hypothesis | Key Result (`plan-doc`, $n=743$) | Decision & Thinking Trigger |
|---|---|---|---|
| **Stage 0** | Baseline `ViT-S/16` (`224×224`, `21.7M` params) trained on `balanced-classifier-plantdoc` (`99.87%` val) | `80.48%` Top-1 / `88.69%` Top-2 / `0.0632` ECE / **`61.4%` errors $\ge 0.80$ conf** | The `+8.21 pt` Top-1→Top-2 gap proved features were strong, but field framing and overconfidence hurt deployment. |
| **Stage 1** | Zero-retrain Multi-Scale TTA (`6–18` views) + 5-fold OOF Split Conformal Prediction | **`82.23%` Top-1 (+1.75 pts)**; `TTA18` cut ECE `0.063 → 0.030` & hi-conf errs `61.4% → 43.0%`; `90.6%` Conformal coverage | **Kept.** Easy zero-retrain wins confirmed. Next: test stronger backbones (`DINOv2`, `ConvNeXt`, `ViT-B/16`). |
| **Stage 2 & 2b** | Test self-supervised `DINOv2-B/14` (`280px` & `252px`, full end-to-end fine-tuning) | `61.51%` (`2`) / `64.20%` (`2b`) — `bacterial_spot` `9%`, `YLCV` `17%` | **Reverted.** Stage 2 exposed an alphabetical tail-split bug + `CutMix`/blur damaging tiny lesions. Stage 2b proved full fine-tuning of `DINOv2` on lab-only data overfits lab-vs-outdoor background shortcuts — **key insight saved for Stage M3 partial freezing!** |
| **Stage 3** | Test pure ConvNet family (`ConvNeXt-Small`, `288px`, `49.5M`) + `ViT + ConvNeXt` ensemble | `80.89%` (1v) / `80.08%` (TTA6); Ensemble `89.77%` Top-2, `0.037` ECE | `91.5%` cross-family agreement & `84.5%` Oracle ceiling exposed a shared domain-shift bottleneck. |
| **Stage 4a** | Add web-scraped `PlantWild` + `Tomato-Village` (with triple-hash zero-leakage filter catching `171` overlaps) on `ConvNeXt-S 384px` | `63.12%` standalone (`val_field` capped at `66.9%`); `88.4%` `Tomato-Village`, `0.729` OOD; 3M Ens `90.85%` Top-2 | **Reverted standalone.** Web-scraped `PlantWild` label noise hurt clean classification; proved real field training requires audited farm data. |
| **Stage 4b** | Clean `ViT-B/16-384` (`86.1M`, 576 tokens) on clean `balanced-classifier-plantdoc` | `79.54%` (worse than `21.7M` `ViT-S/16-224`!); `100%` `Tomato-Village`, `0.832` OOD | **Major Clue — The Native-224px Hypothesis:** Dataset audit showed `100%` of train JPEGs are `256×256`. Upscaling `256px → 384px` smeared fine lesion edges and monotonically degraded field transfer! |
| **Stage 5a** | Zero-retrain `[CLS]` Attention-Guided Leaf-ROI + Excess-Green (`ExG`) cropping | `81.83%` (2 views), new `YLCV` record (`70.7%`), best single-model NLL (`0.716`) | **Kept.** Proved cropping clutter helps `YLCV` and calibration. |
| **Stage 5b** | Test **Native-224px Law** with `Swin-Base-224` (`86.7M`, IN22k→1k) | **`82.64%` Top-1 / `90.31%` Top-2** standalone; `ViT-S + Swin-B` hit **`83.71%`** | **Kept — Proved Native-224px Law!** |
| **Stage 6** | Confirm **Native-224px Law** with `ConvNeXt-Base-224` (`87.6M`) + 3-Family Dream Ensemble | `82.50%` (+2.42 pts over 288px `ConvNeXt-S`!); **3-Family Ensemble: `83.98%` Top-1 / `90.71%` Top-2 / `0.0333` ECE / `91.25%` Sel@80** | **Kept.** Confirmed scaling capacity on lab data hit an `~84–87%` ceiling — next step: test true cross-continent generalization! |

---

## Phase II — Cross-Continent Reality Check & Data-First Integrity Shield (`Stages 7, 8, D1–D3`)

| Stage | Goal & Hypothesis | Key Result | Decision & Thinking Trigger |
|---|---|---|---|
| **Stage 7** | Pure zero-shot audit of 4 families (5 models + 2 ensembles) across **4 completely unseen real-world farms** (`CCMT Ghana`, `Sylhet BD`, `FieldPlant Cameroon`, `PlantWild`) verified absent from `dataset_structure.txt` | Lab-trained models (`99.9%` val / `84%` `plan-doc`) **collapsed to `27.8–36.0%` mean unseen Top-1** (`14.8%` Cameroon!) and failed Ghana OOD (`0.41–0.49` AUROC). `Swin-B-224` ranked #1 (`36.0%`); `ViT-B-384` ranked **dead last (`27.8%`)**; reverted `DINOv2` ranked **#1 on BOTH African farms & best ECE across all 6 sets!** | **Turning Point:** Proved lab-dominated training cannot generalize to unseen farms — true multi-continent domain generalization is required. |
| **Stage 8** | First Leave-One-Continent-Out (LOCO) proof: `DGCosineSwinClassifier` (L2 hyperspherical embeddings + 5× MSD + Cosine Prototypes + soft `[0.5, 0.5]` merged blight) trained on Lab + Ghana + Bangladesh | Unseen Cameroon `FieldPlant_CM_Crop` vaulted **`14.77% → 56.90%` (+42.1 pts, 3.85×!)**; OOD AUROC jumped **`0.41 → 0.72` (Ghana)**, **`0.58 → 0.82` (BD)**, **`0.74 → 0.91` (Cameroon)** | **Proof of Concept.** Exposed domain-class confounding (`2,743` Ghana septoria vs `0` bacterial spot shifted `plan-doc` bacterial spot) → triggered strict Data-First audit before final modeling. |
| **Stage D1** | Global dataset provenance screening + inspection of user's own **`Physical Farm Test`** Egyptian RGB-D robot captures (`Test_2/3/4.mp4`) | Rejected **9 disguised trap datasets** containing hidden `PlantDoc`/`PlantVillage` copies; discovered Egyptian robot's YOLO fired `Septoria 0.86` / `Late Blight 0.75` on **far-distance greenhouse tunnels/ceilings (`Z > 60 cm`)** | Locked 4 clean real-field training domains + 5 strict unseen holdouts + 180 clean close-up Egyptian leaf candidates (`egypt_farm_clean_shortlist.csv`). |
| **Stage D2 & D3** | **3-Layer Deduplication & Zero-Leakage Shield** (`MD5` + tight `dHash ≤ 2` + Frozen `DINOv2-B/14` cosine $\ge 0.96$) + **4-Family & `DINOv2` k-NN Wrong-Label Forensics** | **Major Discovery:** Frozen `DINOv2` caught **408 hidden cropped/rotated/letterboxed leaks** inside `balanced-classifier-plantdoc` missed by `MD5`/`dHash` (**`188` `plan-doc`**, **`879` `Taiwan`** [`695 dHash + 184 DINOv2`], **`88` `PlantWild`**). All 4 real-field train sets had **0/0/0/0/0 overlap**. Visually quarantined **`30` mislabeled real-field images** (`9` Ghana, `21` `Eng-2026`, `0` `SLIF`) | Froze **`clean_multidomain_manifest_v1.json.gz`** (0.00% overlap across all 5 holdouts, cluster-grouped `group_id`s). |

---

## Phase III — Zero-Leakage 3-Paradigm Foundation Shootout (`Stages M1 → M3b`)

Every Phase III model was trained strictly on **`clean_multidomain_manifest_v1.json.gz`** (0.00% leakage) and evaluated identically across all **5 unseen regions + 5 OOD benchmarks**.

| Stage | Architecture & Intervention | 5R Mean Top-1 | Highlights & Scientific Diagnostic |
|---|---|---:|---|
| **Stage M1** | `DG-Cosine-Swin-Base-224` + Partial-Taxonomy Mask (`0.15`) + Copy-Paste (`p=0.50`) | `64.60%` (`63.81%` M4 1v) | First 0%-leakage model: `92.7%` truly unseen Taiwan, `63.4%` `Eng-E2`, `0.869`/`0.865` SLIF/Sylhet OOD. Exposed `76%` `plan-doc` `YLCV → mosaic_virus` drift. |
| **Stage M2** | `Swin-Base-224` + Full-9-Class CE + Feature `MixStyle` + Cross-Domain `SupCon` + `SWAD` | `64.30%` (`63.96%` M4 1v) | Raised Unseen Taiwan to `93.63%` (`bacterial_spot` `92.7%`) and `Eng-E2` to `64.43%`. Because `YLCV → mosaic` persisted (`83%`) under full CE, A/B comparison with Stage 8 **proved `SLIF-Tomato`'s `Mosaic` class** (no `YLCV` class in SLIF) conflates `TYLCV` + `ToMV`! |
| **Stage M3** | **Paradigm 2:** Partial-Freeze `DG-Cosine-DINOv2-B/14` (blocks `0..5` frozen, `42.5M` trainable) + **Soft-Viral `[0.5 mosaic, 0.5 YLCV]`** on `SLIF Mosaic` | `63.87%` (`63.84%` M4 1v) | **Unseen Africa Breakthrough:** Cameroon Crop **`61.02%` Exact / `72.2%` +Blight** (`4.1×` lab Swin!), Cameroon Full **`32.97%` / `66.8%` +Blight** (`YLCV` `26.2%` @ `100%` prec), **Unseen Cameroon OOD `0.7631`**, lowest standalone 5R ECE (`0.1419`), and `plan-doc` `YLCV` nearly doubled (`12% → 22.7%`). |
| **Stage M3b** | **Paradigm 3:** Partial-Freeze `DG-Cosine-BioCLIP` (`TreeOfLife-10M` Biological VLM ViT-B/16, blocks `0..5` frozen, `42.9M` trainable) + **Botanical Text-Prompt Prototype Init** + Soft-Viral `SLIF` | **`68.26%` (`68.32%` M4)** | **Shattered 4/5 Unseen Regions!** True 0-shot (0 imgs) = `20.5%` `plan-doc` / `12.1%` Taiwan; after 10 epochs: **Taiwan `97.13%` (`100%` Top-2 & `100%` Sel@80)**, **`Eng-E2` `73.19%` (+8.8 pts)**, **zero-leak `plan-doc` `69.31%`** (`YLCV` jumped `12% → 53.3%`!), **`PlantWild` `53.6%`**, Unseen Taiwan OOD **`0.744`**. |

---

## Phase IV — Grand Finale (`Stage M4`): Synergy, Framing, `MEMO` TTA & Live Egyptian Greenhouse Validation

1. **Experiment A — Multi-Paradigm Ensembles (Equal Weights, Zero Holdout Tuning):**
   - **`Ens2 (DINOv2 + BioCLIP, 50/50)`:** **All-Time 5-Region Zero-Leakage Champion — `69.55%` Mean Top-1 / `84.88%` Top-2 / `0.6622` MF1 / `75.04%` Sel@80 / `0.1009` ECE** (`-53.5%` ECE vs Swin M2; Taiwan `96.2%`, `Eng-E2` `72.0%` / `92.5%` T2, `plan-doc` `67.8%`, Cameroon Crop `57.1%` / `70.4%` +Blight, `PlantWild` `54.5%`).
   - **`Ens3 (Swin M1 + DINOv2 + BioCLIP, 1/3)`:** **Lowest 5-Region Mean ECE (`0.0995`)**, **PlantWild record (`56.1%` / `79.5%` T2)**, **Unseen Taiwan OOD record (`0.7774` Mahal)**, **`0.8630` SLIF OOD**.
2. **Experiment B — Quantitative Detection vs. Classification Answer (Framing Ablation):**
   - On multi-leaf Cameroon full frames (`FieldPlant_CM_Full`, $n=322$), raw full-frame (`24.18%`) and heuristic `ExG` (`24.18%`) fail to isolate individual leaves, whereas an **Oracle 1-Class Leaf-Box crop jumps to `55.45%` (+31.27 pts, 2.3×!) and cuts ECE by `70%` (`0.355 → 0.108`)** — settling the thesis architecture as a **decoupled 1-class leaf detector + specialized multi-paradigm classifier**.
3. **Experiment C — Zero-Label `MEMO` Single-Image Test-Time Adaptation:**
   - Improved **every model** on `plan-doc` (**`BioCLIP` hit `69.45%`**) and lifted **`BioCLIP` `+3.63 pts`** on Cameroon crops (`48.43% → 52.06%`), while degrading cluttered multi-leaf full frames (`CM_Full` `32.97% → 29.67%`).
4. **Experiment D — Live Egyptian RGB-D Greenhouse Robot Stress Test (`25` real crops from `Test_2/3/4.mp4`):**
   - **100% rejection of far-distance greenhouse-tunnel/ceiling false positives** (`Z=323.6 cm`, `Z=999 cm`: `MSP 26–32%`, `MahZ = -10.3σ to -12.9σ`), corrected YOLO's `Early Blight` false alarm on dusty healthy leaves (`ID_0009 → Healthy 87%`), and established the **3-Gate Robotic Deployment Protocol** (`Z ≤ 45 cm` + `FROZEN_STABLE` → 1-Class Leaf Crop + `DINOv2 + BioCLIP` → greenhouse-calibrated OOD cutoff `τ_Mah ≈ -9.5σ`).
