"""Stage 1: Inference-Time TTA, Out-of-Fold Calibration/Conformal Audit & Train-Set Forensics.

Runs on Kaggle GPU against:
  - ziadelkenawy/vit-s16-plantdoc-weights (best_vit_s16.pth)
  - mohamedgwad/plan-doc (743 held-out field images, 9 classes)
  - mohamedgwad/balanced-classifier-plantdoc (fast metadata/duplicate forensics for Stage 2)
"""

import collections
import json
import os
import random
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

try:
    import timm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

FOLDER_TO_CLASS = {
    "tomato_bacterial_spot": "bacterial_spot",
    "tomato_early_blight": "early_blight",
    "tomato_healthy": "healthy",
    "tomato_late_blight": "late_blight",
    "tomato_leaf_mold": "leaf_mold",
    "tomato_septoria_leaf_spot": "septoria_spot",
    "tomato_spider_mites_two_spotted_spider_mite": "spider_mites",
    "tomato_tomato_mosaic_virus": "mosaic_virus",
    "tomato_tomato_yellow_leaf_curl_virus": "yellow_leaf_curl",
}


def find_checkpoint(input_root="/kaggle/input"):
    for dp, _, fns in os.walk(input_root):
        if "best_vit_s16.pth" in fns:
            return os.path.join(dp, "best_vit_s16.pth")
    raise FileNotFoundError(f"best_vit_s16.pth not found under {input_root}")


def find_plantdoc_root(input_root="/kaggle/input"):
    expected = set(FOLDER_TO_CLASS.keys())
    best_dp, best_hits = None, 0
    for dp, dns, _ in os.walk(input_root):
        hits = sum(1 for d in dns if d.strip().lower() in expected)
        if hits > best_hits:
            best_dp, best_hits = dp, hits
    if best_dp is None or best_hits < 2:
        raise FileNotFoundError(f"plan-doc class folder root not found under {input_root}")
    return best_dp


def find_train_root(input_root="/kaggle/input", ckpt_classes=None):
    expected = set(ckpt_classes or [])
    best_dp, best_hits = None, 0
    for dp, dns, _ in os.walk(input_root):
        hits = sum(1 for d in dns if d.strip().lower().replace(" ", "_").replace("-", "_") in expected)
        if hits > best_hits:
            best_dp, best_hits = dp, hits
    return best_dp, best_hits


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def inspect_train_dataset(train_root):
    """Fast forensics on balanced-classifier-plantdoc to design a leak-free Stage 2 split."""
    if not train_root:
        return {"found": False}
    print(f"\n=== STAGE 2 FORENSICS: Inspecting {train_root} ===")
    t0 = time.time()
    rng = random.Random(42)
    class_counts = {}
    sample_filenames = {}
    size_counter = collections.Counter()
    exact_dhash_dups = 0
    sampled_total = 0
    seen_hashes = {}
    cross_class_dups = 0
    prefix_patterns = collections.Counter()

    for cls_dir in sorted(os.listdir(train_root)):
        full = os.path.join(train_root, cls_dir)
        if not os.path.isdir(full):
            continue
        files = [f for f in os.listdir(full) if os.path.splitext(f)[1].lower() in IMG_EXT]
        class_counts[cls_dir] = len(files)
        sample_filenames[cls_dir] = sorted(files)[:8]

        # Inspect filename stem patterns
        for f in files[:2000]:
            stem = os.path.splitext(f)[0]
            if "_" in stem:
                toks = stem.split("_")
                if len(toks[-1]) <= 6:
                    prefix_patterns[f"*_{toks[-1]}"] += 1
            if "aug" in stem.lower():
                prefix_patterns["contains_aug"] += 1
            if "flip" in stem.lower() or "rot" in stem.lower():
                prefix_patterns["contains_flip_or_rot"] += 1

        # Sample up to 300 images per class for resolution & dHash collision check
        sample = rng.sample(files, min(300, len(files)))
        for f in sample:
            p = os.path.join(full, f)
            try:
                with Image.open(p) as im:
                    size_counter[f"{im.width}x{im.height}"] += 1
                    h = dhash(im)
                    sampled_total += 1
                    if h in seen_hashes:
                        exact_dhash_dups += 1
                        if seen_hashes[h] != cls_dir:
                            cross_class_dups += 1
                    else:
                        seen_hashes[h] = cls_dir
            except Exception:
                pass

    info = {
        "found": True,
        "train_root": train_root,
        "total_images": sum(class_counts.values()),
        "num_classes": len(class_counts),
        "class_counts": class_counts,
        "sample_filenames": sample_filenames,
        "top_resolutions": size_counter.most_common(12),
        "dhash_sample_size": sampled_total,
        "exact_dhash_collisions_in_sample": exact_dhash_dups,
        "exact_dhash_collision_rate": round(exact_dhash_dups / max(1, sampled_total), 4),
        "cross_class_dhash_collisions": cross_class_dups,
        "filename_patterns": prefix_patterns.most_common(15),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"Total train images: {info['total_images']} across {info['num_classes']} classes ({info['elapsed_sec']}s)")
    print("Class counts:", class_counts)
    print("Top resolutions:", info["top_resolutions"][:6])
    print(f"dHash sample ({sampled_total} imgs): {exact_dhash_dups} exact collisions ({info['exact_dhash_collision_rate']*100:.2f}%), cross-class={cross_class_dups}")
    for c, fns in list(sample_filenames.items())[:3]:
        print(f"  Sample filenames [{c}]: {fns[:5]}")
    return info


def compute_ece(probs, gts, n_bins=15):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == gts).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if mask.any():
            ece += (mask.sum() / len(gts)) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def nll_from_logits(logits, gts, temp=1.0):
    scaled = logits / temp
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(gts)), gts].mean())


def softmax_np(logits, temp=1.0):
    s = logits / temp
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_logits(name, logits, gts, classes):
    probs = softmax_np(logits, temp=1.0)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    preds = top2[:, 0]
    acc = float(accuracy_score(gts, preds))
    top2_acc = float(np.mean((top2[:, 0] == gts) | (top2[:, 1] == gts)))
    wf1 = float(f1_score(gts, preds, average="weighted", zero_division=0))
    mf1_9 = float(f1_score(gts, preds, average="macro", zero_division=0))
    # 8-class macro F1 excluding spider_mites (n=2)
    keep8 = [i for i, c in enumerate(classes) if c != "spider_mites"]
    mf1_8 = float(f1_score(gts, preds, labels=keep8, average="macro", zero_division=0))
    rep = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    ece = compute_ece(probs, gts)
    nll = nll_from_logits(logits, gts, temp=1.0)
    wrong = preds != gts
    confs = probs.max(axis=1)
    hi_err_rate = float((confs[wrong] >= 0.80).mean()) if wrong.any() else 0.0
    res = {
        "strategy": name,
        "top1_acc": acc,
        "top2_acc": top2_acc,
        "weighted_f1": wf1,
        "macro_f1_9": mf1_9,
        "macro_f1_8": mf1_8,
        "bacterial_spot_recall": float(rep["bacterial_spot"]["recall"]),
        "yellow_leaf_curl_recall": float(rep["yellow_leaf_curl"]["recall"]),
        "ece_raw": ece,
        "nll_raw": nll,
        "err_conf_ge_80_pct": hi_err_rate,
    }
    print(
        f"[{name:24s}] Top1={acc*100:5.2f}% | Top2={top2_acc*100:5.2f}% | "
        f"wF1={wf1:.4f} | mF1(8)={mf1_8:.4f} | bact_rec={res['bacterial_spot_recall']*100:5.1f}% | "
        f"ylcv_rec={res['yellow_leaf_curl_recall']*100:5.1f}% | ECE={ece:.4f}"
    )
    return res


def oof_calibration_and_conformal(logits, gts):
    """Strict 5-fold out-of-fold temperature scaling & split conformal prediction (zero leakage)."""
    # Note: spider_mites has n=2 so use 5-fold where tiny classes fall cleanly into folds
    # Use regular StratifiedKFold on classes with >=5 samples, assign tiny classes deterministically
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Build safe stratification labels (merge classes with <5 samples into a single bucket just for splitting)
    counts = collections.Counter(gts.tolist())
    strat_y = np.array([y if counts[y] >= 5 else -1 for y in gts])

    oof_cal_probs = np.zeros_like(logits, dtype=np.float64)
    temps = []

    conformal_results = {alpha: {"covered": [], "set_sizes": []} for alpha in (0.10, 0.05)}

    for tr_idx, va_idx in skf.split(logits, strat_y):
        # Fit scalar temperature T on tr_idx only
        opt = minimize_scalar(
            lambda t: nll_from_logits(logits[tr_idx], gts[tr_idx], temp=t),
            bounds=(0.2, 10.0),
            method="bounded",
        )
        t_star = float(opt.x)
        temps.append(t_star)

        tr_probs = softmax_np(logits[tr_idx], temp=t_star)
        va_probs = softmax_np(logits[va_idx], temp=t_star)
        oof_cal_probs[va_idx] = va_probs

        # Split conformal prediction (LAC score = 1 - p_true)
        cal_scores = 1.0 - tr_probs[np.arange(len(tr_idx)), gts[tr_idx]]
        n_cal = len(cal_scores)
        for alpha in (0.10, 0.05):
            q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
            q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
            pred_sets = (1.0 - va_probs) <= q_hat
            # Ensure non-empty set (always include argmax if empty)
            empty = pred_sets.sum(axis=1) == 0
            if empty.any():
                pred_sets[empty, va_probs[empty].argmax(axis=1)] = True
            covered = pred_sets[np.arange(len(va_idx)), gts[va_idx]]
            conformal_results[alpha]["covered"].extend(covered.tolist())
            conformal_results[alpha]["set_sizes"].extend(pred_sets.sum(axis=1).tolist())

    preds = oof_cal_probs.argmax(axis=1)
    confs = oof_cal_probs.max(axis=1)
    wrong = preds != gts

    # Selective prediction curve (abstain on lowest-confidence x%)
    order = np.argsort(-confs)
    selective = {}
    for cov in (1.0, 0.90, 0.85, 0.80, 0.70):
        k = int(round(cov * len(gts)))
        idx = order[:k]
        selective[f"cov_{int(cov*100)}"] = {
            "n_kept": k,
            "accuracy": float((preds[idx] == gts[idx]).mean()),
            "min_conf_threshold": float(confs[idx[-1]]),
        }

    # Margin-based selective prediction (top1 - top2)
    sorted_p = np.sort(oof_cal_probs, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]
    order_m = np.argsort(-margins)
    selective_margin = {}
    for cov in (1.0, 0.90, 0.85, 0.80, 0.70):
        k = int(round(cov * len(gts)))
        idx = order_m[:k]
        selective_margin[f"cov_{int(cov*100)}"] = {
            "n_kept": k,
            "accuracy": float((preds[idx] == gts[idx]).mean()),
            "min_margin_threshold": float(margins[idx[-1]]),
        }

    out = {
        "oof_mean_temperature": float(np.mean(temps)),
        "oof_std_temperature": float(np.std(temps)),
        "ece_raw": compute_ece(softmax_np(logits, 1.0), gts),
        "ece_calibrated_oof": compute_ece(oof_cal_probs, gts),
        "nll_raw": nll_from_logits(logits, gts, 1.0),
        "nll_calibrated_oof": float(-np.log(np.clip(oof_cal_probs[np.arange(len(gts)), gts], 1e-12, 1.0)).mean()),
        "raw_err_conf_ge_80_pct": float((softmax_np(logits, 1.0).max(1)[wrong] >= 0.80).mean()),
        "cal_err_conf_ge_80_pct": float((confs[wrong] >= 0.80).mean()),
        "conformal_90": {
            "target_coverage": 0.90,
            "empirical_coverage": float(np.mean(conformal_results[0.10]["covered"])),
            "avg_set_size": float(np.mean(conformal_results[0.10]["set_sizes"])),
            "singleton_rate": float(np.mean(np.array(conformal_results[0.10]["set_sizes"]) == 1)),
        },
        "conformal_95": {
            "target_coverage": 0.95,
            "empirical_coverage": float(np.mean(conformal_results[0.05]["covered"])),
            "avg_set_size": float(np.mean(conformal_results[0.05]["set_sizes"])),
            "singleton_rate": float(np.mean(np.array(conformal_results[0.05]["set_sizes"]) == 1)),
        },
        "selective_by_confidence": selective,
        "selective_by_margin": selective_margin,
    }
    return out, oof_cal_probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch:", torch.__version__, "| timm:", timm.__version__, "| device:", device)

    ckpt_path = find_checkpoint()
    test_root = find_plantdoc_root()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    model_name = ckpt.get("model_name", "vit_small_patch16_224.augreg_in21k_ft_in1k")
    cls2idx = {c: i for i, c in enumerate(classes)}

    # Load plan-doc images
    rows = []
    for folder in sorted(os.listdir(test_root)):
        fdir = os.path.join(test_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None or mapped not in cls2idx:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                rows.append((os.path.join(fdir, fn), folder, mapped))
    test_df = pd.DataFrame(rows, columns=["path", "folder", "label"])
    gts = np.array([cls2idx[l] for l in test_df.label])
    print(f"Loaded {len(test_df)} plan-doc test images across {len(classes)} classes.")

    model = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    # Generate all 16 deterministic views per image in one clean dataset pass!
    # Views:
    #   0: Resize(255) -> CenterCrop(224)                    [Original baseline]
    #   1: HFlip of view 0                                   [+HFlip -> TTA-2]
    #   2: Resize(224) -> CenterCrop(224)                    [Wider framing]
    #   3: HFlip of view 2
    #   4: Resize(288) -> CenterCrop(224)                    [Tighter zoom]
    #   5: HFlip of view 4
    #   6: Resize((224,224)) squash full leaf                [Full aspect]
    #   7: HFlip of view 6
    #   8..12: Resize(256) -> FiveCrop(224) (TL,TR,BL,BR,C)  [5-crop]
    #  13..17: HFlip of FiveCrop                             [10-crop]
    # Total = 18 views per image!
    r255 = T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.CenterCrop(IMG_SIZE)])
    r224 = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE)])
    r288 = T.Compose([T.Resize(288), T.CenterCrop(IMG_SIZE)])
    rsquash = T.Resize((IMG_SIZE, IMG_SIZE))
    r256_five = T.Compose([T.Resize(256), T.FiveCrop(IMG_SIZE)])

    class MultiViewDataset(Dataset):
        def __init__(self, df):
            self.paths = df.path.tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            img_f = T.functional.hflip(img)
            views = [
                r255(img), r255(img_f),
                r224(img), r224(img_f),
                r288(img), r288(img_f),
                rsquash(img), rsquash(img_f),
            ]
            views.extend(list(r256_five(img)))
            views.extend(list(r256_five(img_f)))
            tensors = torch.stack([to_norm(v) for v in views], dim=0)  # (18, 3, 224, 224)
            return tensors

    dl = DataLoader(MultiViewDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    all_logits = []
    t0 = time.time()
    with torch.no_grad():
        for x in dl:
            # x: (B, V, 3, H, W)
            b, v, c, h, w = x.shape
            x_flat = x.view(b * v, c, h, w).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x_flat)
            all_logits.append(out.float().view(b, v, -1).cpu().numpy())
    view_logits = np.concatenate(all_logits, axis=0)  # (743, 18, 9)
    print(f"Computed 18-view logits for {len(test_df)} images in {time.time() - t0:.1f}s.")

    # Evaluate principled TTA subsets (average logits = geometric mean of probs, and average probs)
    strategies = {
        "Baseline_1view":       view_logits[:, [0], :].mean(axis=1),
        "TTA2_HFlip":           view_logits[:, [0, 1], :].mean(axis=1),
        "TTA6_MultiScale":      view_logits[:, [0, 1, 2, 3, 4, 5], :].mean(axis=1),
        "TTA8_MS_FullSquash":   view_logits[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(axis=1),
        "TTA10_FiveCrop_HFlip": view_logits[:, list(range(8, 18)), :].mean(axis=1),
        "TTA12_FiveCrop_Full":  view_logits[:, [6, 7] + list(range(8, 18)), :].mean(axis=1),
        "TTA18_AllViews_Logit": view_logits.mean(axis=1),
    }
    # Also test probability-averaging vs logit-averaging on 18 views
    view_probs = np.exp(view_logits - view_logits.max(axis=2, keepdims=True))
    view_probs /= view_probs.sum(axis=2, keepdims=True)
    # Convert mean probs back to log-probs for uniform evaluation
    strategies["TTA18_AllViews_Prob"] = np.log(np.clip(view_probs.mean(axis=1), 1e-12, 1.0))

    print("\n================ STAGE 1: TTA COMPARISON ON PLAN-DOC (n=743) ================")
    tta_results = []
    for name, logits in strategies.items():
        tta_results.append(evaluate_logits(name, logits, gts, classes))

    best_tta = max(tta_results, key=lambda r: (r["top1_acc"], r["weighted_f1"]))
    best_name = best_tta["strategy"]
    print(f"\nBest Stage 1 TTA strategy: {best_name} (Top-1={best_tta['top1_acc']*100:.2f}%, wF1={best_tta['weighted_f1']:.4f})")

    # Run strict 5-fold OOF calibration & conformal audit on BOTH Baseline_1view and Best TTA
    print("\n================ STAGE 1: 5-FOLD OOF CALIBRATION & CONFORMAL AUDIT ================")
    cal_baseline, _ = oof_calibration_and_conformal(strategies["Baseline_1view"], gts)
    cal_best, oof_best_probs = oof_calibration_and_conformal(strategies[best_name], gts)
    print("Baseline OOF Calibration:", json.dumps(cal_baseline, indent=2))
    print(f"{best_name} OOF Calibration:", json.dumps(cal_best, indent=2))

    # Run Stage 2 training dataset forensics
    train_root, hits = find_train_root("/kaggle/input", ckpt_classes=classes)
    train_forensics = inspect_train_dataset(train_root if hits >= 2 else None)

    summary = {
        "stage": "stage1_tta_calibration",
        "num_test_images": int(len(gts)),
        "tta_comparison": tta_results,
        "best_tta_strategy": best_name,
        "calibration_baseline_oof": cal_baseline,
        "calibration_best_tta_oof": cal_best,
        "train_dataset_forensics": train_forensics,
    }
    with open(os.path.join(OUT_DIR, "stage1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Save best TTA logits (reusable later for ensembling!)
    np.save(os.path.join(OUT_DIR, "stage1_vit_s16_best_tta_logits.npy"), strategies[best_name])
    np.save(os.path.join(OUT_DIR, "stage1_vit_s16_baseline_logits.npy"), strategies["Baseline_1view"])
    print("\nSaved stage1_summary.json and logits to", OUT_DIR)


if __name__ == "__main__":
    main()
