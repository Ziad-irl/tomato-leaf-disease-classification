"""Stage 4a: Leak-Free Multi-Domain Field Adaptation — ConvNeXt-Small (384x384, 49.5M params).

Controlled comparison against Stage 3 (same ConvNeXt-Small IN22k backbone):
  1. Adds real-world field images from PlantWild (8 tomato classes) + Tomato-Village/train
     (Early_blight, Late_blight, Healthy), STRICTLY deduplicated against ALL 743 held-out
     plan-doc images using MD5 + original & HFlip dHash (>12), aHash (>10), and pHash (>12).
  2. Uses native 384x384 resolution (96x96 fine feature map after 4x4 stem).
  3. Domain-balanced sampling per epoch (18,000 lab + 6,000 class-balanced field = 24,000/ep)
     over 10 epochs so field imagery isn't drowned out AND isn't over-memorized.
  4. Zero-leakage checkpoint selection via combined held-out validation loss:
     0.70 * val_field_loss (15% held-out PlantWild) + 0.30 * val_lab_loss (held-out lab).
     NEVER peeks at plan-doc or Tomato-Village/test during training or model selection!
  5. Evaluates on THREE independent benchmarks at the end:
     (a) plan-doc (n=743, primary held-out field test set — 1-view, TTA6, TTA8, TTA18 + OOF Cal/Conformal)
     (b) Tomato-Village/test (independent Rajasthan, India field benchmark on overlapping classes)
     (c) Tomato-Village UNSEEN diseases (Leaf_miner, Spotted_Wilt_Virus, nutrient deficiencies)
         for OOD / hallucination resistance auditing (AUROC via MSP & Energy score).
"""

import collections
import copy
import hashlib
import json
import math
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.fft import dctn
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------- CONFIG -----------------------------
MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
IMG_SIZE = 384
BATCH_PER_GPU = 24      # 48 global batch size on T4x2 (safe in 16GB VRAM at 384px)
EPOCHS = 10
WARMUP_EPOCHS = 1
LR = 1.0e-4
WEIGHT_DECAY = 0.05
DROP_PATH = 0.25
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.999
LAB_SAMPLES_PER_EPOCH = 18000     # 2,000 per class (9 classes)
FIELD_SAMPLES_PER_EPOCH = 6000    # 750 per class (8 field classes) -> 25% field share
NUM_WORKERS = 4
SEED = 42
OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Strict perceptual deduplication thresholds against ALL 743 plan-doc images (orig & HFlip)
DHASH_MIN_DIST = 13   # require Hamming > 12
AHASH_MIN_DIST = 11   # require Hamming > 10
PHASH_MIN_DIST = 13   # require DCT pHash Hamming > 12

CLASSES_ORDER = [
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "mosaic_virus",
    "septoria_spot",
    "spider_mites",
    "yellow_leaf_curl",
]

PLANDOC_FOLDER_TO_CLASS = {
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

PLANTWILD_TOMATO_MAP = {
    "tomato bacterial leaf spot": "bacterial_spot",
    "tomato early blight": "early_blight",
    "tomato late blight": "late_blight",
    "tomato leaf": "healthy",
    "tomato leaf mold": "leaf_mold",
    "tomato mosaic virus": "mosaic_virus",
    "tomato septoria leaf spot": "septoria_spot",
    "tomato yellow leaf curl virus": "yellow_leaf_curl",
}

TOMATOVILLAGE_IN_MAP = {
    "early_blight": "early_blight",
    "late_blight": "late_blight",
    "healthy": "healthy",
}

POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def find_dir_bounded(root, expected_subdirs, max_depth=6, exclude_substr=None):
    expected = {s.lower() for s in expected_subdirs}
    best_dp, best_hits = None, 0

    def _walk(cur, depth):
        nonlocal best_dp, best_hits
        if depth > max_depth:
            return
        if exclude_substr and exclude_substr.lower() in cur.lower():
            return
        try:
            entries = [e for e in os.scandir(cur) if e.is_dir()]
        except Exception:
            return
        names = [e.name.strip().lower() for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= min(len(expected), 3):
            return
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    return best_dp, best_hits


def compute_hashes(path):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with Image.open(path) as raw:
        img = raw.convert("L")

        def _dhash(im):
            a = np.asarray(im.resize((9, 8), Image.BILINEAR), dtype=np.int16)
            bits = (a[:, 1:] > a[:, :-1]).flatten()
            v = 0
            for b in bits:
                v = (v << 1) | int(b)
            return v

        def _ahash(im):
            a = np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float32)
            bits = (a >= a.mean()).flatten()
            v = 0
            for b in bits:
                v = (v << 1) | int(b)
            return v

        def _phash(im):
            a = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32)
            dct = dctn(a, type=2, norm="ortho")[:8, :8]
            low = dct.flatten()
            med = np.median(low[1:])  # exclude DC term
            bits = low > med
            v = 0
            for b in bits:
                v = (v << 1) | int(b)
            return v

        im_f = img.transpose(Image.FLIP_LEFT_RIGHT)
        return md5, _dhash(img), _dhash(im_f), _ahash(img), _ahash(im_f), _phash(img), _phash(im_f)


def min_hamming(h, ref_arr):
    x = np.bitwise_xor(ref_arr, np.uint64(h))
    b = x.view(np.uint8).reshape(-1, 8)
    return int(POPCNT[b].sum(axis=1).min())


def scan_lab_dataset(train_root, classes):
    cls2idx = {c: i for i, c in enumerate(classes)}
    rows = []
    for c in classes:
        cdir = os.path.join(train_root, c)
        if not os.path.isdir(cdir):
            continue
        for entry in os.scandir(cdir):
            if not entry.is_file():
                continue
            ext = os.path.splitext(entry.name)[1].lower()
            if ext not in IMG_EXT:
                continue
            src = "v64" if "_v64_" in entry.name else ("aug" if "_aug_" in entry.name else "other")
            rows.append((entry.path, cls2idx[c], c, src, f"{c}_{src}", "lab"))
    return pd.DataFrame(rows, columns=["path", "label", "class_name", "src", "strat_key", "domain"])


def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m


class PathDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.labels[idx])


class BalancedMultiDomainDataset(Dataset):
    """Samples an exact class-balanced mix of Lab + Field images each epoch."""

    def __init__(self, lab_df, field_df, lab_tf, field_tf, lab_n, field_n, n_classes=9, seed=42):
        self.lab_tf = lab_tf
        self.field_tf = field_tf
        self.lab_n = lab_n
        self.field_n = field_n
        self.n_classes = n_classes
        self.seed = seed

        # Group lab paths by class & prioritize _v64_ originals 2:1 over _aug_
        self.lab_by_cls_v64 = {c: lab_df[(lab_df.label == c) & (lab_df.src == "v64")].path.tolist() for c in range(n_classes)}
        self.lab_by_cls_aug = {c: lab_df[(lab_df.label == c) & (lab_df.src != "v64")].path.tolist() for c in range(n_classes)}
        self.field_by_cls = {}
        for c in range(n_classes):
            sub = field_df[field_df.label == c].path.tolist()
            if sub:
                self.field_by_cls[c] = sub
        self.field_classes = sorted(self.field_by_cls.keys())
        self.samples = []
        self.resample(epoch=0)

    def resample(self, epoch):
        rng = random.Random(self.seed + epoch * 1009)
        items = []

        # 1. Lab slice: equal per class, 65% _v64_ originals + 35% _aug_
        per_cls_lab = self.lab_n // self.n_classes
        for c in range(self.n_classes):
            v64 = self.lab_by_cls_v64[c]
            aug = self.lab_by_cls_aug[c]
            n_v64 = min(int(per_cls_lab * 0.65), len(v64))
            n_aug = per_cls_lab - n_v64
            chosen_v64 = rng.sample(v64, n_v64) if len(v64) >= n_v64 else rng.choices(v64, k=n_v64)
            chosen_aug = rng.sample(aug, n_aug) if len(aug) >= n_aug else rng.choices(aug, k=n_aug)
            for p in chosen_v64 + chosen_aug:
                items.append((p, c, "lab"))

        # 2. Field slice: strictly equal per available field class (8 classes)
        per_cls_field = self.field_n // len(self.field_classes)
        for c in self.field_classes:
            pool = self.field_by_cls[c]
            # Repeat full shuffled cycles so every field image gets equal exposure
            chosen = []
            while len(chosen) < per_cls_field:
                shuffled = list(pool)
                rng.shuffle(shuffled)
                chosen.extend(shuffled)
            for p in chosen[:per_cls_field]:
                items.append((p, c, "field"))

        rng.shuffle(items)
        self.samples = items

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, dom = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        tf = self.field_tf if dom == "field" else self.lab_tf
        return tf(img), int(label)


def softmax_np(logits, temp=1.0):
    z = logits / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def compute_ece(probs, gts, n_bins=15):
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == gts).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if m.any():
            ece += m.mean() * abs(accs[m].mean() - confs[m].mean())
    return float(ece)


def evaluate_logits(name, logits, gts, classes):
    probs = softmax_np(logits, 1.0)
    preds = probs.argmax(axis=1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    top1_acc = float(accuracy_score(gts, preds))
    top2_acc = float(np.mean([gts[i] in top2[i] for i in range(len(gts))]))
    wf1 = float(f1_score(gts, preds, average="weighted", zero_division=0))
    mf1_9 = float(f1_score(gts, preds, average="macro", zero_division=0))
    rep = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    mf1_8 = float(np.mean([rep[c]["f1-score"] for c in classes if c != "spider_mites"]))
    ece = compute_ece(probs, gts)
    nll = float(-np.log(np.clip(probs[np.arange(len(gts)), gts], 1e-12, 1.0)).mean())
    wrong = preds != gts
    hi_err = float((probs.max(1)[wrong] >= 0.80).mean()) if wrong.any() else 0.0
    print(
        f"[{name:20s}] Top1={top1_acc*100:6.2f}% | Top2={top2_acc*100:6.2f}% | "
        f"W-F1={wf1:.4f} | 8cls-MF1={mf1_8:.4f} | BactR={rep['bacterial_spot']['recall']*100:5.1f}% | "
        f"YLCVR={rep['yellow_leaf_curl']['recall']*100:5.1f}% | MoldR={rep['leaf_mold']['recall']*100:5.1f}% | "
        f"ECE={ece:.4f} | NLL={nll:.4f} | Err>=0.8={hi_err*100:4.1f}%"
    )
    return {
        "strategy": name,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "weighted_f1": wf1,
        "macro_f1_9": mf1_9,
        "macro_f1_8": mf1_8,
        "bacterial_spot_recall": rep["bacterial_spot"]["recall"],
        "yellow_leaf_curl_recall": rep["yellow_leaf_curl"]["recall"],
        "leaf_mold_recall": rep["leaf_mold"]["recall"],
        "ece_raw": ece,
        "nll_raw": nll,
        "err_conf_ge_80_pct": hi_err,
        "classification_report": rep,
    }


def oof_calibration(logits, gts):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(logits)
    temps, cov90, sz90 = [], [], []
    for cal, va in skf.split(logits, gts):
        res = minimize_scalar(
            lambda t: float(-np.log(np.clip(softmax_np(logits[cal], t)[np.arange(len(cal)), gts[cal]], 1e-12, 1.0)).mean()),
            bounds=(0.25, 5.0),
            method="bounded",
        )
        t = float(res.x)
        temps.append(t)
        cal_p = softmax_np(logits[cal], t)
        va_p = softmax_np(logits[va], t)
        oof_probs[va] = va_p
        cal_s = 1.0 - cal_p[np.arange(len(cal)), gts[cal]]
        q_lvl = min(1.0, np.ceil((len(cal_s) + 1) * 0.90) / len(cal_s))
        q_hat = float(np.quantile(cal_s, q_lvl, method="higher"))
        psets = (1.0 - va_p) <= q_hat
        empty = psets.sum(1) == 0
        if empty.any():
            psets[empty, va_p[empty].argmax(1)] = True
        cov90.extend(psets[np.arange(len(va)), gts[va]].tolist())
        sz90.extend(psets.sum(1).tolist())
    wrong = oof_probs.argmax(1) != gts
    return {
        "oof_mean_temperature": float(np.mean(temps)),
        "ece_raw": compute_ece(softmax_np(logits, 1.0), gts),
        "ece_calibrated_oof": compute_ece(oof_probs, gts),
        "cal_err_conf_ge_80_pct": float((oof_probs.max(1)[wrong] >= 0.80).mean()) if wrong.any() else 0.0,
        "conformal_90_coverage": float(np.mean(cov90)),
        "conformal_90_avg_set_size": float(np.mean(sz90)),
        "conformal_90_singleton_rate": float(np.mean(np.array(sz90) == 1)),
    }


@torch.no_grad()
def evaluate_val(model, dl, criterion, device):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = criterion(out, y)
        tot_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return tot_loss / max(1, n), correct / max(1, n)


@torch.no_grad()
def infer_single_view(model, paths, tf, device, bs=48):
    dl = DataLoader(PathDataset(paths, [0] * len(paths), tf), batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    outs = []
    model.eval()
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
        outs.append(out.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    seed_everything(SEED)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    bs = BATCH_PER_GPU * max(1, n_gpu)
    print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]} | global BS={bs}")

    classes = list(CLASSES_ORDER)
    cls2idx = {c: i for i, c in enumerate(classes)}

    # 1. Locate datasets (bounded search, zero slow walks on 160k folder)
    lab_root, _ = find_dir_bounded("/kaggle/input", CLASSES_ORDER, max_depth=5)
    plandoc_root, _ = find_dir_bounded("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    pw_root, _ = find_dir_bounded("/kaggle/input", PLANTWILD_TOMATO_MAP.keys(), max_depth=6)

    print(f"Located roots in {time.time() - t_start:.1f}s:")
    print(f"  LAB (PlantVillage) : {lab_root}")
    print(f"  TEST (plan-doc)    : {plandoc_root}")
    print(f"  FIELD (PlantWild)  : {pw_root}")

    # 2. Index ALL 743 held-out plan-doc images for STRICT deduplication
    test_rows = []
    pd_md5s, pd_dh, pd_ah, pd_ph = set(), [], [], []
    pd_basenames = set()
    for folder in sorted(os.listdir(plandoc_root)):
        fdir = os.path.join(plandoc_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = PLANDOC_FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None or mapped not in cls2idx:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            p = os.path.join(fdir, fn)
            test_rows.append((p, folder, mapped))
            pd_basenames.add(fn.lower())
            md5, dh, dhf, ah, ahf, ph, phf = compute_hashes(p)
            pd_md5s.add(md5)
            pd_dh.extend([dh, dhf])
            pd_ah.extend([ah, ahf])
            pd_ph.extend([ph, phf])
    test_df = pd.DataFrame(test_rows, columns=["path", "folder", "label"])
    gts = np.array([cls2idx[l] for l in test_df.label])
    pd_dh_arr = np.array(pd_dh, dtype=np.uint64)
    pd_ah_arr = np.array(pd_ah, dtype=np.uint64)
    pd_ph_arr = np.array(pd_ph, dtype=np.uint64)
    print(f"Indexed {len(test_df)} plan-doc test images for strict deduplication ({time.time() - t_start:.1f}s)")

    def is_clean_vs_plandoc(path):
        try:
            md5, dh, dhf, ah, ahf, ph, phf = compute_hashes(path)
        except Exception:
            return False, "corrupt"
        if md5 in pd_md5s:
            return False, "md5"
        if min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr)) < DHASH_MIN_DIST:
            return False, "dhash"
        if min(min_hamming(ah, pd_ah_arr), min_hamming(ahf, pd_ah_arr)) < AHASH_MIN_DIST:
            return False, "ahash"
        if min(min_hamming(ph, pd_ph_arr), min_hamming(phf, pd_ph_arr)) < PHASH_MIN_DIST:
            return False, "phash"
        return True, "clean"

    # 3. Filter PlantWild (strictly zero leakage against plan-doc)
    pw_clean_rows = []
    pw_audit = {}
    for folder in sorted(os.listdir(pw_root)):
        cls = PLANTWILD_TOMATO_MAP.get(folder.strip().lower())
        if cls is None:
            continue
        fdir = os.path.join(pw_root, folder)
        kept, dropped = 0, collections.Counter()
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            p = os.path.join(fdir, fn)
            ok, reason = is_clean_vs_plandoc(p)
            if ok:
                pw_clean_rows.append((p, cls2idx[cls], cls, "plantwild", cls, "field"))
                kept += 1
            else:
                dropped[reason] += 1
        pw_audit[cls] = {"kept_clean": kept, "dropped": dict(dropped)}
        print(f"  PlantWild [{cls:18s}]: kept={kept:3d}, dropped={dict(dropped)}")

    pw_df = pd.DataFrame(pw_clean_rows, columns=["path", "label", "class_name", "src", "strat_key", "domain"])
    # Split PlantWild strictly 85% train / 15% field-val (stratified by class!)
    pw_train_df, pw_val_df = train_test_split(pw_df, test_size=0.15, stratify=pw_df.label, random_state=SEED)
    pw_train_df = pw_train_df.reset_index(drop=True)
    pw_val_df = pw_val_df.reset_index(drop=True)
    print(f"PlantWild clean split: train={len(pw_train_df)}, val_field={len(pw_val_df)}")

    # 4. Add Tomato-Village Variant-a train+val (ONLY overlapping classes; keep test & unseen classes held out!)
    tv_train_rows = []
    tv_test_in_rows = []
    tv_test_ood_rows = []
    # Find Variant-a parent directory reliably
    tv_base = None
    for dirpath, dirnames, _ in os.walk("/kaggle/input"):
        if "balanced-classifier" in dirpath.lower() or "plantwild" in dirpath.lower():
            dirnames[:] = []
            continue
        if "variant-a" in os.path.basename(dirpath).lower():
            tv_base = dirpath
            break
    print(f"Located Tomato-Village Variant-a base: {tv_base}")

    if tv_base and os.path.isdir(tv_base):
        for split in ("train", "val", "test"):
            sdir = os.path.join(tv_base, split)
            if not os.path.isdir(sdir):
                continue
            for folder in sorted(os.listdir(sdir)):
                fdir = os.path.join(sdir, folder)
                if not os.path.isdir(fdir):
                    continue
                low = folder.strip().lower()
                mapped = TOMATOVILLAGE_IN_MAP.get(low)
                files = sorted([os.path.join(fdir, fn) for fn in os.listdir(fdir) if os.path.splitext(fn)[1].lower() in IMG_EXT])
                if split in ("train", "val") and mapped is not None:
                    # Strictly deduplicate vs plan-doc too!
                    kept_tv = 0
                    for p in files:
                        ok, _ = is_clean_vs_plandoc(p)
                        if ok:
                            tv_train_rows.append((p, cls2idx[mapped], mapped, f"tv_{split}", mapped, "field"))
                            kept_tv += 1
                    print(f"  Tomato-Village [{split}/{folder} -> {mapped}]: kept={kept_tv}/{len(files)}")
                elif split == "test":
                    if mapped is not None:
                        for p in files:
                            tv_test_in_rows.append((p, cls2idx[mapped], mapped, folder))
                    else:
                        for p in files:
                            tv_test_ood_rows.append((p, folder))

    tv_train_df = pd.DataFrame(tv_train_rows, columns=["path", "label", "class_name", "src", "strat_key", "domain"])
    field_train_df = pd.concat([pw_train_df, tv_train_df], ignore_index=True)
    print(f"Total clean field train pool: {len(field_train_df)} (PlantWild={len(pw_train_df)} + TV_trainval={len(tv_train_df)})")
    print(f"Held-out Tomato-Village test: in-dist={len(tv_test_in_rows)}, OOD unseen diseases={len(tv_test_ood_rows)}")

    # 5. Scan Lab dataset (balanced-classifier-plantdoc) & stratified split
    lab_all_df = scan_lab_dataset(lab_root, classes)
    lab_train_df, lab_val_full = train_test_split(lab_all_df, test_size=0.15, stratify=lab_all_df.strat_key, random_state=SEED)
    lab_train_df = lab_train_df.reset_index(drop=True)
    lab_val_df = lab_val_full.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 400), random_state=SEED)).reset_index(drop=True)
    print(f"Lab split: train={len(lab_train_df):,}, val_lab={len(lab_val_df):,} | total setup {time.time() - t_start:.1f}s")

    # 6. Model & Pathology-Safe Transforms
    base_model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=len(classes),
        drop_path_rate=DROP_PATH,
    )
    cfg = timm.data.resolve_data_config({}, model=base_model)
    mean, std = cfg["mean"], cfg["std"]
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model: {MODEL_NAME} | img_size={IMG_SIZE} | params={n_params:,} ({n_params/1e6:.2f}M)")

    lab_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.50, 1.0)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.25),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.025),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.15, scale=(0.02, 0.12), value="random"),
    ])
    field_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.20),
        T.RandomRotation(25),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.025),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.15, scale=(0.02, 0.10), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_ds = BalancedMultiDomainDataset(
        lab_train_df, field_train_df, lab_tf, field_tf,
        lab_n=LAB_SAMPLES_PER_EPOCH, field_n=FIELD_SAMPLES_PER_EPOCH,
        n_classes=len(classes), seed=SEED,
    )
    val_lab_dl = DataLoader(PathDataset(lab_val_df.path, lab_val_df.label, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    val_fld_dl = DataLoader(PathDataset(pw_val_df.path, pw_val_df.label, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    base_model = base_model.to(device)
    model = nn.DataParallel(base_model) if n_gpu > 1 else base_model
    model_ema = ModelEmaV2(unwrap(model), decay=EMA_DECAY, device=device)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_ep = len(train_ds) // bs
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = WARMUP_EPOCHS * steps_per_ep

    def lr_lambda(s):
        if s < warmup_steps:
            return (s + 1) / max(1, warmup_steps)
        prog = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_score = float("inf")
    best_state = None
    best_tag = ""

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        train_ds.resample(epoch=ep)
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(unwrap(model).parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            model_ema.update(unwrap(model))
            tot_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)

        v_lab_l, v_lab_a = evaluate_val(model, val_lab_dl, criterion, device)
        v_fld_l, v_fld_a = evaluate_val(model, val_fld_dl, criterion, device)
        comb_raw = 0.70 * v_fld_l + 0.30 * v_lab_l

        ema_eval = nn.DataParallel(model_ema.module) if n_gpu > 1 else model_ema.module
        e_lab_l, e_lab_a = evaluate_val(ema_eval, val_lab_dl, criterion, device)
        e_fld_l, e_fld_a = evaluate_val(ema_eval, val_fld_dl, criterion, device)
        comb_ema = 0.70 * e_fld_l + 0.30 * e_lab_l

        saved = ""
        if comb_ema < best_score:
            best_score, best_state, best_tag = comb_ema, copy.deepcopy(model_ema.module.state_dict()), f"ep{ep}_ema"
            saved = " * saved (EMA)"
        if comb_raw < best_score:
            best_score, best_state, best_tag = comb_raw, copy.deepcopy(unwrap(model).state_dict()), f"ep{ep}_raw"
            saved = " * saved (RAW)"

        history.append({
            "epoch": ep,
            "train_loss": tot_loss / n,
            "train_acc": correct / n,
            "val_lab_loss": v_lab_l,
            "val_lab_acc": v_lab_a,
            "val_field_loss": v_fld_l,
            "val_field_acc": v_fld_a,
            "ema_field_loss": e_fld_l,
            "ema_field_acc": e_fld_a,
            "comb_raw": comb_raw,
            "comb_ema": comb_ema,
            "sec": round(time.time() - t0, 1),
        })
        print(
            f"Ep {ep:2d}/{EPOCHS} | tr={correct/n*100:5.2f}% | "
            f"lab={v_lab_a*100:5.2f}% | field={v_fld_a*100:5.2f}% (L={v_fld_l:.4f}) | "
            f"ema_field={e_fld_a*100:5.2f}% (L={e_fld_l:.4f}) | {time.time()-t0:.0f}s{saved}"
        )

    ckpt_out = os.path.join(OUT_DIR, "best_stage4a_convnext_s_384.pth")
    torch.save({
        "model": best_state,
        "classes": classes,
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "best_tag": best_tag,
        "best_val_score": best_score,
        "n_params": n_params,
    }, ckpt_out)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "stage4a_history.csv"), index=False)
    print(f"\nSaved best checkpoint ({best_tag}, comb_val={best_score:.4f}) to {ckpt_out}")

    # -------- BENCHMARK 1: HELD-OUT PLAN-DOC (n=743, ZERO LEAKAGE) --------
    print("\n================ STAGE 4a: HELD-OUT PLAN-DOC EVALUATION (n=743) ================")
    eval_model = unwrap(model)
    eval_model.load_state_dict(best_state)
    eval_model = nn.DataParallel(eval_model) if n_gpu > 1 else eval_model
    eval_model.eval()

    to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    r_base = T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.CenterCrop(IMG_SIZE)])
    r_wide = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE)])
    r_zoom = T.Compose([T.Resize(int(IMG_SIZE * 1.28)), T.CenterCrop(IMG_SIZE)])
    r_full = T.Resize((IMG_SIZE, IMG_SIZE))
    r_five = T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.FiveCrop(IMG_SIZE)])

    class MultiViewTestDS(Dataset):
        def __init__(self, df):
            self.paths = df.path.tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            with Image.open(self.paths[idx]) as raw:
                img = raw.convert("RGB")
            img_f = T.functional.hflip(img)
            views = [
                r_base(img), r_base(img_f),
                r_wide(img), r_wide(img_f),
                r_zoom(img), r_zoom(img_f),
                r_full(img), r_full(img_f),
            ]
            views.extend(list(r_five(img)))
            views.extend(list(r_five(img_f)))
            return torch.stack([to_norm(v) for v in views], dim=0)

    test_dl = DataLoader(MultiViewTestDS(test_df), batch_size=8, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    all_logits = []
    with torch.no_grad():
        for x in test_dl:
            b, v, c, h, w = x.shape
            x_flat = x.view(b * v, c, h, w).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = eval_model(x_flat)
            all_logits.append(out.float().view(b, v, -1).cpu().numpy())
    view_logits = np.concatenate(all_logits, axis=0)

    strategies = {
        "Stage4a_1view":       view_logits[:, [0], :].mean(axis=1),
        "Stage4a_TTA2_HFlip":  view_logits[:, [0, 1], :].mean(axis=1),
        "Stage4a_TTA6_MS":     view_logits[:, [0, 1, 2, 3, 4, 5], :].mean(axis=1),
        "Stage4a_TTA8_MSFull": view_logits[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(axis=1),
        "Stage4a_TTA12_5Crop": view_logits[:, [6, 7] + list(range(8, 18)), :].mean(axis=1),
        "Stage4a_TTA18_Logit": view_logits.mean(axis=1),
    }

    eval_list = [evaluate_logits(sname, sl, gts, classes) for sname, sl in strategies.items()]

    np.save(os.path.join(OUT_DIR, "stage4a_convnext384_1view_logits.npy"), strategies["Stage4a_1view"])
    np.save(os.path.join(OUT_DIR, "stage4a_convnext384_tta6_logits.npy"), strategies["Stage4a_TTA6_MS"])
    np.save(os.path.join(OUT_DIR, "stage4a_convnext384_tta18_logits.npy"), strategies["Stage4a_TTA18_Logit"])

    main_logits = strategies["Stage4a_TTA6_MS"]
    probs = softmax_np(main_logits, 1.0)
    top2_i = np.argsort(-probs, axis=1)[:, :2]
    preds = top2_i[:, 0]
    confs = probs[np.arange(len(gts)), preds]
    top2_p = probs[np.arange(len(gts)), top2_i[:, 1]]

    rep_str = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0)
    print("\n--- Stage 4a (ConvNeXt-Small 384px Multi-Domain + TTA6) Classification Report ---")
    print(rep_str)
    with open(os.path.join(OUT_DIR, "stage4a_classification_report.txt"), "w") as f:
        f.write(rep_str)

    pd.DataFrame({
        "filename": [os.path.basename(p) for p in test_df.path],
        "folder": test_df.folder,
        "true": [classes[i] for i in gts],
        "pred": [classes[i] for i in preds],
        "correct": gts == preds,
        "confidence": np.round(confs, 4),
        "top2_pred": [classes[i] for i in top2_i[:, 1]],
        "top2_conf": np.round(top2_p, 4),
    }).to_csv(os.path.join(OUT_DIR, "stage4a_predictions.csv"), index=False)

    cm = confusion_matrix(gts, preds, labels=list(range(len(classes))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    for i in range(len(classes)):
        for j in range(len(classes)):
            cnt = cm[i, j]
            if cnt > 0:
                color = "white" if cmn[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cnt}\n({cmn[i, j]*100:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)
    acc_main = float(accuracy_score(gts, preds))
    mf1_main = float(f1_score(gts, preds, average="macro", zero_division=0))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Stage 4a ConvNeXt-S (384px Multi-Domain, TTA6) on plan-doc (n={len(gts)}, Acc={acc_main*100:.2f}%, Macro-F1={mf1_main:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage4a_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # -------- BENCHMARK 2 & 3: TOMATO-VILLAGE HELD-OUT FIELD TEST + OOD AUDIT --------
    tv_eval = {}
    if tv_test_in_rows:
        in_paths = [r[0] for r in tv_test_in_rows]
        in_gts = np.array([r[1] for r in tv_test_in_rows])
        in_logits = infer_single_view(eval_model, in_paths, val_tf, device, bs=bs)
        in_probs = softmax_np(in_logits, 1.0)
        in_preds = in_probs.argmax(1)
        tv_acc = float(accuracy_score(in_gts, in_preds))
        tv_eval["in_dist_n"] = len(in_gts)
        tv_eval["in_dist_top1_acc"] = tv_acc
        tv_eval["in_dist_per_class"] = {}
        for cname in ("early_blight", "late_blight", "healthy"):
            cid = cls2idx[cname]
            m = in_gts == cid
            if m.any():
                tv_eval["in_dist_per_class"][cname] = {"n": int(m.sum()), "recall": float((in_preds[m] == cid).mean())}
        print(f"\n[Tomato-Village Held-Out Field Test] n={len(in_gts)}, Top-1={tv_acc*100:.2f}%, per_cls={tv_eval['in_dist_per_class']}")

        if tv_test_ood_rows:
            ood_paths = [r[0] for r in tv_test_ood_rows]
            ood_logits = infer_single_view(eval_model, ood_paths, val_tf, device, bs=bs)
            ood_probs = softmax_np(ood_logits, 1.0)
            # Energy score: -logsumexp(logits) -> higher = more OOD
            id_energy = -np.log(np.exp(in_logits - in_logits.max(1, keepdims=True)).sum(1)) - in_logits.max(1)
            ood_energy = -np.log(np.exp(ood_logits - ood_logits.max(1, keepdims=True)).sum(1)) - ood_logits.max(1)
            y_ood = np.concatenate([np.zeros(len(in_logits)), np.ones(len(ood_logits))])
            msp_auroc = float(roc_auc_score(y_ood, np.concatenate([1.0 - in_probs.max(1), 1.0 - ood_probs.max(1)])))
            eng_auroc = float(roc_auc_score(y_ood, np.concatenate([id_energy, ood_energy])))
            tv_eval["ood_n"] = len(ood_logits)
            tv_eval["ood_classes"] = sorted(list({r[1] for r in tv_test_ood_rows}))
            tv_eval["ood_msp_auroc"] = msp_auroc
            tv_eval["ood_energy_auroc"] = eng_auroc
            tv_eval["ood_mean_max_conf"] = float(ood_probs.max(1).mean())
            tv_eval["id_mean_max_conf"] = float(in_probs.max(1).mean())
            print(f"[Tomato-Village OOD Unseen Diseases] n={len(ood_logits)}, MSP-AUROC={msp_auroc:.4f}, Energy-AUROC={eng_auroc:.4f}, OOD_mean_conf={ood_probs.max(1).mean():.3f} vs ID={in_probs.max(1).mean():.3f}")

    summary = {
        "stage": "stage4a_convnext_small_384_multidomain_dedup",
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "n_params": int(n_params),
        "dedup_thresholds": {"dhash_min": DHASH_MIN_DIST, "ahash_min": AHASH_MIN_DIST, "phash_min": PHASH_MIN_DIST},
        "plantwild_dedup_audit": pw_audit,
        "field_train_count": len(field_train_df),
        "field_val_count": len(pw_val_df),
        "best_tag": best_tag,
        "best_val_score": float(best_score),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "history": history,
        "eval_strategies": [{k: v for k, v in d.items() if k != "classification_report"} for d in eval_list],
        "tta6_classification_report": [d["classification_report"] for d in eval_list if d["strategy"] == "Stage4a_TTA6_MS"][0],
        "calibration_1view_oof": oof_calibration(strategies["Stage4a_1view"], gts),
        "calibration_tta6_oof": oof_calibration(main_logits, gts),
        "tomato_village_generalization_and_ood": tv_eval,
    }
    with open(os.path.join(OUT_DIR, "stage4a_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 4a finished completely in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
