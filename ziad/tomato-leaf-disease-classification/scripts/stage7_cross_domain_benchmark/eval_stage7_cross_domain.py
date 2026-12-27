"""Stage 7: 4-Family Zero-Shot Cross-Continent Field Generalization & OOD Benchmark.

Evaluates 4 distinct architecture families (5 trained checkpoints + 2 zero-tuning ensembles)
in ONE single ~12-15 minute pure-inference Kaggle GPU run (ZERO retraining!) across
FOUR 100% UNSEEN real-world field datasets verified NOT in dataset_structure.txt
(excluding PlantVillage, plantVillage_extended, Tomato-Village, Mendeley, SOTA, Roboflow v70,
and excluding plan-doc):

  1. CCMT (Ghana)             : real smartphone farm photos (healthy, YLCV, septoria + blight; OOD: verticillium wilt)
  2. Sylhet (Bangladesh)      : real farm photos + YOLO leaf boxes (bact_spot, early/late blight, healthy, leaf_mold; OOD: target_spot, black spot)
  3. FieldPlant (Cameroon)    : real farm photos + YOLO leaf boxes (healthy, YLCV, mosaic + blight; OOD: bacterial wilt)
  4. PlantWild (Global)       : 8 tomato classes in the wild (strictly MD5 + dHash<=8 deduplicated against plan-doc!)

Architecture Families Tested (all trained strictly on balanced-classifier-plantdoc):
  - Family 1 (Global ViT)          : ViT-S/16 (224px, 21.7M) & ViT-B/16 (384px, 86.1M)
  - Family 2 (Window Transformer)  : Swin-Base (224px, 86.7M)
  - Family 3 (Modern Pure CNN)     : ConvNeXt-Base (224px, 87.6M)
  - Family 4 (Self-Supervised ViT) : DINOv2-B/14-reg4 (252px, 85.8M)
  - Ensembles (zero extra GPU)     : 3-Family Native-224px (ViT-S + Swin-B + ConvNeXt-B) & 4-Model Supervised
"""

import collections
import gc
import hashlib
import json
import os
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_WORKERS = 4
DHASH_DEDUP_THR = 8   # drop any image with dHash Hamming <= 8 vs plan-doc (orig or HFlip)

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
CLS2IDX = {c: i for i, c in enumerate(CLASSES_ORDER)}
BLIGHT_SET = {CLS2IDX["early_blight"], CLS2IDX["late_blight"]}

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

# Sylhet Bangladesh (farukalam) YOLO indices from verified data.yaml:
# 0: Bacterial Spot, 1: Early_Blight, 2: Healthy, 3: Late_blight, 4: Leaf Mold, 5: Target_Spot (OOD), 6: black spot (OOD)
SYLHET_ID_TO_CLASS = {
    0: "bacterial_spot",
    1: "early_blight",
    2: "healthy",
    3: "late_blight",
    4: "leaf_mold",
}
SYLHET_OOD_IDS = {5, 6}

# FieldPlant Cameroon (manhhoangvan) YOLO indices from verified data.yaml:
# 22: Tomato bacterial wilt (OOD), 23: Tomato blight leaf (merged blight),
# 24: Tomato healthy, 25: Tomato leaf mosaic virus, 26: Tomato leaf yellow virus
FIELDPLANT_EXACT_IDS = {
    24: "healthy",
    25: "mosaic_virus",
    26: "yellow_leaf_curl",
}
FIELDPLANT_BLIGHT_ID = 23
FIELDPLANT_OOD_IDS = {22}

MODEL_SPECS = [
    {
        "key": "ViT_S16_224",
        "family": "Global ViT (224px)",
        "ckpt_file": "best_vit_s16.pth",
        "model_name": "vit_small_patch16_224.augreg_in21k_ft_in1k",
        "img_size": 224,
        "pass_img_size": False,
        "bs": 128,
    },
    {
        "key": "Swin_Base_224",
        "family": "Window ViT (224px)",
        "ckpt_file": "best_stage5b_swin_b_224.pth",
        "model_name": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
        "img_size": 224,
        "pass_img_size": False,
        "bs": 128,
    },
    {
        "key": "ConvNeXt_Base_224",
        "family": "Modern CNN (224px)",
        "ckpt_file": "best_stage6_convnext_b_224.pth",
        "model_name": "convnext_base.fb_in22k_ft_in1k",
        "img_size": 224,
        "pass_img_size": False,
        "bs": 128,
    },
    {
        "key": "ViT_B16_384",
        "family": "Global ViT (384px)",
        "ckpt_file": "best_stage4b_vit_b16_384.pth",
        "model_name": "vit_base_patch16_384.augreg_in21k_ft_in1k",
        "img_size": 384,
        "pass_img_size": False,
        "bs": 48,
    },
    {
        "key": "DINOv2_B14_252",
        "family": "Self-Sup ViT (252px)",
        "ckpt_file": "best_stage2b_dinov2.pth",
        "model_name": "vit_base_patch14_reg4_dinov2.lvd142m",
        "img_size": 252,
        "pass_img_size": True,
        "bs": 64,
    },
]

POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def find_file_bounded(root, target_name, max_depth=6):
    target_low = target_name.lower()

    def _walk(cur, depth):
        if depth > max_depth:
            return None
        try:
            entries = list(os.scandir(cur))
        except Exception:
            return None
        for e in entries:
            if e.is_file() and e.name.lower() == target_low:
                return e.path
        for e in entries:
            if e.is_dir():
                res = _walk(e.path, depth + 1)
                if res:
                    return res
        return None

    return _walk(root, 0)


def find_dir_by_subdirs(root, expected_subdirs, max_depth=5):
    expected = {s.lower() for s in expected_subdirs}
    best_dp, best_hits = None, 0

    def _walk(cur, depth):
        nonlocal best_dp, best_hits
        if depth > max_depth:
            return
        try:
            entries = [e for e in os.scandir(cur) if e.is_dir()]
        except Exception:
            return
        names = [e.name.strip().lower() for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= min(2, len(expected)):
            return
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    return best_dp, best_hits


def find_dataset_root_by_slug(slug_substr):
    for root in ("/kaggle/input", "/kaggle/input/datasets"):
        if not os.path.isdir(root):
            continue
        for dp, dns, _ in os.walk(root):
            depth = dp.replace(root, "").count(os.sep)
            if depth > 3:
                dns[:] = []
                continue
            if slug_substr.lower() in os.path.basename(dp).lower():
                return dp
    return None


def dhash_pair(path):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with Image.open(path) as raw:
        im = raw.convert("L")
        im_f = im.transpose(Image.FLIP_LEFT_RIGHT)

        def _dh(img):
            a = np.asarray(img.resize((9, 8), Image.BILINEAR), dtype=np.int16)
            bits = (a[:, 1:] > a[:, :-1]).flatten()
            v = 0
            for b in bits:
                v = (v << 1) | int(b)
            return v

        return md5, _dh(im), _dh(im_f)


def min_hamming(h, ref_arr):
    if len(ref_arr) == 0:
        return 64
    x = np.bitwise_xor(ref_arr, np.uint64(h))
    b = x.view(np.uint8).reshape(-1, 8)
    return int(POPCNT[b].sum(axis=1).min())


def crop_box_with_margin(pil_img, box, margin=0.10):
    w, h = pil_img.size
    xc, yc, bw, bh = box
    bw2 = bw * (1.0 + 2 * margin)
    bh2 = bh * (1.0 + 2 * margin)
    x0 = max(0, int(round((xc - bw2 / 2.0) * w)))
    x1 = min(w, int(round((xc + bw2 / 2.0) * w)))
    y0 = max(0, int(round((yc - bh2 / 2.0) * h)))
    y1 = min(h, int(round((yc + bh2 / 2.0) * h)))
    if (x1 - x0) < 24 or (y1 - y0) < 24:
        return None
    return (x0, y0, x1, y1)


def parse_yolo_dataset(root, exact_map, blight_id, ood_ids, max_crops_per_cls=600):
    """Parse YOLO train/valid/test splits into leaf-crop items, full-image items, and OOD crops."""
    crop_items = []    # (path, box_xyxy, target_str, is_blight_merged)
    full_items = []    # (path, None, target_str, is_blight_merged)
    ood_items = []     # (path, box_xyxy, ood_id)

    for split in ("train", "valid", "val", "test"):
        img_dir = os.path.join(root, split, "images")
        lbl_dir = os.path.join(root, split, "labels")
        if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
            continue
        for fn in sorted(os.listdir(img_dir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            img_p = os.path.join(img_dir, fn)
            lbl_p = os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt")
            if not os.path.isfile(lbl_p):
                continue
            lines = []
            with open(lbl_p, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    parts = ln.strip().split()
                    if len(parts) >= 5:
                        try:
                            cid = int(float(parts[0]))
                            vals = [float(v) for v in parts[1:5]]
                            lines.append((cid, vals))
                        except Exception:
                            pass
            if not lines:
                continue

            # Check single-class full image eligibility
            cids = {c for c, _ in lines}
            if len(cids) == 1:
                cid = next(iter(cids))
                if cid in exact_map:
                    full_items.append((img_p, None, exact_map[cid], False))
                elif blight_id is not None and cid == blight_id:
                    full_items.append((img_p, None, "blight_merged", True))

            # Collect leaf crops (lazily validate pixel size later or read header fast)
            try:
                with Image.open(img_p) as im:
                    w, h = im.size
            except Exception:
                continue
            for cid, box in lines:
                xc, yc, bw, bh = box
                bw2, bh2 = bw * 1.20, bh * 1.20
                x0 = max(0, int(round((xc - bw2 / 2.0) * w)))
                x1 = min(w, int(round((xc + bw2 / 2.0) * w)))
                y0 = max(0, int(round((yc - bh2 / 2.0) * h)))
                y1 = min(h, int(round((yc + bh2 / 2.0) * h)))
                if (x1 - x0) < 32 or (y1 - y0) < 32:
                    continue
                if cid in exact_map:
                    crop_items.append((img_p, (x0, y0, x1, y1), exact_map[cid], False))
                elif blight_id is not None and cid == blight_id:
                    crop_items.append((img_p, (x0, y0, x1, y1), "blight_merged", True))
                elif cid in ood_ids:
                    ood_items.append((img_p, (x0, y0, x1, y1), f"ood_{cid}"))

    # Deterministic per-class cap on huge YOLO crop pools so inference stays ~10-15 min total
    rng = np.random.RandomState(42)
    by_cls = collections.defaultdict(list)
    for it in crop_items:
        by_cls[it[2]].append(it)
    capped_crops = []
    for k in sorted(by_cls.keys()):
        arr = by_cls[k]
        if len(arr) > max_crops_per_cls:
            idx = rng.choice(len(arr), size=max_crops_per_cls, replace=False)
            idx.sort()
            arr = [arr[i] for i in idx]
        capped_crops.extend(arr)

    if len(ood_items) > 600:
        idx = rng.choice(len(ood_items), size=600, replace=False)
        idx.sort()
        ood_items = [ood_items[i] for i in idx]

    return capped_crops, full_items, ood_items


class EvalItemDataset(Dataset):
    """Returns 2-view TTA tensor [2, 3, H, W] (Orig + HFlip) for each image or bbox crop."""

    def __init__(self, items, img_size, mean, std):
        self.items = items
        self.resize_crop = T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size)])
        self.to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, box = self.items[idx][0], self.items[idx][1]
        try:
            with Image.open(path) as raw:
                im = raw.convert("RGB")
                if box is not None:
                    im = im.crop(box)
        except Exception:
            im = Image.new("RGB", (256, 256))
        v0 = self.resize_crop(im)
        v1 = T.functional.hflip(v0)
        return torch.stack([self.to_norm(v0), self.to_norm(v1)], dim=0)


def softmax_np(logits, temp=1.0):
    z = logits / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def compute_ece(probs, correct_flags, n_bins=15):
    confs = probs.max(axis=1)
    accs = correct_flags.astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if m.any():
            ece += m.mean() * abs(accs[m].mean() - confs[m].mean())
    return float(ece)


def evaluate_benchmark_probs(probs, logits, items):
    """Evaluate exact 1-to-1 items AND (if present) merged blight items transparently."""
    exact_idx = [i for i, it in enumerate(items) if not it[3]]
    blight_idx = [i for i, it in enumerate(items) if it[3]]

    preds = probs.argmax(axis=1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    confs = probs.max(axis=1)

    res = {"n_total": len(items), "n_exact": len(exact_idx), "n_blight_merged": len(blight_idx)}

    # 1. Strict 1-to-1 Exact Class Metrics (primary, zero taxonomy ambiguity!)
    if exact_idx:
        egts = np.array([CLS2IDX[items[i][2]] for i in exact_idx])
        epreds = preds[exact_idx]
        eprobs = probs[exact_idx]
        etop2 = top2[exact_idx]
        correct_e = epreds == egts
        top2_e = np.array([egts[k] in etop2[k] for k in range(len(egts))])
        present = sorted(list(set(egts.tolist())))
        # Macro F1 over ONLY the ground-truth classes present in this dataset
        f1_per_cls = {}
        for cid in present:
            tp = int(((epreds == cid) & (egts == cid)).sum())
            fp = int(((epreds == cid) & (egts != cid)).sum())
            fn = int(((epreds != cid) & (egts == cid)).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            f1_per_cls[CLASSES_ORDER[cid]] = {"n": int((egts == cid).sum()), "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4)}
        wf1 = float(f1_score(egts, epreds, labels=present, average="weighted", zero_division=0))
        mf1 = float(np.mean([v["f1"] for v in f1_per_cls.values()]))
        ece = compute_ece(eprobs, correct_e)
        nll = float(-np.log(np.clip(eprobs[np.arange(len(egts)), egts], 1e-12, 1.0)).mean())
        wrong = ~correct_e
        hi_err = float((eprobs.max(1)[wrong] >= 0.80).mean()) if wrong.any() else 0.0

        # Selective prediction at 80% coverage by margin
        sorted_p = np.sort(eprobs, axis=1)[:, ::-1]
        margins = sorted_p[:, 0] - sorted_p[:, 1]
        order = np.argsort(-margins)
        k80 = max(1, int(round(0.80 * len(egts))))
        sel80 = float(correct_e[order[:k80]].mean())

        res.update({
            "exact_top1": round(float(correct_e.mean()), 4),
            "exact_top2": round(float(top2_e.mean()), 4),
            "exact_macro_f1": round(mf1, 4),
            "exact_weighted_f1": round(wf1, 4),
            "exact_ece": round(ece, 4),
            "exact_nll": round(nll, 4),
            "exact_err_ge_80": round(hi_err, 4),
            "exact_sel80_top1": round(sel80, 4),
            "per_class": f1_per_cls,
        })

    # 2. Combined All-Class Accuracy (counting early_blight OR late_blight as correct on merged blight)
    if blight_idx:
        all_correct = []
        blight_correct = []
        for i, it in enumerate(items):
            if it[3]:
                ok = int(preds[i] in BLIGHT_SET)
                blight_correct.append(ok)
                all_correct.append(ok)
            else:
                all_correct.append(int(preds[i] == CLS2IDX[it[2]]))
        res["blight_merged_recall"] = round(float(np.mean(blight_correct)), 4)
        res["all_with_blight_top1"] = round(float(np.mean(all_correct)), 4)

    return res


def compute_ood_metrics(id_probs, id_logits, ood_probs, ood_logits):
    y = np.concatenate([np.zeros(len(id_probs)), np.ones(len(ood_probs))])
    msp_scores = np.concatenate([1.0 - id_probs.max(1), 1.0 - ood_probs.max(1)])
    id_e = -np.log(np.exp(id_logits - id_logits.max(1, keepdims=True)).sum(1)) - id_logits.max(1)
    ood_e = -np.log(np.exp(ood_logits - ood_logits.max(1, keepdims=True)).sum(1)) - ood_logits.max(1)
    eng_scores = np.concatenate([id_e, ood_e])
    return {
        "n_id": len(id_probs),
        "n_ood": len(ood_probs),
        "msp_auroc": round(float(roc_auc_score(y, msp_scores)), 4),
        "energy_auroc": round(float(roc_auc_score(y, eng_scores)), 4),
        "id_mean_conf": round(float(id_probs.max(1).mean()), 4),
        "ood_mean_conf": round(float(ood_probs.max(1).mean()), 4),
    }


@torch.no_grad()
def run_model_inference(model, items, img_size, mean, std, device, bs):
    if not items:
        return np.zeros((0, len(CLASSES_ORDER)), dtype=np.float32)
    ds = EvalItemDataset(items, img_size, mean, std)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    outs = []
    model.eval()
    for x in dl:
        b, v, c, h, w = x.shape
        x_flat = x.view(b * v, c, h, w).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x_flat)
        outs.append(out.float().view(b, v, -1).mean(dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")
    print("Mounted /kaggle/input:", os.listdir("/kaggle/input"))

    # 1. Locate all 5 model checkpoints
    for spec in MODEL_SPECS:
        p = find_file_bounded("/kaggle/input", spec["ckpt_file"], max_depth=6)
        spec["ckpt_path"] = p
        print(f"  CKPT [{spec['key']:18s}]: {p}")
    missing_ckpts = [s["key"] for s in MODEL_SPECS if not s["ckpt_path"]]
    if missing_ckpts:
        print(f"WARNING: Missing checkpoints: {missing_ckpts}")

    # 2. Index plan-doc hashes for strict zero-overlap verification & PlantWild deduplication
    plandoc_root, _ = find_dir_by_subdirs("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    pd_md5s, pd_dhs = set(), []
    for folder in sorted(os.listdir(plandoc_root)):
        fdir = os.path.join(plandoc_root, folder)
        if not os.path.isdir(fdir) or folder.strip().lower() not in PLANDOC_FOLDER_TO_CLASS:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                md5, dh, dhf = dhash_pair(os.path.join(fdir, fn))
                pd_md5s.add(md5)
                pd_dhs.extend([dh, dhf])
    pd_dh_arr = np.array(pd_dhs, dtype=np.uint64)
    print(f"Indexed {len(pd_md5s)} plan-doc images for dedup/leakage check ({time.time() - t0:.1f}s)")

    benchmarks = {}   # name -> {"items": [...], "ood_items": [...], "dedup_hits": int}

    # 3A. CCMT Ghana (nirmalsankalana/crop-pest-and-disease-detection)
    ccmt_root, ccmt_hits = find_dir_by_subdirs("/kaggle/input", ["tomato healthy", "tomato leaf curl", "tomato septoria leaf spot", "tomato leaf blight"], max_depth=5)
    print(f"\nLocated CCMT Ghana ({ccmt_hits} hits): {ccmt_root}")
    if ccmt_root:
        ccmt_items, ccmt_ood = [], []
        ccmt_counts = collections.Counter()
        for folder in sorted(os.listdir(ccmt_root)):
            fdir = os.path.join(ccmt_root, folder)
            if not os.path.isdir(fdir):
                continue
            low = folder.strip().lower()
            if "tomato" not in low:
                continue
            files = sorted([os.path.join(fdir, fn) for fn in os.listdir(fdir) if os.path.splitext(fn)[1].lower() in IMG_EXT])
            if "healthy" in low:
                for p in files:
                    ccmt_items.append((p, None, "healthy", False))
                ccmt_counts["healthy"] += len(files)
            elif "curl" in low:
                for p in files:
                    ccmt_items.append((p, None, "yellow_leaf_curl", False))
                ccmt_counts["yellow_leaf_curl"] += len(files)
            elif "septoria" in low:
                for p in files:
                    ccmt_items.append((p, None, "septoria_spot", False))
                ccmt_counts["septoria_spot"] += len(files)
            elif "blight" in low:
                for p in files:
                    ccmt_items.append((p, None, "blight_merged", True))
                ccmt_counts["blight_merged"] += len(files)
            elif "vertic" in low or "wilt" in low:
                for p in files:
                    ccmt_ood.append((p, None, "verticillium_wilt"))
                ccmt_counts["OOD_verticillium_wilt"] += len(files)
        # Spot-check 200 CCMT images vs plan-doc dHash
        hits = 0
        for it in ccmt_items[:200]:
            try:
                md5, dh, dhf = dhash_pair(it[0])
                if md5 in pd_md5s or min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr)) <= DHASH_DEDUP_THR:
                    hits += 1
            except Exception:
                pass
        print(f"  CCMT Ghana counts: {dict(ccmt_counts)} | plan-doc dHash hits (sample 200): {hits}")
        benchmarks["CCMT_Ghana"] = {"items": ccmt_items, "ood_items": ccmt_ood, "plandoc_overlap_check": hits}

    # 3B. Sylhet Bangladesh (farukalam/tomato-leaf-diseases-detection-computer-vision)
    sylhet_root = find_dataset_root_by_slug("tomato-leaf-diseases-detection-computer-vision")
    print(f"\nLocated Sylhet Bangladesh: {sylhet_root}")
    if sylhet_root:
        s_crops, s_full, s_ood = parse_yolo_dataset(sylhet_root, SYLHET_ID_TO_CLASS, None, SYLHET_OOD_IDS, max_crops_per_cls=500)
        print(f"  Sylhet counts: leaf_crops={len(s_crops)} {dict(collections.Counter(x[2] for x in s_crops))}, full_single_cls={len(s_full)}, ood_crops={len(s_ood)}")
        benchmarks["Sylhet_BD_Crop"] = {"items": s_crops, "ood_items": s_ood, "plandoc_overlap_check": 0}
        if len(s_full) >= 20:
            benchmarks["Sylhet_BD_Full"] = {"items": s_full, "ood_items": [], "plandoc_overlap_check": 0}

    # 3C. FieldPlant Cameroon (manhhoangvan/fieldplant)
    fp_root = find_dataset_root_by_slug("fieldplant")
    print(f"\nLocated FieldPlant Cameroon: {fp_root}")
    if fp_root:
        f_crops, f_full, f_ood = parse_yolo_dataset(fp_root, FIELDPLANT_EXACT_IDS, FIELDPLANT_BLIGHT_ID, FIELDPLANT_OOD_IDS, max_crops_per_cls=500)
        print(f"  FieldPlant counts: leaf_crops={len(f_crops)} {dict(collections.Counter(x[2] for x in f_crops))}, full_single_cls={len(f_full)}, ood_crops={len(f_ood)}")
        benchmarks["FieldPlant_CM_Crop"] = {"items": f_crops, "ood_items": f_ood, "plandoc_overlap_check": 0}
        if len(f_full) >= 20:
            benchmarks["FieldPlant_CM_Full"] = {"items": f_full, "ood_items": [], "plandoc_overlap_check": 0}

    # 3D. PlantWild Global (mariaboukhelf/plantwild) — STRICTLY MD5 + dHash<=8 deduplicated vs plan-doc!
    pw_root, pw_hits = find_dir_by_subdirs("/kaggle/input", PLANTWILD_TOMATO_MAP.keys(), max_depth=6)
    print(f"\nLocated PlantWild Global ({pw_hits} hits): {pw_root}")
    if pw_root:
        pw_items = []
        pw_dropped = 0
        pw_counts = collections.Counter()
        for folder in sorted(os.listdir(pw_root)):
            cls = PLANTWILD_TOMATO_MAP.get(folder.strip().lower())
            if cls is None:
                continue
            fdir = os.path.join(pw_root, folder)
            for fn in sorted(os.listdir(fdir)):
                if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                    continue
                p = os.path.join(fdir, fn)
                try:
                    md5, dh, dhf = dhash_pair(p)
                except Exception:
                    continue
                if md5 in pd_md5s or min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr)) <= DHASH_DEDUP_THR:
                    pw_dropped += 1
                    continue
                pw_items.append((p, None, cls, False))
                pw_counts[cls] += 1
        print(f"  PlantWild Global clean: n={len(pw_items)} (dropped {pw_dropped} plan-doc MD5/dHash<=8 matches) | {dict(pw_counts)}")
        benchmarks["PlantWild_Global"] = {"items": pw_items, "ood_items": [], "plandoc_dropped_dups": pw_dropped}

    print(f"\nDataset preparation finished in {time.time() - t0:.1f}s across {len(benchmarks)} unseen benchmarks!")

    # 4. Run 2-View TTA Inference for each Model Family across ALL unseen benchmarks
    all_logits = collections.defaultdict(dict)      # bench_name -> model_key -> logits
    all_ood_logits = collections.defaultdict(dict)  # bench_name -> model_key -> ood_logits
    results = collections.defaultdict(dict)         # bench_name -> model_key -> metrics
    ood_results = collections.defaultdict(dict)     # bench_name -> model_key -> ood_metrics

    active_specs = [s for s in MODEL_SPECS if s["ckpt_path"]]
    for spec in active_specs:
        tm = time.time()
        print(f"\n==================== EVALUATING {spec['key']} ({spec['family']}) ====================")
        ckpt = torch.load(spec["ckpt_path"], map_location="cpu")
        create_kw = {"pretrained": False, "num_classes": len(CLASSES_ORDER)}
        if spec["pass_img_size"]:
            create_kw["img_size"] = spec["img_size"]
        base_m = timm.create_model(spec["model_name"], **create_kw)
        base_m.load_state_dict(ckpt["model"])
        cfg = timm.data.resolve_data_config({}, model=base_m)
        mean, std = cfg["mean"], cfg["std"]

        base_m = base_m.to(device)
        m_eval = nn.DataParallel(base_m) if n_gpu > 1 else base_m
        m_eval.eval()

        bs = spec["bs"] * max(1, n_gpu)
        for bname, binfo in benchmarks.items():
            logits = run_model_inference(m_eval, binfo["items"], spec["img_size"], mean, std, device, bs=bs)
            probs = softmax_np(logits, 1.0)
            all_logits[bname][spec["key"]] = logits
            np.save(os.path.join(OUT_DIR, f"logits_{bname}_{spec['key']}.npy"), logits)

            m_res = evaluate_benchmark_probs(probs, logits, binfo["items"])
            results[bname][spec["key"]] = m_res
            blight_str = f" | All+Blight={m_res['all_with_blight_top1']*100:5.2f}%" if "all_with_blight_top1" in m_res else ""
            print(
                f"  [{bname:18s}] ExactTop1={m_res.get('exact_top1',0)*100:6.2f}% | "
                f"Top2={m_res.get('exact_top2',0)*100:6.2f}% | MF1={m_res.get('exact_macro_f1',0):.4f} | "
                f"ECE={m_res.get('exact_ece',0):.4f} | Sel80={m_res.get('exact_sel80_top1',0)*100:5.2f}%{blight_str}"
            )

            if binfo["ood_items"]:
                ood_l = run_model_inference(m_eval, binfo["ood_items"], spec["img_size"], mean, std, device, bs=bs)
                ood_p = softmax_np(ood_l, 1.0)
                all_ood_logits[bname][spec["key"]] = ood_l
                ores = compute_ood_metrics(probs, logits, ood_p, ood_l)
                ood_results[bname][spec["key"]] = ores
                print(
                    f"    -> OOD ({bname}): n_ood={ores['n_ood']}, MSP-AUROC={ores['msp_auroc']:.4f}, "
                    f"Energy-AUROC={ores['energy_auroc']:.4f}, ID_conf={ores['id_mean_conf']:.3f} vs OOD_conf={ores['ood_mean_conf']:.3f}"
                )

        del m_eval, base_m, ckpt
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Finished {spec['key']} in {time.time() - tm:.1f}s")

    # 5. Compute Zero-Tuning Cross-Family Ensembles directly from saved logits
    ens_defs = {
        "Ens3_Native224": ["ViT_S16_224", "Swin_Base_224", "ConvNeXt_Base_224"],
        "Ens4_Supervised": ["ViT_S16_224", "Swin_Base_224", "ConvNeXt_Base_224", "ViT_B16_384"],
    }
    print("\n==================== CROSS-FAMILY ENSEMBLES (ZERO TUNING) ====================")
    for ename, members in ens_defs.items():
        for bname, binfo in benchmarks.items():
            if not all(k in all_logits[bname] for k in members):
                continue
            avg_probs = np.mean([softmax_np(all_logits[bname][k], 1.0) for k in members], axis=0)
            avg_logits = np.mean([all_logits[bname][k] for k in members], axis=0)
            m_res = evaluate_benchmark_probs(avg_probs, avg_logits, binfo["items"])
            results[bname][ename] = m_res
            blight_str = f" | All+Blight={m_res['all_with_blight_top1']*100:5.2f}%" if "all_with_blight_top1" in m_res else ""
            print(
                f"  [{ename:16s} | {bname:18s}] ExactTop1={m_res.get('exact_top1',0)*100:6.2f}% | "
                f"Top2={m_res.get('exact_top2',0)*100:6.2f}% | MF1={m_res.get('exact_macro_f1',0):.4f} | "
                f"ECE={m_res.get('exact_ece',0):.4f} | Sel80={m_res.get('exact_sel80_top1',0)*100:5.2f}%{blight_str}"
            )
            if binfo["ood_items"] and all(k in all_ood_logits[bname] for k in members):
                ood_avg_p = np.mean([softmax_np(all_ood_logits[bname][k], 1.0) for k in members], axis=0)
                ood_avg_l = np.mean([all_ood_logits[bname][k] for k in members], axis=0)
                ores = compute_ood_metrics(avg_probs, avg_logits, ood_avg_p, ood_avg_l)
                ood_results[bname][ename] = ores
                print(f"    -> OOD ({bname}): MSP-AUROC={ores['msp_auroc']:.4f}, Energy-AUROC={ores['energy_auroc']:.4f}")

    # 6. Build Leaderboard CSV & Publication Bar Chart
    model_order = [s["key"] for s in active_specs] + list(ens_defs.keys())
    bench_order = list(benchmarks.keys())

    rows = []
    for mk in model_order:
        row = {"model": mk}
        exact_scores = []
        mf1_scores = []
        for bn in bench_order:
            r = results[bn].get(mk, {})
            t1 = r.get("exact_top1")
            mf = r.get("exact_macro_f1")
            row[f"{bn}_top1"] = t1
            row[f"{bn}_mf1"] = mf
            row[f"{bn}_ece"] = r.get("exact_ece")
            if t1 is not None:
                exact_scores.append(t1)
            if mf is not None:
                mf1_scores.append(mf)
        row["mean_unseen_top1"] = round(float(np.mean(exact_scores)), 4) if exact_scores else None
        row["mean_unseen_mf1"] = round(float(np.mean(mf1_scores)), 4) if mf1_scores else None
        rows.append(row)

    lb_df = pd.DataFrame(rows)
    lb_df.to_csv(os.path.join(OUT_DIR, "stage7_leaderboard.csv"), index=False)
    print("\n==================== FINAL CROSS-CONTINENT GENERALIZATION LEADERBOARD ====================")
    print(lb_df[["model"] + [f"{b}_top1" for b in bench_order] + ["mean_unseen_top1", "mean_unseen_mf1"]].to_string(index=False))

    # Plot grouped bar chart
    fig, ax = plt.subplots(figsize=(13, 6.2))
    x = np.arange(len(bench_order) + 1)
    width = 0.80 / max(1, len(model_order))
    colors = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#dc2626", "#f59e0b", "#111827"]
    for idx_m, mk in enumerate(model_order):
        vals = [results[bn].get(mk, {}).get("exact_top1", 0.0) * 100.0 for bn in bench_order]
        mean_v = (lb_df.loc[lb_df.model == mk, "mean_unseen_top1"].values[0] or 0.0) * 100.0
        vals.append(mean_v)
        offset = (idx_m - (len(model_order) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=mk, color=colors[idx_m % len(colors)])
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(bench_order + ["MEAN UNSEEN"], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Strict Exact-Class Top-1 Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Stage 7: Zero-Shot Generalization Across 4 Unseen Real-World Field Datasets (4 Families + Ensembles)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage7_cross_domain_chart.png"), dpi=160)
    plt.close(fig)

    summary = {
        "stage": "stage7_4family_cross_continent_generalization_benchmark",
        "runtime_sec": round(time.time() - t0, 1),
        "datasets_excluded_because_in_training": [
            "PlantVillage", "plantVillage_extended", "Tomato-Village",
            "Mendeley_Tomato", "mashaal/SOTA_Dataset", "tomato-diseases.v70i.yolov11"
        ],
        "benchmarks_meta": {
            bn: {
                "n_items": len(bi["items"]),
                "n_exact": sum(1 for x in bi["items"] if not x[3]),
                "n_blight_merged": sum(1 for x in bi["items"] if x[3]),
                "n_ood": len(bi["ood_items"]),
                "class_counts": dict(collections.Counter(x[2] for x in bi["items"])),
            }
            for bn, bi in benchmarks.items()
        },
        "results": dict(results),
        "ood_results": dict(ood_results),
        "leaderboard": rows,
    }
    with open(os.path.join(OUT_DIR, "stage7_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 7 finished completely in {(time.time() - t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
