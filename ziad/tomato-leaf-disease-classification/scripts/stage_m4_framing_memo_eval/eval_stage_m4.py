"""Stage M4 — Grand Finale Evaluation:
  1. Universal 5-Region Zero-Leakage 3-Paradigm Ensemble (Swin IN22k + DINOv2 LVD-142M + BioCLIP TreeOfLife-10M)
     - Exact metrics on ALL 5 unseen holdouts (INCLUDING Cameroon FieldPlant_CM_Crop & FieldPlant_CM_Full!)
     - 5-Benchmark Fused Multi-Paradigm OOD Unknown-Disease AUROC (MSP, Energy, Cosine-Proto, Mahalanobis)
     - OOF Split Conformal Prediction (90% & 95% coverage, avg set size, singleton %) & Selective Prediction
  2. Quantitative Framing Ablation (Detection vs Classification Thesis Answer):
     - Full-Frame (1-view) vs Automated ExG-ROI (1-view & 2-view) vs Multi-Scale+ExG (TTA8) vs Oracle Leaf-Box Front-End
       across Unseen Cameroon Full-Frame (n=322), plan-doc (n=743), and Sylhet BD Full (n=48)
  3. Zero-Label Single-Image Test-Time Adaptation (MEMO — Marginal Entropy Minimization over 8 Augmented Views):
     - Adapts ONLY LayerNorm affine parameters (gamma/beta) per image with ZERO labels, resetting cleanly between images
     - Benchmarked on M3 DINOv2-B/14 & M2 Swin-Base-224 on Unseen Cameroon Crop (n=817), Full (n=322), and plan-doc (n=743)
  4. Real Egyptian Physical Farm RGB-D Greenhouse Stress Test (25 real robot captures from Test_2/3/4.mp4):
     - 18 close-up FROZEN_STABLE leaf crops (Z in [7, 30] cm) vs 7 far-distance/untracked greenhouse background FPs
     - Evaluates OOD false-positive rejection AUROC + generates 25-crop diagnostic contact sheet & CSV!

100% ZERO-LEAKAGE: Every checkpoint was trained strictly on clean_multidomain_manifest_v1.json.gz.
ZERO HOLDOUT TUNING: All ensembles use equal uniform weights (1/K).
"""

import collections
import copy
import csv
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import warnings

try:
    import open_clip
except ImportError:
    print("Installing open_clip_torch...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"])
    import open_clip

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
IMG_SIZE = 224

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

CLASSES_ORDER = [
    "bacterial_spot",   # 0
    "early_blight",     # 1
    "healthy",          # 2
    "late_blight",      # 3
    "leaf_mold",        # 4
    "mosaic_virus",     # 5
    "septoria_spot",    # 6
    "spider_mites",     # 7
    "yellow_leaf_curl", # 8
]
SHORT_NAMES = ["BactSpot", "EarlyBl", "Healthy", "LateBl", "LeafMold", "Mosaic", "Septoria", "SpMites", "YLCV"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES_ORDER)}
BLIGHT_MERGED = -1
OOD_LABEL = -2

print(f"Stage M4 Grand Finale | Device={DEVICE} (GPUs={N_GPUS})")

# ---------------------------------------------------------------------------
# Path Discovery
# ---------------------------------------------------------------------------
ALL_INPUT_DIRS = []
for root_base in ("/kaggle/input", "/kaggle/input/datasets", "/kaggle/input/notebooks"):
    if not os.path.isdir(root_base): continue
    for d in sorted(os.listdir(root_base)):
        p = os.path.join(root_base, d)
        if not os.path.isdir(p) or d in ("datasets", "notebooks"): continue
        if root_base in ("/kaggle/input/datasets", "/kaggle/input/notebooks"):
            for slug in sorted(os.listdir(p)):
                sp = os.path.join(p, slug)
                if os.path.isdir(sp): ALL_INPUT_DIRS.append(sp)
        else:
            ALL_INPUT_DIRS.append(p)


def find_input_dir(*keywords):
    for p in ALL_INPUT_DIRS:
        if all(k.lower() in p.lower() for k in keywords): return p
    raise FileNotFoundError(f"Missing input matching {keywords}. Found: {ALL_INPUT_DIRS}")


def find_file_recursive(root, filename):
    for r, _, files in os.walk(root):
        if filename in files: return os.path.join(r, filename)
    return None


def resolve_manifest_path(p):
    if os.path.isfile(p): return p
    if "/kaggle/input/datasets/" in p:
        tail = p.split("/kaggle/input/datasets/", 1)[1]
        parts = tail.split("/", 2)
        if len(parts) == 3:
            alt = os.path.join("/kaggle/input", parts[1], parts[2])
            if os.path.isfile(alt): return alt
    return p


d2d3_dir = find_input_dir("stage-d2-d3-data-integrity-audit")
man_path = find_file_recursive(d2d3_dir, "clean_multidomain_manifest_v1.json.gz")
with gzip.open(man_path, "rt", encoding="utf-8") as f:
    MANIFEST = json.load(f)


def grouped_split_records(records, val_frac=0.15, seed=42):
    id_recs = [r for r in records if not r.get("quarantine_flag", False) and r["label"] != OOD_LABEL]
    ood_recs = [r for r in records if r["label"] == OOD_LABEL]
    by_lbl_grp = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in id_recs:
        r2 = {**r, "path": resolve_manifest_path(r["path"])}
        by_lbl_grp[r2["label"]][r2["group_id"]].append(r2)
    rng = random.Random(seed)
    tr, va = [], []
    for lbl, gmap in sorted(by_lbl_grp.items()):
        gkeys = sorted(gmap.keys())
        rng.shuffle(gkeys)
        n_val = max(1, int(round(len(gkeys) * val_frac))) if len(gkeys) >= 5 else 0
        val_set = set(gkeys[:n_val])
        for gk in gkeys:
            (va if gk in val_set else tr).extend(gmap[gk])
    ood_clean = [{**r, "path": resolve_manifest_path(r["path"])} for r in ood_recs]
    return tr, va, ood_clean


# ---------------------------------------------------------------------------
# Exact Model Definitions (Matching M1, M2, M3, M3b Checkpoints 100%)
# ---------------------------------------------------------------------------
class DGCosineSwinClassifier(nn.Module):
    def __init__(self, model_name="swin_base_patch4_window7_224.ms_in22k_ft_in1k", num_classes=9):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.feat_dim = self.backbone.num_features
        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(0.25) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, x, return_emb=False):
        f = self.feat_norm(self.backbone(x))
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 30.0)
        emb = F.normalize(f, p=2, dim=-1)
        logits = scale * F.linear(emb, w)
        return (logits, emb) if return_emb else logits


class DGCosineDINOv2(nn.Module):
    def __init__(self, model_name="vit_base_patch14_reg4_dinov2.lvd142m", num_classes=9):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0, img_size=IMG_SIZE)
        self.feat_dim = self.backbone.num_features
        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(0.25) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, x, return_emb=False):
        f = self.feat_norm(self.backbone(x))
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 28.0)
        emb = F.normalize(f, p=2, dim=-1)
        logits = scale * F.linear(emb, w)
        return (logits, emb) if return_emb else logits


class DGCosineBioCLIP(nn.Module):
    def __init__(self, visual, num_classes=9, feat_dim=512):
        super().__init__()
        self.visual = visual
        self.feat_dim = feat_dim
        self.dropouts = nn.ModuleList([nn.Dropout(0.20) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, x, return_emb=False):
        f = self.visual(x)
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 32.0)
        emb = F.normalize(f, p=2, dim=-1)
        logits = scale * F.linear(emb, w)
        return (logits, emb) if return_emb else logits


def unwrap_sd(ckpt):
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    return {k.replace("module.", ""): v for k, v in sd.items()}


def load_all_models():
    models = {}
    # M1 Swin
    m1_dir = find_input_dir("stage-m1-deconfounded-dg-swin")
    m1_p = find_file_recursive(m1_dir, "best_stage_m1_deconfounded_dg_swin.pth")
    m1 = DGCosineSwinClassifier().to(DEVICE)
    m1.load_state_dict(unwrap_sd(torch.load(m1_p, map_location="cpu")), strict=True)
    m1.eval()
    models["M1_Swin"] = {"net": m1, "mean": IMNET_MEAN, "std": IMNET_STD, "dim": m1.feat_dim}
    print(f"  Loaded M1_Swin from {m1_p}")

    # M2 Swin
    m2_dir = find_input_dir("stage-m2-mixstyle-supcon-swad-swin")
    m2_p = find_file_recursive(m2_dir, "best_stage_m2_mixstyle_supcon_swad_swin.pth")
    m2 = DGCosineSwinClassifier().to(DEVICE)
    m2.load_state_dict(unwrap_sd(torch.load(m2_p, map_location="cpu")), strict=True)
    m2.eval()
    models["M2_Swin"] = {"net": m2, "mean": IMNET_MEAN, "std": IMNET_STD, "dim": m2.feat_dim}
    print(f"  Loaded M2_Swin from {m2_p}")

    # M3 DINOv2
    m3_dir = find_input_dir("stage-m3-dg-cosine-dinov2")
    m3_p = find_file_recursive(m3_dir, "best_stage_m3_dg_dinov2_b14.pth")
    m3 = DGCosineDINOv2().to(DEVICE)
    m3.load_state_dict(unwrap_sd(torch.load(m3_p, map_location="cpu")), strict=True)
    m3.eval()
    models["M3_DINOv2"] = {"net": m3, "mean": IMNET_MEAN, "std": IMNET_STD, "dim": m3.feat_dim}
    print(f"  Loaded M3_DINOv2 from {m3_p}")

    # M3b BioCLIP
    m3b_dir = find_input_dir("stage-m3b-dg-cosine-bioclip")
    m3b_p = find_file_recursive(m3b_dir, "best_stage_m3b_dg_bioclip.pth")
    clip_m, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    m3b = DGCosineBioCLIP(clip_m.visual).to(DEVICE)
    del clip_m
    m3b.load_state_dict(unwrap_sd(torch.load(m3b_p, map_location="cpu")), strict=True)
    m3b.eval()
    models["M3b_BioCLIP"] = {"net": m3b, "mean": CLIP_MEAN, "std": CLIP_STD, "dim": m3b.feat_dim}
    print(f"  Loaded M3b_BioCLIP from {m3b_p}")
    return models


# ---------------------------------------------------------------------------
# Transforms & Datasets (Full-Frame, ExG-ROI, TTA8)
# ---------------------------------------------------------------------------
class ExGRoiCrop:
    def __init__(self, pct=60, pad=0.12):
        self.pct, self.pad = pct, pad
    def __call__(self, img):
        w0, h0 = img.size
        # Compute ExG mask on fast <=256px thumbnail (50x faster on 10MP field photos!)
        small = img.copy()
        small.thumbnail((256, 256))
        arr = np.asarray(small, dtype=np.float32)
        hs, ws = arr.shape[:2]
        exg = 2.0 * arr[:, :, 1] - arr[:, :, 0] - arr[:, :, 2]
        mask = exg > np.percentile(exg, self.pct)
        if mask.sum() < 25: return img
        ys, xs = np.where(mask)
        y1, y2 = int(ys.min() * h0 / hs), int((ys.max() + 1) * h0 / hs)
        x1, x2 = int(xs.min() * w0 / ws), int((xs.max() + 1) * w0 / ws)
        py, px = int(self.pad * (y2 - y1 + 1)), int(self.pad * (x2 - x1 + 1))
        y1, y2 = max(0, y1 - py), min(h0, y2 + py)
        x1, x2 = max(0, x1 - px), min(w0, x2 + px)
        if (y2 - y1) < 32 or (x2 - x1) < 32: return img
        return img.crop((x1, y1, x2, y2))


def make_tf(mean, std, scale_px=256, hflip=False, exg=False):
    ops = []
    if exg: ops.append(ExGRoiCrop())
    ops += [transforms.Resize(scale_px, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(IMG_SIZE)]
    if hflip: ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(ops)


def get_tf_suite(mean, std):
    return {
        "1view": [make_tf(mean, std, 256, False, False)],
        "exg_1view": [make_tf(mean, std, 256, False, True)],
        "full_plus_exg": [make_tf(mean, std, 256, False, False), make_tf(mean, std, 256, False, True)],
        "tta8": [
            make_tf(mean, std, 224, False), make_tf(mean, std, 224, True),
            make_tf(mean, std, 256, False), make_tf(mean, std, 256, True),
            make_tf(mean, std, 288, False), make_tf(mean, std, 288, True),
            make_tf(mean, std, 256, False, True), make_tf(mean, std, 256, True, True),
        ],
    }


class RecDataset(Dataset):
    def __init__(self, records, tf):
        self.records, self.tf = records, tf
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(r["path"]) as im:
            if r.get("bbox") is None:
                try: im.draft("RGB", (512, 512))
                except Exception: pass
                im = im.convert("RGB")
                im.thumbnail((512, 512))
            else:
                try: im.draft("RGB", (1024, 1024))
                except Exception: pass
                im = im.convert("RGB")
                w, h = im.size
                x1, y1, x2, y2 = r["bbox"]
                im = im.crop((max(0, int(round(x1*w))), max(0, int(round(y1*h))),
                              min(w, int(round(x2*w))), min(h, int(round(y2*h)))))
                im.thumbnail((512, 512))
        return self.tf(im), r.get("label", -99)


@torch.no_grad()
def infer_model(m_info, records, tf_list, batch_size=128):
    net = m_info["net"]
    dp = nn.DataParallel(net) if N_GPUS > 1 else net
    dp.eval()
    N = len(records)
    lg_sum = np.zeros((N, 9), dtype=np.float64)
    em_sum = np.zeros((N, m_info["dim"]), dtype=np.float64)
    for tf in tf_list:
        dl = DataLoader(RecDataset(records, tf), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        off = 0
        for x, _ in dl:
            bs = x.size(0)
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, em = dp(x, return_emb=True)
            lg_sum[off:off+bs] += lg.float().cpu().numpy()
            em_sum[off:off+bs] += em.float().cpu().numpy()
            off += bs
    lg = (lg_sum / len(tf_list)).astype(np.float32)
    em = em_sum / len(tf_list)
    em = (em / np.clip(np.linalg.norm(em, axis=1, keepdims=True), 1e-8, None)).astype(np.float32)
    return lg, em


# ---------------------------------------------------------------------------
# Metrics, Calibration & Split Conformal Helpers
# ---------------------------------------------------------------------------
def softmax_np(lg):
    return F.softmax(torch.from_numpy(lg), dim=-1).numpy()


def compute_ece(probs, gts, n_bins=15):
    confs, preds = probs.max(axis=1), probs.argmax(axis=1)
    accs = (preds == gts).astype(np.float32)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if m.sum() > 0: ece += (m.sum() / len(gts)) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return float(ece)


def evaluate_probs(probs, labels):
    lbl_arr = np.asarray(labels, dtype=np.int64)
    ex_mask, bl_mask = lbl_arr >= 0, lbl_arr == BLIGHT_MERGED
    res = {"n_total": int(len(lbl_arr)), "n_exact": int(ex_mask.sum()), "n_blight_merged": int(bl_mask.sum())}
    if ex_mask.sum() > 0:
        p_ex, y_ex = probs[ex_mask], lbl_arr[ex_mask]
        order = np.argsort(-p_ex, axis=1)
        pred1 = order[:, 0]
        top1 = float((pred1 == y_ex).mean())
        top2 = float(np.mean([y_ex[i] in order[i, :2] for i in range(len(y_ex))]))
        ece = compute_ece(p_ex, y_ex)
        nll = float(-np.log(np.clip(p_ex[np.arange(len(y_ex)), y_ex], 1e-12, 1.0)).mean())
        confs = p_ex.max(axis=1)
        idx_s = np.argsort(-confs)
        sel80 = float((pred1[idx_s[:max(1, int(0.8 * len(y_ex)))]] == y_ex[idx_s[:max(1, int(0.8 * len(y_ex)))]]).mean())
        sel70 = float((pred1[idx_s[:max(1, int(0.7 * len(y_ex)))]] == y_ex[idx_s[:max(1, int(0.7 * len(y_ex)))]]).mean())
        wrong = pred1 != y_ex
        err80 = float((confs[wrong] >= 0.80).mean()) if wrong.sum() else 0.0
        f1s = []
        for c in sorted(set(y_ex.tolist())):
            tp = int(((pred1 == c) & (y_ex == c)).sum())
            fp = int(((pred1 == c) & (y_ex != c)).sum())
            fn = int(((pred1 != c) & (y_ex == c)).sum())
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
        res.update({
            "exact_top1": round(top1, 4), "exact_top2": round(top2, 4),
            "exact_macro_f1": round(float(np.mean(f1s)), 4),
            "exact_ece": round(ece, 4), "exact_nll": round(nll, 4),
            "exact_sel80_top1": round(sel80, 4), "exact_sel70_top1": round(sel70, 4),
            "exact_err_ge_80": round(err80, 4),
        })
    if bl_mask.sum() > 0:
        p_bl = probs[bl_mask].argmax(axis=1)
        bl_hits = int(np.isin(p_bl, [CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]]).sum())
        ex_hits = int((probs[ex_mask].argmax(axis=1) == lbl_arr[ex_mask]).sum()) if ex_mask.sum() else 0
        res["blight_merged_recall"] = round(float(bl_hits / int(bl_mask.sum())), 4)
        res["all_with_blight_top1"] = round(float((ex_hits + bl_hits) / len(lbl_arr)), 4)
    return res


def eval_oof_conformal(probs, labels, alphas=(0.10, 0.05), n_folds=5):
    lbl_arr = np.asarray(labels, dtype=np.int64)
    ex = lbl_arr >= 0
    p, y = probs[ex], lbl_arr[ex]
    N = len(y)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(N)
    folds = np.array_split(perm, n_folds)
    out = {}
    for alpha in alphas:
        covs, sizes, singletons = [], [], []
        for k in range(n_folds):
            te = folds[k]
            ca = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            scores_ca = 1.0 - p[ca, y[ca]]
            q_level = min(1.0, math.ceil((len(ca) + 1) * (1.0 - alpha)) / len(ca))
            q_hat = float(np.quantile(scores_ca, q_level, method="higher"))
            cset = (1.0 - p[te]) <= q_hat
            # Guarantee non-empty by including argmax if empty
            empty = cset.sum(axis=1) == 0
            if empty.any():
                cset[empty, p[te][empty].argmax(axis=1)] = True
            covs.extend([bool(cset[i, y[te[i]]]) for i in range(len(te))])
            sz = cset.sum(axis=1)
            sizes.extend(sz.tolist())
            singletons.extend((sz == 1).tolist())
        out[f"target_{int((1-alpha)*100)}"] = {
            "empirical_coverage": round(float(np.mean(covs)), 4),
            "avg_set_size": round(float(np.mean(sizes)), 3),
            "singleton_frac": round(float(np.mean(singletons)), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Holdout Loaders (Exact Identical Order to Stages M1–M3b)
# ---------------------------------------------------------------------------
def load_raw_plandoc_743():
    root = find_input_dir("plan-doc")
    recs = []
    for r, _, files in sorted(os.walk(root)):
        bn = os.path.basename(r).lower().strip()
        lbl = next((v for k, v in CLS_TO_IDX.items() if k.replace("_", "") in bn.replace("_", "").replace("-", "")), None)
        if lbl is None:
            if "spider" in bn: lbl = CLS_TO_IDX["spider_mites"]
            elif "yellow" in bn or "curl" in bn: lbl = CLS_TO_IDX["yellow_leaf_curl"]
            elif "septoria" in bn: lbl = CLS_TO_IDX["septoria_spot"]
            elif "mosaic" in bn: lbl = CLS_TO_IDX["mosaic_virus"]
        if lbl is not None:
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in {".jpg", ".jpeg", ".png"}:
                    recs.append({"path": os.path.join(r, fn), "label": lbl})
    return recs


def load_fieldplant_cameroon_eval():
    root = find_input_dir("fieldplant")
    yml = find_file_recursive(root, "data.yaml")
    txt = open(yml, encoding="utf-8", errors="replace").read()
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt, re.S)
    names = {i: p.strip().strip("'\"") for i, p in enumerate(m.group(1).split(",")) if p.strip()} if m else {}
    if not names:
        for ln in txt.splitlines():
            m2 = re.match(r"\s*(\d+)\s*:\s*(.+)", ln)
            if m2: names[int(m2.group(1))] = m2.group(2).strip().strip("'\"")
    tomato_map = {}
    for cid, nm in names.items():
        s = nm.lower()
        if "tomato" not in s: continue
        if "healthy" in s: tomato_map[cid] = CLS_TO_IDX["healthy"]
        elif "mosaic" in s: tomato_map[cid] = CLS_TO_IDX["mosaic_virus"]
        elif "yellow" in s or "curl" in s: tomato_map[cid] = CLS_TO_IDX["yellow_leaf_curl"]
        elif "blight" in s: tomato_map[cid] = BLIGHT_MERGED
        elif "bacterial" in s and "spot" in s: tomato_map[cid] = CLS_TO_IDX["bacterial_spot"]
        else: tomato_map[cid] = OOD_LABEL
    crops_id, crops_ood, full_id, seen = [], [], [], set()
    for r, _, files in os.walk(root):
        if os.path.basename(r).lower() != "labels": continue
        img_dir = os.path.join(os.path.dirname(r), "images")
        if not os.path.isdir(img_dir): continue
        for fn in sorted(files):
            if not fn.endswith(".txt"): continue
            tboxes = []
            for ln in open(os.path.join(r, fn), errors="replace"):
                ps = ln.strip().split()
                if len(ps) >= 5 and int(float(ps[0])) in tomato_map:
                    cx, cy, bw, bh = map(float, ps[1:5])
                    if bw > 0.03 and bh > 0.03:
                        tboxes.append((tomato_map[int(float(ps[0]))], (max(0.0, cx-bw*0.55), max(0.0, cy-bh*0.55), min(1.0, cx+bw*0.55), min(1.0, cy+bw*0.55))))
            if not tboxes: continue
            stem = os.path.splitext(fn)[0]
            img_p = next((os.path.join(img_dir, stem + e) for e in (".jpg", ".jpeg", ".png", ".JPG") if os.path.isfile(os.path.join(img_dir, stem + e))), None)
            if not img_p or img_p in seen: continue
            seen.add(img_p)
            id_b = [b for b in tboxes if b[0] != OOD_LABEL]
            ood_b = [b for b in tboxes if b[0] == OOD_LABEL]
            for lbl, bb in id_b: crops_id.append({"path": img_p, "bbox": bb, "label": lbl})
            for lbl, bb in ood_b: crops_ood.append({"path": img_p, "bbox": bb, "label": lbl})
            if id_b and not ood_b and len({b[0] for b in id_b}) == 1:
                full_id.append({"path": img_p, "label": id_b[0][0]})
    return crops_id, crops_ood, full_id


# ---------------------------------------------------------------------------
# Zero-Label Single-Image Test-Time Adaptation (MEMO — LayerNorm Entropy Min)
# ---------------------------------------------------------------------------
def run_memo_tta(m_info, records, lr=5e-4, n_steps=1, n_views=8):
    """MEMO (Zhang et al., NeurIPS 2022): For each single test image independently,
    minimize entropy of the marginal prediction distribution across n_views augmented views
    by updating ONLY LayerNorm affine weights (weight/bias) for n_steps, then predict on the
    clean view and reset LayerNorm weights before the next image! Zero test labels used.
    """
    net = copy.deepcopy(m_info["net"]).to(DEVICE)
    net.eval()
    mean, std = m_info["mean"], m_info["std"]
    clean_tf = make_tf(mean, std, 256, False, False)
    aug_tfs = [
        make_tf(mean, std, 224, False), make_tf(mean, std, 224, True),
        make_tf(mean, std, 256, False), make_tf(mean, std, 256, True),
        make_tf(mean, std, 288, False), make_tf(mean, std, 288, True),
        make_tf(mean, std, 256, False, True), make_tf(mean, std, 256, True, True),
    ][:n_views]

    # Collect ONLY LayerNorm affine params
    ln_params = []
    for mod in net.modules():
        if isinstance(mod, nn.LayerNorm):
            for p in mod.parameters(recurse=False):
                p.requires_grad_(True)
                ln_params.append(p)
        else:
            for p in mod.parameters(recurse=False):
                p.requires_grad_(False)
    init_ln = [p.detach().clone() for p in ln_params]
    opt = torch.optim.SGD(ln_params, lr=lr, momentum=0.0)

    out_logits = np.zeros((len(records), 9), dtype=np.float32)
    for i, r in enumerate(records):
        # Reset LN weights cleanly for every independent image (episodic TTA!)
        with torch.no_grad():
            for p, p0 in zip(ln_params, init_ln):
                p.copy_(p0)

        with Image.open(r["path"]) as im:
            if r.get("bbox") is None:
                try: im.draft("RGB", (512, 512))
                except Exception: pass
                im = im.convert("RGB")
            else:
                try: im.draft("RGB", (1024, 1024))
                except Exception: pass
                im = im.convert("RGB")
                w, h = im.size
                x1, y1, x2, y2 = r["bbox"]
                im = im.crop((max(0, int(round(x1*w))), max(0, int(round(y1*h))),
                              min(w, int(round(x2*w))), min(h, int(round(y2*h)))))
            im.thumbnail((384, 384))
            views = torch.stack([tf(im) for tf in aug_tfs], dim=0).to(DEVICE)

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg_v = net(views)
                p_marg = F.softmax(lg_v.float(), dim=-1).mean(dim=0)
                ent = -(p_marg * torch.log(p_marg.clamp_min(1e-8))).sum()
            ent.backward()
            torch.nn.utils.clip_grad_norm_(ln_params, 1.0)
            opt.step()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            # Predict marginalized over the adapted multi-views + clean view
            lg_final = net(views).float().mean(dim=0)
        out_logits[i] = lg_final.cpu().numpy()

    del net
    torch.cuda.empty_cache()
    return out_logits


# ---------------------------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------------------------
print("\n[1/5] Loading ALL 4 Zero-Leakage Checkpoints (3 Foundation Paradigms)...")
MODELS = load_all_models()
TFS = {mk: get_tf_suite(mv["mean"], mv["std"]) for mk, mv in MODELS.items()}

# Build train reference pool + seen vals + OOD pools (identical seed=42 split!)
eng_e1_raw = [r for r in MANIFEST["TRAIN_Eng2026_E1_Target"] if "images_e1" in r["path"].lower()]
eng_tgt_raw = [r for r in MANIFEST["TRAIN_Eng2026_E1_Target"] if "images_e1" not in r["path"].lower()]
bal_tr, bal_va, _ = grouped_split_records(MANIFEST["TRAIN_balanced_orig"], val_frac=0.06, seed=SEED)
gh_tr, gh_va, gh_ood = grouped_split_records(MANIFEST["TRAIN_CCMT_Ghana"], val_frac=0.15, seed=SEED)
syf_tr, syf_va, syf_ood = grouped_split_records(MANIFEST["TRAIN_Sylhet_BD_Full"], val_frac=0.15, seed=SEED)
e1_tr, e1_va, _ = grouped_split_records(eng_e1_raw, val_frac=0.15, seed=SEED)
et_tr, et_va, _ = grouped_split_records(eng_tgt_raw, val_frac=0.15, seed=SEED)
sl_tr, sl_va, sl_ood = grouped_split_records(MANIFEST["TRAIN_SLIF_SriLanka"], val_frac=0.15, seed=SEED)

# Fit Mahalanobis OOD parameters per model on identical balanced ID train sample
rng_ref = random.Random(SEED + 999)
ref_recs = []
for pool in (bal_tr, gh_tr, syf_tr, e1_tr, et_tr, sl_tr):
    id_p = [r for r in pool if r["label"] >= 0]
    ref_recs.extend(rng_ref.sample(id_p, min(400, len(id_p))))
ref_lbls = np.array([r["label"] for r in ref_recs])

OOD_STATS = {}
print(f"\n[2/5] Fitting Per-Model Mahalanobis & Cosine-Prototype OOD Spaces (n_ref={len(ref_recs)})...")
for mk, mv in MODELS.items():
    _, ref_em = infer_model(mv, ref_recs, TFS[mk]["1view"])
    dim = mv["dim"]
    means = np.zeros((9, dim), dtype=np.float64)
    cent = []
    for c in range(9):
        m = ref_lbls == c
        means[c] = ref_em[m].mean(axis=0)
        cent.append(ref_em[m] - means[c])
    cent = np.concatenate(cent, axis=0)
    cov = (cent.T @ cent) / max(1, len(cent) - 9) + 1e-3 * np.eye(dim)
    prec = np.linalg.inv(cov).astype(np.float32)
    proto_w = F.normalize(mv["net"].prototypes.detach().cpu(), dim=-1).numpy()
    # Compute reference ID score mean/std for zero-leakage z-score fusion across models!
    ref_dists = np.stack([np.sum(((ref_em - means[c].astype(np.float32)) @ prec) * (ref_em - means[c].astype(np.float32)), axis=1) for c in range(9)], axis=1)
    ref_mah = -ref_dists.min(axis=1)
    ref_cos = (ref_em @ proto_w.T).max(axis=1)
    OOD_STATS[mk] = {
        "means": means.astype(np.float32), "prec": prec, "proto": proto_w,
        "mah_mu": float(ref_mah.mean()), "mah_sd": float(ref_mah.std() + 1e-6),
        "cos_mu": float(ref_cos.mean()), "cos_sd": float(ref_cos.std() + 1e-6),
    }


def model_ood_scores(mk, lg, em):
    st = OOD_STATS[mk]
    pr = softmax_np(lg)
    dists = np.stack([np.sum(((em - st["means"][c]) @ st["prec"]) * (em - st["means"][c]), axis=1) for c in range(9)], axis=1)
    mah = -dists.min(axis=1)
    cos = (em @ st["proto"].T).max(axis=1)
    eng = torch.logsumexp(torch.from_numpy(lg), dim=-1).numpy()
    return {
        "msp": pr.max(axis=1),
        "energy": eng,
        "cosine_proto": cos,
        "mahalanobis": mah,
        "mah_z": (mah - st["mah_mu"]) / st["mah_sd"],
        "cos_z": (cos - st["cos_mu"]) / st["cos_sd"],
    }


# ---------------------------------------------------------------------------
# EXPERIMENT A: Universal 5-Region Zero-Leakage 3-Paradigm Ensemble + OOD + Conformal
# ---------------------------------------------------------------------------
print("\n[3/5] Running Experiment A — Universal 5-Region 3-Paradigm Ensemble + Fused OOD + Conformal...")
pd_raw = load_raw_plandoc_743()
fp_crop_id, fp_crop_ood, fp_full_id = load_fieldplant_cameroon_eval()
pw_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_PlantWild"] if r["label"] >= 0]
e2_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Eng2026_E2"] if not r.get("quarantine_flag", False) and r["label"] >= 0]
tw_id = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] >= 0]
tw_ood = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] == OOD_LABEL]

HOLDOUT_SETS = {
    "HOLDOUT_plan_doc_TTA8":      (pd_raw, "tta8"),
    "HOLDOUT_FieldPlant_CM_Crop": (fp_crop_id, "1view"),
    "HOLDOUT_FieldPlant_CM_Full": (fp_full_id, "1view"),
    "HOLDOUT_PlantWild_Global":   (pw_recs, "1view"),
    "HOLDOUT_Eng2026_E2":         (e2_recs, "1view"),
    "HOLDOUT_Taiwan_ID":          (tw_id, "1view"),
}

holdout_cache = {hname: {} for hname in HOLDOUT_SETS}
for hname, (recs, tf_key) in HOLDOUT_SETS.items():
    for mk, mv in MODELS.items():
        lg, em = infer_model(mv, recs, TFS[mk][tf_key])
        holdout_cache[hname][mk] = (lg, em)

ENSEMBLE_DEFS = {
    "M1_Swin":                ["M1_Swin"],
    "M2_Swin":                ["M2_Swin"],
    "M3_DINOv2":              ["M3_DINOv2"],
    "M3b_BioCLIP":            ["M3b_BioCLIP"],
    "Ens2_SwinM1_DINOv2":     ["M1_Swin", "M3_DINOv2"],
    "Ens2_SwinM2_DINOv2":     ["M2_Swin", "M3_DINOv2"],
    "Ens2_DINOv2_BioCLIP":    ["M3_DINOv2", "M3b_BioCLIP"],
    "Ens3_3Paradigm_M1M3M3b": ["M1_Swin", "M3_DINOv2", "M3b_BioCLIP"],
    "Ens3_3Paradigm_M2M3M3b": ["M2_Swin", "M3_DINOv2", "M3b_BioCLIP"],
    "Ens4_AllZeroLeak":       ["M1_Swin", "M2_Swin", "M3_DINOv2", "M3b_BioCLIP"],
}

exp_a_results = {}
conformal_results = {}
for hname, (recs, _) in HOLDOUT_SETS.items():
    lbls = [r["label"] for r in recs]
    exp_a_results[hname] = {}
    for ename, members in ENSEMBLE_DEFS.items():
        probs = np.mean([softmax_np(holdout_cache[hname][m][0]) for m in members], axis=0)
        exp_a_results[hname][ename] = evaluate_probs(probs, lbls)
        if ename in ("M1_Swin", "M2_Swin", "M3_DINOv2", "M3b_BioCLIP", "Ens3_3Paradigm_M1M3M3b", "Ens3_3Paradigm_M2M3M3b"):
            conformal_results.setdefault(hname, {})[ename] = eval_oof_conformal(probs, lbls)

CORE5 = ["HOLDOUT_plan_doc_TTA8", "HOLDOUT_FieldPlant_CM_Crop", "HOLDOUT_PlantWild_Global", "HOLDOUT_Eng2026_E2", "HOLDOUT_Taiwan_ID"]
print("\n" + "=" * 122)
print("EXPERIMENT A — UNIVERSAL 5-REGION ZERO-LEAKAGE UNSEEN SCOREBOARD (EQUAL WEIGHTS, ZERO HOLDOUT TUNING)")
print("=" * 122)
print(f"{'Model / Ensemble':24s} | {'5R Mean':>7s} | {'5R MF1':>6s} | {'5R ECE':>6s} | {'plan-doc':>8s} | {'CM_Crop':>8s} | {'CM+Bl':>6s} | {'PW':>6s} | {'EngE2':>6s} | {'Taiwan':>6s}")
summary_5r = {}
for ename in ENSEMBLE_DEFS:
    m_t1 = float(np.mean([exp_a_results[h][ename]["exact_top1"] for h in CORE5]))
    m_f1 = float(np.mean([exp_a_results[h][ename]["exact_macro_f1"] for h in CORE5]))
    m_ec = float(np.mean([exp_a_results[h][ename]["exact_ece"] for h in CORE5]))
    m_t2 = float(np.mean([exp_a_results[h][ename]["exact_top2"] for h in CORE5]))
    m_s8 = float(np.mean([exp_a_results[h][ename]["exact_sel80_top1"] for h in CORE5]))
    summary_5r[ename] = {"mean5_top1": round(m_t1, 4), "mean5_top2": round(m_t2, 4),
                         "mean5_mf1": round(m_f1, 4), "mean5_ece": round(m_ec, 4), "mean5_sel80": round(m_s8, 4)}
    r_pd = exp_a_results["HOLDOUT_plan_doc_TTA8"][ename]["exact_top1"] * 100
    r_cm = exp_a_results["HOLDOUT_FieldPlant_CM_Crop"][ename]["exact_top1"] * 100
    r_cb = exp_a_results["HOLDOUT_FieldPlant_CM_Crop"][ename]["all_with_blight_top1"] * 100
    r_pw = exp_a_results["HOLDOUT_PlantWild_Global"][ename]["exact_top1"] * 100
    r_e2 = exp_a_results["HOLDOUT_Eng2026_E2"][ename]["exact_top1"] * 100
    r_tw = exp_a_results["HOLDOUT_Taiwan_ID"][ename]["exact_top1"] * 100
    print(f"{ename:24s} | {m_t1*100:6.2f}% | {m_f1:.4f} | {m_ec:.4f} | {r_pd:7.2f}% | {r_cm:7.2f}% | {r_cb:5.1f}% | {r_pw:5.1f}% | {r_e2:5.1f}% | {r_tw:5.1f}%")

# Fused 3-Paradigm OOD Evaluation across ALL 5 OOD Benchmarks
ood_benchmarks = [
    ("OOD_CCMT_Ghana_Verticillium", gh_va, gh_ood),
    ("OOD_SLIF_SriLanka_WiltMildew", sl_va, sl_ood),
    ("OOD_Sylhet_BD_TargetBlack", syf_va, syf_ood),
    ("OOD_UNSEEN_Taiwan_3Diseases", tw_id, tw_ood),
    ("OOD_UNSEEN_FieldPlant_CM", fp_crop_id, fp_crop_ood[:400]),
]
exp_a_ood = {}
for oname, id_recs, od_recs in ood_benchmarks:
    sc_id = {mk: model_ood_scores(mk, *infer_model(mv, id_recs, TFS[mk]["1view"])) for mk, mv in MODELS.items()}
    sc_od = {mk: model_ood_scores(mk, *infer_model(mv, od_recs, TFS[mk]["1view"])) for mk, mv in MODELS.items()}
    y = np.concatenate([np.ones(len(id_recs)), np.zeros(len(od_recs))])
    exp_a_ood[oname] = {}
    for ename, members in [("M1_Swin", ["M1_Swin"]), ("M2_Swin", ["M2_Swin"]), ("M3_DINOv2", ["M3_DINOv2"]),
                           ("M3b_BioCLIP", ["M3b_BioCLIP"]),
                           ("Ens3_3Paradigm_M1M3M3b", ["M1_Swin", "M3_DINOv2", "M3b_BioCLIP"]),
                           ("Ens3_3Paradigm_M2M3M3b", ["M2_Swin", "M3_DINOv2", "M3b_BioCLIP"])]:
        f_msp_id = np.mean([sc_id[m]["msp"] for m in members], axis=0)
        f_msp_od = np.mean([sc_od[m]["msp"] for m in members], axis=0)
        f_mah_id = np.mean([sc_id[m]["mah_z"] for m in members], axis=0)
        f_mah_od = np.mean([sc_od[m]["mah_z"] for m in members], axis=0)
        f_cos_id = np.mean([sc_id[m]["cos_z"] for m in members], axis=0)
        f_cos_od = np.mean([sc_od[m]["cos_z"] for m in members], axis=0)
        f_hyb_id = 0.5 * f_mah_id + 0.5 * f_cos_id
        f_hyb_od = 0.5 * f_mah_od + 0.5 * f_cos_od
        exp_a_ood[oname][ename] = {
            "msp_auroc": round(float(roc_auc_score(y, np.concatenate([f_msp_id, f_msp_od]))), 4),
            "mahal_auroc": round(float(roc_auc_score(y, np.concatenate([f_mah_id, f_mah_od]))), 4),
            "cos_auroc": round(float(roc_auc_score(y, np.concatenate([f_cos_id, f_cos_od]))), 4),
            "hybrid_mah_cos_auroc": round(float(roc_auc_score(y, np.concatenate([f_hyb_id, f_hyb_od]))), 4),
        }

print("\nFUSED 3-PARADIGM OOD UNKNOWN-DISEASE AUROC (5 BENCHMARKS):")
for oname, ov in exp_a_ood.items():
    e3 = ov["Ens3_3Paradigm_M1M3M3b"]
    print(f"  {oname:30s} | 3-Paradigm MSP={e3['msp_auroc']:.4f} | Mahal={e3['mahal_auroc']:.4f} | Cos={e3['cos_auroc']:.4f} | Hybrid={e3['hybrid_mah_cos_auroc']:.4f}")


# ---------------------------------------------------------------------------
# EXPERIMENT B: Framing Ablation (Detection vs Classification Answer!)
# ---------------------------------------------------------------------------
print("\n[4/5] Running Experiment B — Framing Ablation (Full-Frame vs ExG-ROI vs TTA8 vs Oracle Leaf-Box)...")
BEST_3P = ["M1_Swin", "M3_DINOv2", "M3b_BioCLIP"]
framing_sets = {
    "UNSEEN_FieldPlant_CM_Full": fp_full_id,
    "UNSEEN_plan_doc_raw743": pd_raw,
    "VAL_Sylhet_BD_Full": syf_va,
}
exp_b_framing = {}
for fname, recs in framing_sets.items():
    lbls = [r["label"] for r in recs]
    exp_b_framing[fname] = {}
    for mode in ("1view", "exg_1view", "full_plus_exg", "tta8"):
        probs = np.mean([softmax_np(infer_model(MODELS[m], recs, TFS[m][mode])[0]) for m in BEST_3P], axis=0)
        exp_b_framing[fname][mode] = evaluate_probs(probs, lbls)
    # Also attach Oracle Leaf-Box comparison for FieldPlant Cameroon
    if fname == "UNSEEN_FieldPlant_CM_Full":
        exp_b_framing[fname]["oracle_gt_leaf_box_crop"] = exp_a_results["HOLDOUT_FieldPlant_CM_Crop"]["Ens3_3Paradigm_M1M3M3b"]

print("\nEXPERIMENT B — FRAMING ABLATION (3-PARADIGM ENSEMBLE):")
for fname, fdict in exp_b_framing.items():
    print(f"  [{fname}]")
    for mode, mv in fdict.items():
        bl = f" | +Blight={mv['all_with_blight_top1']*100:5.2f}%" if "all_with_blight_top1" in mv else ""
        print(f"    {mode:24s} | Top1={mv['exact_top1']*100:6.2f}% | Top2={mv['exact_top2']*100:6.2f}% | ECE={mv['exact_ece']:.4f}{bl}")


# ---------------------------------------------------------------------------
# EXPERIMENT C: Zero-Label Single-Image Test-Time Adaptation (MEMO)
# ---------------------------------------------------------------------------
print("\nRunning Experiment C — Zero-Label MEMO Single-Image LayerNorm TTA (Cameroon Crop, Full, plan-doc)...")
exp_c_memo = {}
memo_targets = [
    ("FieldPlant_CM_Crop", fp_crop_id),
    ("FieldPlant_CM_Full", fp_full_id),
    ("plan_doc_raw743", pd_raw),
]
for tname, trecs in memo_targets:
    lbls = [r["label"] for r in trecs]
    exp_c_memo[tname] = {}
    for mk, lr_m in [("M3_DINOv2", 5e-4), ("M2_Swin", 3e-4), ("M3b_BioCLIP", 5e-4)]:
        lg_1v, _ = infer_model(MODELS[mk], trecs, TFS[mk]["1view"])
        lg_t8, _ = infer_model(MODELS[mk], trecs, TFS[mk]["tta8"])
        lg_memo1 = run_memo_tta(MODELS[mk], trecs, lr=lr_m, n_steps=1, n_views=8)
        exp_c_memo[tname][f"{mk}_1view"] = evaluate_probs(softmax_np(lg_1v), lbls)
        exp_c_memo[tname][f"{mk}_TTA8"] = evaluate_probs(softmax_np(lg_t8), lbls)
        exp_c_memo[tname][f"{mk}_MEMO1_LN"] = evaluate_probs(softmax_np(lg_memo1), lbls)
    print(f"  [{tname}] DINOv2: 1v={exp_c_memo[tname]['M3_DINOv2_1view']['exact_top1']*100:.2f}% -> TTA8={exp_c_memo[tname]['M3_DINOv2_TTA8']['exact_top1']*100:.2f}% -> MEMO1={exp_c_memo[tname]['M3_DINOv2_MEMO1_LN']['exact_top1']*100:.2f}% | "
          f"SwinM2: 1v={exp_c_memo[tname]['M2_Swin_1view']['exact_top1']*100:.2f}% -> TTA8={exp_c_memo[tname]['M2_Swin_TTA8']['exact_top1']*100:.2f}% -> MEMO1={exp_c_memo[tname]['M2_Swin_MEMO1_LN']['exact_top1']*100:.2f}% | "
          f"BioCLIP: 1v={exp_c_memo[tname]['M3b_BioCLIP_1view']['exact_top1']*100:.2f}% -> TTA8={exp_c_memo[tname]['M3b_BioCLIP_TTA8']['exact_top1']*100:.2f}% -> MEMO1={exp_c_memo[tname]['M3b_BioCLIP_MEMO1_LN']['exact_top1']*100:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# EXPERIMENT D: Real Egyptian Physical Farm RGB-D Greenhouse Stress Test!
# ---------------------------------------------------------------------------
print("\n[5/5] Running Experiment D — Real Egyptian Physical Farm RGB-D Stress Test (25 Robot Crops)...")
egypt_summary = {}
try:
    eg_dir = find_input_dir("egypt-physical-farm-stress-test")
    eg_meta_p = find_file_recursive(eg_dir, "metadata.csv")
    eg_rows = list(csv.DictReader(open(eg_meta_p, "r", encoding="utf-8")))
    eg_recs = []
    for r in eg_rows:
        bn = os.path.basename(r["rel_path"])
        fp = find_file_recursive(eg_dir, bn)
        if fp:
            eg_recs.append({**r, "path": fp, "label": -99})
    print(f"  Loaded {len(eg_recs)} real Egyptian greenhouse robot crops from {eg_dir}")

    eg_probs_by_m = {}
    eg_ood_by_m = {}
    for mk in BEST_3P:
        lg_e, em_e = infer_model(MODELS[mk], eg_recs, TFS[mk]["tta8"])
        eg_probs_by_m[mk] = softmax_np(lg_e)
        eg_ood_by_m[mk] = model_ood_scores(mk, lg_e, em_e)

    eg_prob_ens = np.mean([eg_probs_by_m[m] for m in BEST_3P], axis=0)
    eg_mah_z = np.mean([eg_ood_by_m[m]["mah_z"] for m in BEST_3P], axis=0)
    eg_cos_z = np.mean([eg_ood_by_m[m]["cos_z"] for m in BEST_3P], axis=0)
    eg_hyb = 0.5 * eg_mah_z + 0.5 * eg_cos_z
    eg_msp = eg_prob_ens.max(axis=1)

    # Separate close-up real leaves (1) vs far/background greenhouse false positives (0)
    is_leaf = np.array([1 if r["group"] == "closeup_leaf" else 0 for r in eg_recs])
    is_far_bg = np.array([1 if (float(r["smooth_Z_cm"] or 0) > 60.0) else 0 for r in eg_recs])
    auroc_all_fp = {
        "msp_auroc": round(float(roc_auc_score(is_leaf, eg_msp)), 4),
        "mahal_auroc": round(float(roc_auc_score(is_leaf, eg_mah_z)), 4),
        "cos_auroc": round(float(roc_auc_score(is_leaf, eg_cos_z)), 4),
        "hybrid_auroc": round(float(roc_auc_score(is_leaf, eg_hyb)), 4),
    }

    # Save CSV predictions & build 25-crop visual contact sheet PNG
    out_eg_rows = []
    for i, r in enumerate(eg_recs):
        ord_i = np.argsort(-eg_prob_ens[i])
        top1_c, top1_p = CLASSES_ORDER[ord_i[0]], float(eg_prob_ens[i, ord_i[0]])
        top2_c, top2_p = CLASSES_ORDER[ord_i[1]], float(eg_prob_ens[i, ord_i[1]])
        z_val = float(r["smooth_Z_cm"] or -1)
        gate = "REJECT_DEPTH_Z>45" if z_val > 45.0 else ("REJECT_OOD_LOWCONF" if (eg_hyb[i] < -1.5 or top1_p < 0.45) else "ACCEPT")
        out_eg_rows.append({
            "file": os.path.basename(r["path"]), "group": r["group"], "video": r["source_video"],
            "track_id": r["track_id"], "Z_cm": r["smooth_Z_cm"], "status": r["track_status"],
            "robot_pred": r["robot_detector_pred"], "robot_conf": r["robot_detector_conf"],
            "ens3_top1": top1_c, "ens3_p1": round(top1_p, 4),
            "ens3_top2": top2_c, "ens3_p2": round(top2_p, 4),
            "ood_mah_z": round(float(eg_mah_z[i]), 3), "ood_cos_z": round(float(eg_cos_z[i]), 3),
            "gate_decision": gate,
        })
    with open("stage_m4_egypt_farm_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_eg_rows[0].keys()))
        w.writeheader(); w.writerows(out_eg_rows)

    # Render 5x5 diagnostic contact sheet PNG
    cols = 5
    rows_n = math.ceil(len(eg_recs) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(20, 4.2 * rows_n))
    axes = np.atleast_2d(axes)
    for idx in range(rows_n * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        if idx >= len(eg_recs): continue
        r = eg_recs[idx]
        er = out_eg_rows[idx]
        im = Image.open(r["path"]).convert("RGB")
        ax.imshow(im)
        color = "#d62728" if er["group"] == "far_background_fp" else "#1b7837"
        ax.set_title(
            f"[{er['group'][:5].upper()} Z={er['Z_cm']}cm] Bot:{er['robot_pred']}({er['robot_conf']})\n"
            f"3P: {SHORT_NAMES[CLS_TO_IDX[er['ens3_top1']]]} {er['ens3_p1']*100:.0f}% / {SHORT_NAMES[CLS_TO_IDX[er['ens3_top2']]]} {er['ens3_p2']*100:.0f}%\n"
            f"OODz={er['ood_mah_z']:+.1f} | {er['gate_decision']}",
            fontsize=8.2, color=color, fontweight="bold",
        )
    plt.suptitle("Stage M4 — Real Egyptian RGB-D Greenhouse Stress Test (3-Paradigm Zero-Leakage Ensemble + Depth/OOD Gate)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("stage_m4_egypt_farm_contact_sheet.png", dpi=135)
    plt.close(fig)

    egypt_summary = {
        "n_total": len(eg_recs),
        "n_closeup_leaf": int(is_leaf.sum()),
        "n_far_background_fp": int((1 - is_leaf).sum()),
        "closeup_vs_fp_ood_auroc": auroc_all_fp,
        "closeup_mean_conf": round(float(eg_msp[is_leaf == 1].mean()), 4),
        "fp_mean_conf": round(float(eg_msp[is_leaf == 0].mean()), 4),
        "closeup_mean_mah_z": round(float(eg_mah_z[is_leaf == 1].mean()), 4),
        "fp_mean_mah_z": round(float(eg_mah_z[is_leaf == 0].mean()), 4),
        "far_z60_crops_mah_z": [round(float(eg_mah_z[i]), 3) for i in range(len(eg_recs)) if is_far_bg[i] == 1],
        "far_z60_crops_msp": [round(float(eg_msp[i]), 3) for i in range(len(eg_recs)) if is_far_bg[i] == 1],
    }
    print(f"  Egypt Stress Test OOD Separation (closeup vs non-frozen/far FP): {auroc_all_fp}")
    print(f"  Far Z>60cm greenhouse-tunnel crops: MSP={egypt_summary['far_z60_crops_msp']}, MahZ={egypt_summary['far_z60_crops_mah_z']}")
except Exception as e:
    print(f"  [WARN] Egypt stress test skipped/failed: {e}")
    egypt_summary = {"error": str(e)}

# Save Master Stage M4 Summary JSON
summary = {
    "stage": "stage_m4_framing_memo_3paradigm_egypt_eval",
    "runtime_sec": round(time.time() - T0, 1),
    "exp_a_5region_summary": summary_5r,
    "exp_a_holdout_details": exp_a_results,
    "exp_a_conformal_prediction": conformal_results,
    "exp_a_fused_ood_5bench": exp_a_ood,
    "exp_b_framing_ablation": exp_b_framing,
    "exp_c_memo_tta": exp_c_memo,
    "exp_d_egypt_physical_farm": egypt_summary,
}
with open("stage_m4_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nStage M4 COMPLETE in {time.time()-T0:.1f}s! Saved stage_m4_summary.json & contact sheet.")
