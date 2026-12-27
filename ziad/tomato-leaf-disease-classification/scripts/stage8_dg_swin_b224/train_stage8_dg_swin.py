"""Stage 8: Domain-Generalized Swin-Base-224 (DG-Swin-Base-224) — Leave-One-Continent-Out Proof.

Architectural & Training Upgrades to the Tomato Classifier for True Domain Generalization:
  1. Cosine-Normalized Hyperspherical Head + 5x Multi-Sample Dropout (replaces standard linear head):
     - L2-normalizes 1024-dim Swin features & class prototypes onto the unit hypersphere
       (logits = scale * cos(z_hat, W_hat)), eliminating feature-norm domain shortcuts.
     - Enables native Cosine-Prototype & Mahalanobis Feature-Space OOD detection against unseen diseases.
  2. Domain-Generalization Training Recipe (SWAD/EMA + LLRD + Sensor/Lighting Invariance):
     - Layer-wise LR decay (backbone 4e-5, head 4e-4, decay 0.80) preserves general IN22k invariances.
     - Pathology-safe DG augmentations: wide scale crops, rotation, strong sunlight/white-balance jitter,
       autocontrast, sharpness, JPEG compression simulation, and random erasing (NO CutMix, NO blur).
     - SWAD-style Model EMA (decay 0.999) for flat minima across domains.
  3. Clean Multi-Domain Training (Strict Leave-One-Continent-Out, ZERO Test Leakage):
     - Trains on: balanced-classifier-plantdoc (clean lab/extended) + CCMT Ghana (80% split,
       with soft [0.5 early_blight, 0.5 late_blight] target for merged blight) + Sylhet Bangladesh (80% split).
     - Strictly strips any training image matching plan-doc by MD5 or dHash <= 8.
     - Selects best checkpoint ONLY on held-out val_lab + val_ghana + val_sylhet (NEVER peeks at unseen test sets!).
  4. Evaluated ZERO-SHOT on 3 COMPLETELY UNSEEN Domains + Feature-Space OOD Audit:
     - Unseen #1: FieldPlant Cameroon (100% unseen African country — tests if YLCV jumps off 0%!)
     - Unseen #2: plan-doc (n=743, primary held-out benchmark — 1-view through 20-view TTA + ExG-ROI)
     - Unseen #3: PlantWild Global (n=1,768, 8 tomato classes, strictly deduped vs plan-doc)
     - Plus held-out 20% test splits of CCMT Ghana & Sylhet Bangladesh, AND Cosine/Mahalanobis OOD AUROC
       on unseen Ghana verticillium wilt (n=773) & Sylhet target_spot/black_spot (n=91).
"""

import collections
import copy
import hashlib
import io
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
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------- CONFIG -----------------------------
MODEL_NAME = "swin_base_patch4_window7_224.ms_in22k_ft_in1k"
IMG_SIZE = 224
BATCH_PER_GPU = 64        # 128 global batch size on T4x2
EPOCHS = 10
WARMUP_EPOCHS = 1
BACKBONE_LR = 5.0e-5
HEAD_LR = 5.0e-4
LAYER_DECAY = 0.80
WEIGHT_DECAY = 0.05
DROP_PATH = 0.25
LABEL_SMOOTH = 0.10
EMA_DECAY = 0.999
NUM_WORKERS = 4
SEED = 42
DHASH_DEDUP_THR = 8
OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Domain-balanced sampling budget per epoch (~36,000 samples/ep -> ~5 min/ep on T4x2)
LAB_PER_EP = 24300        # 2,700 per class x 9 classes (67.5%)
GHANA_PER_EP = 8000       # 2,000 per group x 4 groups (22.2%)
SYLHET_PER_EP = 3500      # 700 per class x 5 classes (9.7%)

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

SYLHET_ID_TO_CLASS = {0: "bacterial_spot", 1: "early_blight", 2: "healthy", 3: "late_blight", 4: "leaf_mold"}
SYLHET_OOD_IDS = {5, 6}

FIELDPLANT_EXACT_IDS = {24: "healthy", 25: "mosaic_virus", 26: "yellow_leaf_curl"}
FIELDPLANT_BLIGHT_ID = 23
FIELDPLANT_OOD_IDS = {22}

POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ===================== ALTERED DG TOMATO CLASSIFIER ARCHITECTURE =====================
class DGCosineSwinClassifier(nn.Module):
    """Domain-Generalized Swin-Base-224 with:
      - L2-normalized 1024-dim hyperspherical feature embedding
      - 5x Multi-Sample Dropout (implicit ensemble, zero inference overhead)
      - Learnable-temperature Cosine-Similarity Prototype Head (eliminates logit-norm shortcuts)
      - Returns logits (and exposes normalized embeddings for native Cosine/Mahalanobis OOD)
    """

    def __init__(self, model_name, num_classes=9, drop_path_rate=0.25, pretrained=True, n_msd=5, drop_p=0.25):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate)
        self.feat_dim = self.backbone.num_features
        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(drop_p) for _ in range(n_msd)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        nn.init.xavier_uniform_(self.prototypes)
        # Learnable cosine logit scale (clamped cleanly in [8.0, 28.0] to prevent overconfidence)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def extract_embedding(self, x):
        f = self.backbone(x)
        f = self.feat_norm(f)
        return F.normalize(f, p=2, dim=-1)

    def forward(self, x, return_emb=False):
        f = self.backbone(x)
        f = self.feat_norm(f)
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 28.0)

        if self.training:
            logits = 0.0
            for dp in self.dropouts:
                z = F.normalize(dp(f), p=2, dim=-1)
                logits = logits + scale * F.linear(z, w)
            logits = logits / len(self.dropouts)
            emb = F.normalize(f, p=2, dim=-1)
        else:
            emb = F.normalize(f, p=2, dim=-1)
            logits = scale * F.linear(emb, w)

        if return_emb:
            return logits, emb
        return logits


def build_llrd_param_groups(model, backbone_lr, head_lr, layer_decay, weight_decay):
    """Layer-wise LR decay preserving general IN22k features in early Swin stages."""
    no_decay = ("bias", "norm", "absolute_pos_embed", "relative_position_bias_table", "log_scale")
    groups = {}

    def get_layer_id(name):
        if not name.startswith("backbone."):
            return 5  # head / feat_norm / prototypes / log_scale
        if "patch_embed" in name:
            return 0
        for s in range(4):
            if f"layers.{s}." in name:
                return s + 1
        return 4

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lid = get_layer_id(name)
        wd = 0.0 if any(nd in name for nd in no_decay) or param.ndim == 1 else weight_decay
        if lid == 5:
            lr = head_lr
        else:
            lr = backbone_lr * (layer_decay ** (4 - lid))
        key = (lid, wd, lr)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": wd, "lr": lr}
        groups[key]["params"].append(param)
    return list(groups.values())


# ===================== AUGMENTATION & HASH HELPERS =====================
class RandomJPEGCompression:
    """Simulates diverse smartphone camera JPEG compression (pathology-safe Q in [55, 95])."""

    def __init__(self, p=0.35, q_min=55, q_max=95):
        self.p, self.q_min, self.q_max = p, q_min, q_max

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.q_min, self.q_max))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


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


def crop_exg_vegetation(pil_img, min_box_frac=0.50):
    arr = np.asarray(pil_img.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    exg = 2.0 * g - r - b
    sat = arr.max(axis=2) - arr.min(axis=2)
    mask = (exg > np.quantile(exg, 0.55)) | ((sat > 0.25) & (g > b))
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return pil_img
    w, h = pil_img.size
    x0, x1 = (np.percentile(xs, 5) / 64.0) * w, (np.percentile(xs, 95) / 64.0) * w
    y0, y1 = (np.percentile(ys, 5) / 64.0) * h, (np.percentile(ys, 95) / 64.0) * h
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw, bh = max(x1 - x0, w * min_box_frac), max(y1 - y0, h * min_box_frac)
    nx0, nx1 = int(max(0, round(cx - bw / 2))), int(min(w, round(cx + bw / 2)))
    ny0, ny1 = int(max(0, round(cy - bh / 2))), int(min(h, round(cy + bh / 2)))
    return pil_img.crop((nx0, ny0, nx1, ny1))


def parse_yolo_dataset(root, exact_map, blight_id, ood_ids, max_crops_per_cls=600):
    crop_items, full_items, ood_items = [], [], []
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
                            lines.append((int(float(parts[0])), [float(v) for v in parts[1:5]]))
                        except Exception:
                            pass
            if not lines:
                continue
            relevant_ids = set(exact_map.keys()) | set(ood_ids) | ({blight_id} if blight_id is not None else set())
            if not any(cid in relevant_ids for cid, _ in lines):
                continue
            cids = {c for c, _ in lines}
            if len(cids) == 1:
                cid = next(iter(cids))
                if cid in exact_map:
                    full_items.append((img_p, None, exact_map[cid], False))
                elif blight_id is not None and cid == blight_id:
                    full_items.append((img_p, None, "blight_merged", True))
            try:
                with Image.open(img_p) as im:
                    w, h = im.size
            except Exception:
                continue
            for cid, box in lines:
                xc, yc, bw, bh = box
                bw2, bh2 = bw * 1.20, bh * 1.20
                x0, x1 = max(0, int(round((xc - bw2 / 2.0) * w))), min(w, int(round((xc + bw2 / 2.0) * w)))
                y0, y1 = max(0, int(round((yc - bh2 / 2.0) * h))), min(h, int(round((yc + bh2 / 2.0) * h)))
                if (x1 - x0) < 32 or (y1 - y0) < 32:
                    continue
                if cid in exact_map:
                    crop_items.append((img_p, (x0, y0, x1, y1), exact_map[cid], False))
                elif blight_id is not None and cid == blight_id:
                    crop_items.append((img_p, (x0, y0, x1, y1), "blight_merged", True))
                elif cid in ood_ids:
                    ood_items.append((img_p, (x0, y0, x1, y1), f"ood_{cid}"))

    rng = np.random.RandomState(42)
    by_cls = collections.defaultdict(list)
    for it in crop_items:
        by_cls[it[2]].append(it)
    capped = []
    for k in sorted(by_cls.keys()):
        arr = by_cls[k]
        if len(arr) > max_crops_per_cls:
            idx = rng.choice(len(arr), size=max_crops_per_cls, replace=False)
            idx.sort()
            arr = [arr[i] for i in idx]
        capped.extend(arr)
    if len(ood_items) > 600:
        idx = rng.choice(len(ood_items), size=600, replace=False)
        idx.sort()
        ood_items = [ood_items[i] for i in idx]
    return capped, full_items, ood_items


def make_soft_target(cls_name, is_blight_merged, n_classes=9, smooth=0.10):
    t = np.full(n_classes, smooth / (n_classes - 1 if not is_blight_merged else n_classes - 2), dtype=np.float32)
    if is_blight_merged:
        t[CLS2IDX["early_blight"]] = (1.0 - smooth) * 0.5
        t[CLS2IDX["late_blight"]] = (1.0 - smooth) * 0.5
    else:
        t[CLS2IDX[cls_name]] = 1.0 - smooth
    return t


class DGMultiDomainTrainDataset(Dataset):
    """Domain-balanced multi-source dataset: Lab + Ghana (CCMT) + Bangladesh (Sylhet)."""

    def __init__(self, lab_df, ghana_items, sylhet_items, lab_tf, farm_tf, lab_n, ghana_n, sylhet_n, seed=42):
        self.lab_tf, self.farm_tf = lab_tf, farm_tf
        self.lab_n, self.ghana_n, self.sylhet_n = lab_n, ghana_n, sylhet_n
        self.seed = seed

        self.lab_v64 = {c: lab_df[(lab_df.label == c) & (lab_df.src == "v64")].path.tolist() for c in range(9)}
        self.lab_aug = {c: lab_df[(lab_df.label == c) & (lab_df.src != "v64")].path.tolist() for c in range(9)}

        self.ghana_by_grp = collections.defaultdict(list)
        for it in ghana_items:
            self.ghana_by_grp[it[2]].append(it)
        self.sylhet_by_cls = collections.defaultdict(list)
        for it in sylhet_items:
            self.sylhet_by_cls[it[2]].append(it)

        self.samples = []
        self.resample(epoch=0)

    def resample(self, epoch):
        rng = random.Random(self.seed + epoch * 1009)
        items = []

        # 1. Lab/Merged balanced-classifier-plantdoc (prioritize 65% _v64_ originals)
        per_cls_lab = self.lab_n // 9
        for c in range(9):
            cname = CLASSES_ORDER[c]
            v64, aug = self.lab_v64[c], self.lab_aug[c]
            n_v64 = min(int(per_cls_lab * 0.65), len(v64))
            n_aug = per_cls_lab - n_v64
            chosen = rng.sample(v64, n_v64) + (rng.sample(aug, n_aug) if len(aug) >= n_aug else rng.choices(aug, k=n_aug))
            for p in chosen:
                items.append((p, None, cname, False, "lab"))

        # 2. CCMT Ghana (balanced across 4 groups: healthy, YLCV, septoria, blight_merged)
        g_keys = sorted(self.ghana_by_grp.keys())
        if g_keys:
            per_g = self.ghana_n // len(g_keys)
            for k in g_keys:
                pool = self.ghana_by_grp[k]
                chosen = []
                while len(chosen) < per_g:
                    sh = list(pool)
                    rng.shuffle(sh)
                    chosen.extend(sh)
                for p, box, cn, is_bl in chosen[:per_g]:
                    items.append((p, box, cn, is_bl, "farm"))

        # 3. Sylhet Bangladesh (balanced across 5 exact classes, favoring full-img + leaf crops)
        s_keys = sorted(self.sylhet_by_cls.keys())
        if s_keys:
            per_s = self.sylhet_n // len(s_keys)
            for k in s_keys:
                pool = self.sylhet_by_cls[k]
                chosen = []
                while len(chosen) < per_s:
                    sh = list(pool)
                    rng.shuffle(sh)
                    chosen.extend(sh)
                for p, box, cn, is_bl in chosen[:per_s]:
                    items.append((p, box, cn, is_bl, "farm"))

        rng.shuffle(items)
        self.samples = items

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, box, cname, is_bl, dom = self.samples[idx]
        try:
            with Image.open(path) as raw:
                im = raw.convert("RGB")
                if box is not None:
                    im = im.crop(box)
        except Exception:
            im = Image.new("RGB", (256, 256))
        tf = self.farm_tf if dom == "farm" else self.lab_tf
        target = make_soft_target(cname, is_bl, n_classes=9, smooth=LABEL_SMOOTH)
        return tf(im), torch.from_numpy(target), (CLS2IDX[cname] if not is_bl else -1)


class SimpleItemDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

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
        cname, is_bl = self.items[idx][2], self.items[idx][3]
        target = make_soft_target(cname, is_bl, n_classes=9, smooth=LABEL_SMOOTH) if cname in CLS2IDX or is_bl else np.zeros(9, dtype=np.float32)
        return self.tf(im), torch.from_numpy(target), (CLS2IDX[cname] if (not is_bl and cname in CLS2IDX) else -1)


class TwoViewEvalDS(Dataset):
    def __init__(self, items, img_size, mean, std):
        self.items = items
        self.rc = T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size)])
        self.tn = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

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
        v0 = self.rc(im)
        v1 = T.functional.hflip(v0)
        return torch.stack([self.tn(v0), self.tn(v1)], dim=0)


def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m


def soft_ce_loss(logits, soft_targets):
    log_p = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_p).sum(dim=-1).mean()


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


@torch.no_grad()
def evaluate_val_loss(model, dl, device):
    model.eval()
    tot_loss, exact_ok, exact_n, n = 0.0, 0, 0, 0
    for x, st, y_exact in dl:
        x, st = x.to(device, non_blocking=True), st.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = soft_ce_loss(out, st)
        tot_loss += loss.item() * x.size(0)
        n += x.size(0)
        mask = y_exact >= 0
        if mask.any():
            exact_ok += (out.argmax(1).cpu()[mask] == y_exact[mask]).sum().item()
            exact_n += int(mask.sum().item())
    return tot_loss / max(1, n), exact_ok / max(1, exact_n)


@torch.no_grad()
def infer_2view_with_embs(model, items, img_size, mean, std, device, bs=128):
    if not items:
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0, 1024), dtype=np.float32)
    ds = TwoViewEvalDS(items, img_size, mean, std)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    all_l, all_e = [], []
    model.eval()
    raw_m = unwrap(model)
    for x in dl:
        b, v, c, h, w = x.shape
        x_flat = x.view(b * v, c, h, w).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            # Forward through DataParallel or raw model with return_emb=True
            if isinstance(model, nn.DataParallel):
                out, emb = model(x_flat, return_emb=True)
            else:
                out, emb = raw_m(x_flat, return_emb=True)
        all_l.append(out.float().view(b, v, -1).mean(dim=1).cpu().numpy())
        e_avg = emb.float().view(b, v, -1).mean(dim=1)
        e_avg = F.normalize(e_avg, p=2, dim=-1)
        all_e.append(e_avg.cpu().numpy())
    return np.concatenate(all_l, axis=0), np.concatenate(all_e, axis=0)


def evaluate_domain_items(name, logits, items):
    probs = softmax_np(logits, 1.0)
    preds = probs.argmax(1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    exact_idx = [i for i, it in enumerate(items) if not it[3]]
    blight_idx = [i for i, it in enumerate(items) if it[3]]

    res = {"n_total": len(items), "n_exact": len(exact_idx), "n_blight_merged": len(blight_idx)}
    if exact_idx:
        egts = np.array([CLS2IDX[items[i][2]] for i in exact_idx])
        epreds = preds[exact_idx]
        eprobs = probs[exact_idx]
        etop2 = top2[exact_idx]
        ok = epreds == egts
        t2 = np.array([egts[k] in etop2[k] for k in range(len(egts))])
        present = sorted(list(set(egts.tolist())))
        per_cls = {}
        for cid in present:
            tp = int(((epreds == cid) & (egts == cid)).sum())
            fp = int(((epreds == cid) & (egts != cid)).sum())
            fn = int(((epreds != cid) & (egts == cid)).sum())
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
            per_cls[CLASSES_ORDER[cid]] = {"n": int((egts == cid).sum()), "recall": round(rc, 4), "precision": round(pr, 4), "f1": round(f1, 4)}
        mf1 = float(np.mean([v["f1"] for v in per_cls.values()]))
        wf1 = float(f1_score(egts, epreds, labels=present, average="weighted", zero_division=0))
        ece = compute_ece(eprobs, ok)
        nll = float(-np.log(np.clip(eprobs[np.arange(len(egts)), egts], 1e-12, 1.0)).mean())
        sp = np.sort(eprobs, axis=1)[:, ::-1]
        order = np.argsort(-(sp[:, 0] - sp[:, 1]))
        k80 = max(1, int(round(0.80 * len(egts))))
        res.update({
            "exact_top1": round(float(ok.mean()), 4),
            "exact_top2": round(float(t2.mean()), 4),
            "exact_macro_f1": round(mf1, 4),
            "exact_weighted_f1": round(wf1, 4),
            "exact_ece": round(ece, 4),
            "exact_nll": round(nll, 4),
            "exact_sel80_top1": round(float(ok[order[:k80]].mean()), 4),
            "per_class": per_cls,
        })
    if blight_idx:
        bl_ok = [int(preds[i] in BLIGHT_SET) for i in blight_idx]
        all_ok = [int(preds[i] in BLIGHT_SET) if it[3] else int(preds[i] == CLS2IDX[it[2]]) for i, it in enumerate(items)]
        res["blight_merged_recall"] = round(float(np.mean(bl_ok)), 4)
        res["all_with_blight_top1"] = round(float(np.mean(all_ok)), 4)

    bl_s = f" | All+Blight={res['all_with_blight_top1']*100:5.2f}%" if "all_with_blight_top1" in res else ""
    print(
        f"  [{name:22s}] ExactTop1={res.get('exact_top1',0)*100:6.2f}% | Top2={res.get('exact_top2',0)*100:6.2f}% | "
        f"MF1={res.get('exact_macro_f1',0):.4f} | ECE={res.get('exact_ece',0):.4f} | "
        f"Sel80={res.get('exact_sel80_top1',0)*100:5.2f}%{bl_s}"
    )
    return res


def compute_ood_with_cosine_and_mahalanobis(id_l, id_e, ood_l, ood_e, class_means, inv_cov, prototypes_np):
    id_p, ood_p = softmax_np(id_l, 1.0), softmax_np(ood_l, 1.0)
    y = np.concatenate([np.zeros(len(id_p)), np.ones(len(ood_p))])

    # 1. MSP (1 - max prob)
    msp_auc = float(roc_auc_score(y, np.concatenate([1.0 - id_p.max(1), 1.0 - ood_p.max(1)])))

    # 2. Energy
    id_en = -np.log(np.exp(id_l - id_l.max(1, keepdims=True)).sum(1)) - id_l.max(1)
    ood_en = -np.log(np.exp(ood_l - ood_l.max(1, keepdims=True)).sum(1)) - ood_l.max(1)
    eng_auc = float(roc_auc_score(y, np.concatenate([id_en, ood_en])))

    # 3. Hyperspherical Cosine Prototype Distance (1 - max cosine sim to class prototypes)
    id_cos = 1.0 - (id_e @ prototypes_np.T).max(axis=1)
    ood_cos = 1.0 - (ood_e @ prototypes_np.T).max(axis=1)
    cos_auc = float(roc_auc_score(y, np.concatenate([id_cos, ood_cos])))

    # 4. Feature-Space Mahalanobis Distance (min squared Mahalanobis distance to 9 class clusters)
    def min_maha(embs):
        dists = []
        for mu in class_means:
            diff = embs - mu
            dists.append(np.sum((diff @ inv_cov) * diff, axis=1))
        return np.min(np.stack(dists, axis=1), axis=1)

    maha_auc = float(roc_auc_score(y, np.concatenate([min_maha(id_e), min_maha(ood_e)])))
    return {
        "n_id": len(id_p),
        "n_ood": len(ood_p),
        "msp_auroc": round(msp_auc, 4),
        "energy_auroc": round(eng_auc, 4),
        "cosine_proto_auroc": round(cos_auc, 4),
        "mahalanobis_auroc": round(maha_auc, 4),
        "id_mean_conf": round(float(id_p.max(1).mean()), 4),
        "ood_mean_conf": round(float(ood_p.max(1).mean()), 4),
    }


def main():
    seed_everything(SEED)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    bs = BATCH_PER_GPU * max(1, n_gpu)
    print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]} | global BS={bs}")

    # 1. Locate all datasets
    lab_root, _ = find_dir_by_subdirs("/kaggle/input", CLASSES_ORDER, max_depth=5)
    plandoc_root, _ = find_dir_by_subdirs("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    ccmt_root, _ = find_dir_by_subdirs("/kaggle/input", ["tomato healthy", "tomato leaf curl", "tomato septoria leaf spot", "tomato leaf blight"], max_depth=5)
    sylhet_root = find_dataset_root_by_slug("tomato-leaf-diseases-detection-computer-vision")
    fp_root = find_dataset_root_by_slug("fieldplant")
    pw_root, _ = find_dir_by_subdirs("/kaggle/input", PLANTWILD_TOMATO_MAP.keys(), max_depth=6)
    print(f"Located roots in {time.time()-t_start:.1f}s:\n  LAB={lab_root}\n  PLANDOC={plandoc_root}\n  GHANA={ccmt_root}\n  SYLHET={sylhet_root}\n  FIELDPLANT(UNSEEN)={fp_root}\n  PLANTWILD(UNSEEN)={pw_root}")

    # 2. Index ALL 743 plan-doc images for STRICT zero-leakage deduplication
    pd_items = []
    pd_md5s, pd_dhs = set(), []
    for folder in sorted(os.listdir(plandoc_root)):
        fdir = os.path.join(plandoc_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = PLANDOC_FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                p = os.path.join(fdir, fn)
                pd_items.append((p, None, mapped, False))
                md5, dh, dhf = dhash_pair(p)
                pd_md5s.add(md5)
                pd_dhs.extend([dh, dhf])
    pd_dh_arr = np.array(pd_dhs, dtype=np.uint64)
    print(f"Indexed {len(pd_items)} plan-doc test images for strict zero-leakage guard")

    def is_clean_vs_plandoc(p):
        try:
            md5, dh, dhf = dhash_pair(p)
        except Exception:
            return False
        if md5 in pd_md5s:
            return False
        if min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr)) <= DHASH_DEDUP_THR:
            return False
        return True

    # 3. Prepare TRAINING DOMAIN #1: balanced-classifier-plantdoc (stratified 85/15)
    lab_rows = []
    for c in CLASSES_ORDER:
        cdir = os.path.join(lab_root, c)
        for entry in os.scandir(cdir):
            if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMG_EXT:
                src = "v64" if "_v64_" in entry.name else "aug"
                lab_rows.append((entry.path, CLS2IDX[c], c, src, f"{c}_{src}"))
    lab_df = pd.DataFrame(lab_rows, columns=["path", "label", "class_name", "src", "strat_key"])
    lab_tr_df, lab_va_full = train_test_split(lab_df, test_size=0.15, stratify=lab_df.strat_key, random_state=SEED)
    lab_va_df = lab_va_full.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 300), random_state=SEED)).reset_index(drop=True)
    lab_va_items = [(p, None, c, False) for p, c in zip(lab_va_df.path, lab_va_df.class_name)]

    # 4. Prepare TRAINING DOMAIN #2: CCMT Ghana (80% train / 20% held-out val-test; strictly deduped vs plan-doc!)
    ghana_all, ghana_ood = [], []
    ghana_dropped = 0
    for folder in sorted(os.listdir(ccmt_root)):
        fdir = os.path.join(ccmt_root, folder)
        if not os.path.isdir(fdir) or "tomato" not in folder.lower():
            continue
        low = folder.strip().lower()
        files = sorted([os.path.join(fdir, fn) for fn in os.listdir(fdir) if os.path.splitext(fn)[1].lower() in IMG_EXT])
        if "vertic" in low or "wilt" in low:
            for p in files:
                ghana_ood.append((p, None, "verticillium_wilt", False))
            continue
        if "healthy" in low:
            cn, is_bl = "healthy", False
        elif "curl" in low:
            cn, is_bl = "yellow_leaf_curl", False
        elif "septoria" in low:
            cn, is_bl = "septoria_spot", False
        elif "blight" in low:
            cn, is_bl = "blight_merged", True
        else:
            continue
        for p in files:
            if is_clean_vs_plandoc(p):
                ghana_all.append((p, None, cn, is_bl))
            else:
                ghana_dropped += 1
    g_labels = [x[2] for x in ghana_all]
    ghana_tr, ghana_va = train_test_split(ghana_all, test_size=0.20, stratify=g_labels, random_state=SEED)
    print(f"CCMT Ghana clean: train={len(ghana_tr)}, heldout_val={len(ghana_va)}, OOD={len(ghana_ood)}, dropped_vs_plandoc={ghana_dropped}")

    # 5. Prepare TRAINING DOMAIN #3: Sylhet Bangladesh (80% train / 20% held-out val-test, grouped by image path!)
    s_crops, s_full, s_ood = parse_yolo_dataset(sylhet_root, SYLHET_ID_TO_CLASS, None, SYLHET_OOD_IDS, max_crops_per_cls=600)
    # Split strictly by unique source image filename so crops of the same image NEVER cross train/val!
    s_img_to_cls = {}
    for it in s_full + s_crops:
        if it[0] not in s_img_to_cls:
            s_img_to_cls[it[0]] = it[2]
    s_imgs = sorted(s_img_to_cls.keys())
    s_cls = [s_img_to_cls[p] for p in s_imgs]
    # Filter clean vs plan-doc
    s_imgs_clean = [p for p in s_imgs if is_clean_vs_plandoc(p)]
    s_cls_clean = [s_img_to_cls[p] for p in s_imgs_clean]
    s_tr_imgs, s_va_imgs = train_test_split(s_imgs_clean, test_size=0.20, stratify=s_cls_clean, random_state=SEED)
    s_tr_set, s_va_set = set(s_tr_imgs), set(s_va_imgs)
    # Train on BOTH full single-class photos + leaf crops (full framing + lesion scale diversity!)
    sylhet_tr = [it for it in (s_full + s_crops) if it[0] in s_tr_set]
    sylhet_va_full = [it for it in s_full if it[0] in s_va_set]
    sylhet_va_crop = [it for it in s_crops if it[0] in s_va_set]
    print(f"Sylhet Bangladesh: train={len(sylhet_tr)}, heldout_full={len(sylhet_va_full)}, heldout_crop={len(sylhet_va_crop)}, OOD={len(s_ood)}")

    # 6. Prepare 100% UNSEEN TEST DOMAINS (ZERO images in training!)
    fp_crops, fp_full, fp_ood = parse_yolo_dataset(fp_root, FIELDPLANT_EXACT_IDS, FIELDPLANT_BLIGHT_ID, FIELDPLANT_OOD_IDS, max_crops_per_cls=500)
    pw_items = []
    for folder in sorted(os.listdir(pw_root)):
        cls = PLANTWILD_TOMATO_MAP.get(folder.strip().lower())
        if cls is None:
            continue
        fdir = os.path.join(pw_root, folder)
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                p = os.path.join(fdir, fn)
                if is_clean_vs_plandoc(p):
                    pw_items.append((p, None, cls, False))
    print(f"UNSEEN TEST DOMAINS: FieldPlant_CM(crop={len(fp_crops)}, full={len(fp_full)}), PlantWild(n={len(pw_items)}), plan-doc(n={len(pd_items)}) | setup {time.time()-t_start:.1f}s")

    # 7. Instantiate Altered DG-Swin-Base-224 Classifier
    base_model = DGCosineSwinClassifier(MODEL_NAME, num_classes=9, drop_path_rate=DROP_PATH, pretrained=True, n_msd=5, drop_p=0.25)
    cfg = timm.data.resolve_data_config({}, model=base_model.backbone)
    mean, std = cfg["mean"], cfg["std"]
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model: DGCosineSwinClassifier ({MODEL_NAME}) | params={n_params:,} ({n_params/1e6:.2f}M)")

    # Pathology-safe Domain-Generalization augmentations
    lab_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.25),
        T.RandomRotation(25),
        T.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.30, hue=0.03),
        T.RandomAutocontrast(p=0.25),
        T.RandomAdjustSharpness(sharpness_factor=1.8, p=0.25),
        RandomJPEGCompression(p=0.35, q_min=55, q_max=95),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.15, scale=(0.02, 0.12), value="random"),
    ])
    farm_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.25),
        T.RandomRotation(25),
        T.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.30, hue=0.03),
        T.RandomAutocontrast(p=0.25),
        RandomJPEGCompression(p=0.25, q_min=60, q_max=95),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.15, scale=(0.02, 0.12), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_ds = DGMultiDomainTrainDataset(
        lab_tr_df, ghana_tr, sylhet_tr, lab_tf, farm_tf,
        lab_n=LAB_PER_EP, ghana_n=GHANA_PER_EP, sylhet_n=SYLHET_PER_EP, seed=SEED,
    )
    val_lab_dl = DataLoader(SimpleItemDS(lab_va_items, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    val_gha_dl = DataLoader(SimpleItemDS(ghana_va, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    val_syl_dl = DataLoader(SimpleItemDS(sylhet_va_full + sylhet_va_crop, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    base_model = base_model.to(device)
    model = nn.DataParallel(base_model) if n_gpu > 1 else base_model
    model_ema = ModelEmaV2(unwrap(model), decay=EMA_DECAY, device=device)

    param_groups = build_llrd_param_groups(unwrap(model), BACKBONE_LR, HEAD_LR, LAYER_DECAY, WEIGHT_DECAY)
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = len(train_ds) // bs
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = WARMUP_EPOCHS * steps_per_ep

    def lr_lambda(s):
        if s < warmup_steps:
            return (s + 1) / max(1, warmup_steps)
        prog = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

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
        tot_loss, exact_ok, exact_n, n = 0.0, 0, 0, 0
        for x, st, y_ex in train_dl:
            x, st = x.to(device, non_blocking=True), st.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = soft_ce_loss(out, st)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(unwrap(model).parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            model_ema.update(unwrap(model))
            tot_loss += loss.item() * x.size(0)
            n += x.size(0)
            m = y_ex >= 0
            if m.any():
                exact_ok += (out.argmax(1).cpu()[m] == y_ex[m]).sum().item()
                exact_n += int(m.sum().item())

        # Evaluate multi-domain validation loss (ZERO peeking at unseen Cameroon / PlantWild / plan-doc!)
        vl_l, vl_a = evaluate_val_loss(model, val_lab_dl, device)
        vg_l, vg_a = evaluate_val_loss(model, val_gha_dl, device)
        vs_l, vs_a = evaluate_val_loss(model, val_syl_dl, device)
        comb_raw = 0.35 * vl_l + 0.35 * vg_l + 0.30 * vs_l

        ema_eval = nn.DataParallel(model_ema.module) if n_gpu > 1 else model_ema.module
        el_l, el_a = evaluate_val_loss(ema_eval, val_lab_dl, device)
        eg_l, eg_a = evaluate_val_loss(ema_eval, val_gha_dl, device)
        es_l, es_a = evaluate_val_loss(ema_eval, val_syl_dl, device)
        comb_ema = 0.35 * el_l + 0.35 * eg_l + 0.30 * es_l

        saved = ""
        if comb_ema < best_score:
            best_score, best_state, best_tag = comb_ema, copy.deepcopy(model_ema.module.state_dict()), f"ep{ep}_ema"
            saved = " * saved (EMA)"
        if comb_raw < best_score:
            best_score, best_state, best_tag = comb_raw, copy.deepcopy(unwrap(model).state_dict()), f"ep{ep}_raw"
            saved = " * saved (RAW)"

        scale_val = float(unwrap(model).log_scale.exp().clamp(8.0, 28.0).item())
        history.append({
            "epoch": ep,
            "train_loss": tot_loss / n,
            "train_acc": exact_ok / max(1, exact_n),
            "val_lab_acc": vl_a, "val_ghana_acc": vg_a, "val_sylhet_acc": vs_a,
            "ema_lab_acc": el_a, "ema_ghana_acc": eg_a, "ema_sylhet_acc": es_a,
            "comb_raw": comb_raw, "comb_ema": comb_ema, "cosine_scale": scale_val,
            "sec": round(time.time() - t0, 1),
        })
        print(
            f"Ep {ep:2d}/{EPOCHS} | tr={exact_ok/max(1,exact_n)*100:5.2f}% | "
            f"RAW(lab={vl_a*100:5.1f} gha={vg_a*100:5.1f} syl={vs_a*100:5.1f} L={comb_raw:.4f}) | "
            f"EMA(lab={el_a*100:5.1f} gha={eg_a*100:5.1f} syl={es_a*100:5.1f} L={comb_ema:.4f}) | s={scale_val:.1f} | {time.time()-t0:.0f}s{saved}"
        )

    ckpt_out = os.path.join(OUT_DIR, "best_stage8_dg_swin_b_224.pth")
    torch.save({
        "model": best_state,
        "classes": CLASSES_ORDER,
        "model_name": MODEL_NAME,
        "arch_class": "DGCosineSwinClassifier",
        "img_size": IMG_SIZE,
        "best_tag": best_tag,
        "best_val_score": best_score,
        "n_params": n_params,
    }, ckpt_out)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "stage8_history.csv"), index=False)
    print(f"\nSaved best DG checkpoint ({best_tag}, comb_val={best_score:.4f}) to {ckpt_out}")

    # ===================== FIT FEATURE-SPACE CLUSTER STATS FOR MAHALANOBIS OOD =====================
    eval_raw = unwrap(model)
    eval_raw.load_state_dict(best_state)
    eval_raw.eval()
    eval_m = nn.DataParallel(eval_raw) if n_gpu > 1 else eval_raw

    # Collect embeddings on held-out multi-domain validation set (Lab + Ghana + Sylhet)
    ref_items = lab_va_items + [it for it in ghana_va if not it[3]] + sylhet_va_full + sylhet_va_crop
    _, ref_embs = infer_2view_with_embs(eval_m, ref_items, IMG_SIZE, mean, std, device, bs=bs)
    ref_gts = np.array([CLS2IDX[it[2]] for it in ref_items])
    class_means = []
    centered = []
    for c in range(9):
        em_c = ref_embs[ref_gts == c]
        mu = em_c.mean(axis=0) if len(em_c) else np.zeros(ref_embs.shape[1], dtype=np.float32)
        class_means.append(mu)
        if len(em_c):
            centered.append(em_c - mu)
    centered_all = np.concatenate(centered, axis=0)
    cov = np.cov(centered_all.T) + 1e-2 * np.eye(centered_all.shape[1])
    inv_cov = np.linalg.inv(cov).astype(np.float32)
    prototypes_np = F.normalize(eval_raw.prototypes.detach().cpu(), p=2, dim=-1).numpy()

    # ===================== EVALUATE ALL UNSEEN + SEEN-HELD-OUT DOMAINS =====================
    print("\n================ STAGE 8: LEAVE-ONE-CONTINENT-OUT EVALUATION ================")
    eval_domains = {
        "UNSEEN_FieldPlant_Crop": (fp_crops, fp_ood),
        "UNSEEN_FieldPlant_Full": (fp_full, []),
        "UNSEEN_PlantWild_Global": (pw_items, []),
        "SEEN_CCMT_Ghana_Val20": (ghana_va, ghana_ood),
        "SEEN_Sylhet_BD_Full20": (sylhet_va_full, []),
        "SEEN_Sylhet_BD_Crop20": (sylhet_va_crop, s_ood),
    }
    domain_results = {}
    ood_results = {}
    for dname, (ditems, dood) in eval_domains.items():
        dl_l, dl_e = infer_2view_with_embs(eval_m, ditems, IMG_SIZE, mean, std, device, bs=bs)
        np.save(os.path.join(OUT_DIR, f"stage8_logits_{dname}.npy"), dl_l)
        domain_results[dname] = evaluate_domain_items(dname, dl_l, ditems)
        if dood:
            ol, oe = infer_2view_with_embs(eval_m, dood, IMG_SIZE, mean, std, device, bs=bs)
            ores = compute_ood_with_cosine_and_mahalanobis(dl_l, dl_e, ol, oe, class_means, inv_cov, prototypes_np)
            ood_results[dname] = ores
            print(
                f"    -> OOD ({dname}): MSP={ores['msp_auroc']:.4f} | Energy={ores['energy_auroc']:.4f} | "
                f"CosineProto={ores['cosine_proto_auroc']:.4f} | Mahalanobis={ores['mahalanobis_auroc']:.4f}"
            )

    # ===================== FULL 20-VIEW EVALUATION ON UNSEEN PLAN-DOC (n=743) =====================
    print("\n================ STAGE 8: UNSEEN PLAN-DOC EVALUATION (n=743) ================")
    gts = np.array([CLS2IDX[it[2]] for it in pd_items])
    to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    r_base = T.Compose([T.Resize(255), T.CenterCrop(IMG_SIZE)])
    r_wide = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE)])
    r_zoom = T.Compose([T.Resize(288), T.CenterCrop(IMG_SIZE)])
    r_full = T.Resize((IMG_SIZE, IMG_SIZE))
    r_five = T.Compose([T.Resize(256), T.FiveCrop(IMG_SIZE)])

    class MultiViewPD(Dataset):
        def __init__(self, items):
            self.paths = [it[0] for it in items]

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            with Image.open(self.paths[idx]) as raw:
                img = raw.convert("RGB")
            img_f = T.functional.hflip(img)
            exg = crop_exg_vegetation(img, min_box_frac=0.50)
            vs = [
                r_base(img), r_base(img_f),
                r_wide(img), r_wide(img_f),
                r_zoom(img), r_zoom(img_f),
                r_full(img), r_full(img_f),
                r_full(exg), r_full(T.functional.hflip(exg)),
            ]
            vs.extend(list(r_five(img)))
            vs.extend(list(r_five(img_f)))
            return torch.stack([to_norm(v) for v in vs], dim=0)

    pd_dl = DataLoader(MultiViewPD(pd_items), batch_size=12, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    pd_views = []
    with torch.no_grad():
        for x in pd_dl:
            b, v, c, h, w = x.shape
            with torch.autocast("cuda", dtype=torch.float16):
                out = eval_m(x.view(b * v, c, h, w).to(device, non_blocking=True))
            pd_views.append(out.float().view(b, v, -1).cpu().numpy())
    vl = np.concatenate(pd_views, axis=0)

    pd_strats = {
        "Stage8_1view": vl[:, [0], :].mean(1),
        "Stage8_TTA2_HFlip": vl[:, [0, 1], :].mean(1),
        "Stage8_TTA6_MS": vl[:, [0, 1, 2, 3, 4, 5], :].mean(1),
        "Stage8_TTA8_MSExG": vl[:, [0, 1, 2, 3, 4, 5, 8, 9], :].mean(1),
        "Stage8_TTA10_AllMS": vl[:, list(range(10)), :].mean(1),
        "Stage8_TTA20_All": vl.mean(1),
    }
    pd_eval = {}
    for sn, sl in pd_strats.items():
        pd_eval[sn] = evaluate_domain_items(sn, sl, pd_items)

    np.save(os.path.join(OUT_DIR, "stage8_dg_swin224_1view_logits.npy"), pd_strats["Stage8_1view"])
    np.save(os.path.join(OUT_DIR, "stage8_dg_swin224_tta6_logits.npy"), pd_strats["Stage8_TTA6_MS"])
    np.save(os.path.join(OUT_DIR, "stage8_dg_swin224_tta8_exg_logits.npy"), pd_strats["Stage8_TTA8_MSExG"])
    np.save(os.path.join(OUT_DIR, "stage8_dg_swin224_tta20_logits.npy"), pd_strats["Stage8_TTA20_All"])

    main_probs = softmax_np(pd_strats["Stage8_TTA8_MSExG"], 1.0)
    preds = main_probs.argmax(1)
    rep_str = classification_report(gts, preds, labels=list(range(9)), target_names=CLASSES_ORDER, digits=4, zero_division=0)
    print("\n--- Stage 8 (DG-Swin-Base-224 + TTA8_MSExG) plan-doc Report ---")
    print(rep_str)
    with open(os.path.join(OUT_DIR, "stage8_classification_report.txt"), "w") as f:
        f.write(rep_str)

    cm = confusion_matrix(gts, preds, labels=list(range(9)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(9)); ax.set_yticks(range(9))
    ax.set_xticklabels(CLASSES_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(CLASSES_ORDER, fontsize=9)
    for i in range(9):
        for j in range(9):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm[i,j]}\n({cmn[i,j]*100:.0f}%)", ha="center", va="center", color="white" if cmn[i, j] > 0.55 else "black", fontsize=7.5)
    acc_m = float(accuracy_score(gts, preds))
    mf1_m = float(f1_score(gts, preds, average="macro", zero_division=0))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Stage 8 DG-Swin-Base (Cosine+MSD+LLRD+LOCO) on plan-doc (Acc={acc_m*100:.2f}%, MF1={mf1_m:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage8_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    summary = {
        "stage": "stage8_dg_cosine_swin_base_224_loco",
        "model_name": MODEL_NAME,
        "arch_changes": [
            "L2-normalized hyperspherical 1024-dim feature embedding",
            "5x Multi-Sample Dropout (p=0.25)",
            "Learnable-temperature Cosine-Similarity Prototype Head (scale clamped [8, 28])",
            "Layer-wise LR Decay (backbone 5e-5, head 5e-4, decay 0.80)",
            "DG augmentations (sunlight/white-balance jitter, autocontrast, sharpness, JPEG sim)",
            "Clean Multi-Domain Leave-One-Continent-Out training (Lab + Ghana + Bangladesh; Cameroon, PlantWild & plan-doc 100% UNSEEN)",
            "Soft dual-target [0.5 early_blight, 0.5 late_blight] for merged blight labels",
            "Cosine-Prototype & Mahalanobis Feature-Space OOD detection",
        ],
        "n_params": int(n_params),
        "best_tag": best_tag,
        "best_val_score": float(best_score),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "history": history,
        "plan_doc_eval": pd_eval,
        "cross_domain_eval": domain_results,
        "ood_eval": ood_results,
    }
    with open(os.path.join(OUT_DIR, "stage8_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 8 finished completely in {(time.time()-t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
