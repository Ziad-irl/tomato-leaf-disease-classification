"""Stage 2: DINOv2-Base/14-reg4 (280x280) with Anti-Overfitting Field Recipe.

Key upgrades over Stage 0/1 (ViT-S/16 224x224):
  1. Foundation Backbone: vit_base_patch14_reg4_dinov2.lvd142m (~86.6M params)
     - Self-supervised on 142M images; 4 register tokens eliminate background artifact spikes.
     - 280x280 input with patch14 -> 20x20 = 400 spatial tokens (2.04x density of ViT-S/16).
  2. Anti-Overfitting Split & Regularization:
     - Contiguous tail block split (first 85% train, last 15% val on sorted filenames)
       to minimize sequential-augmentation near-duplicate leakage.
     - Two-stage fine-tuning: 1-epoch frozen-backbone head warmup + 5 epochs LLRD (0.75).
     - Model EMA (decay=0.999), DropPath=0.2, Mixup(0.4) + CutMix(1.0), RandomErasing(0.25).
     - Pathology-safe field augmentations (strict hue <= 0.02 + brightness/contrast/blur/sharpness).
  3. Zero-Leakage Evaluation:
     - Checkpoint selected strictly by held-out val_loss (plan-doc NEVER seen during training).
     - Final held-out eval on all 743 plan-doc images (1-view, TTA6_MultiScale, TTA12) + OOF calibration.
"""

import collections
import copy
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------- CONFIG -----------------------------
MODEL_NAME = "vit_base_patch14_reg4_dinov2.lvd142m"
IMG_SIZE = 280          # 20x20 = 400 spatial tokens (+1 CLS +4 registers = 405)
BATCH_SIZE = 32         # Safe on 16GB T4 with fp16
GRAD_ACCUM = 2          # Effective global batch size = 64
WARMUP_HEAD_EPOCHS = 1  # Stage 2a: frozen backbone head warmup
FINETUNE_EPOCHS = 5     # Stage 2b: full unfreeze with LLRD
HEAD_WARMUP_IMGS_PER_CLS = 2000   # 18,000 imgs for quick head warmup
TRAIN_IMGS_PER_CLS_PER_EP = 4000  # 36,000 imgs/epoch -> 180,000 imgs across 5 epochs
VAL_IMGS_PER_CLS = 1200           # 10,800 contiguous tail val imgs
HEAD_LR = 1e-3
BASE_LR = 2e-4
LLRD_DECAY = 0.75
WEIGHT_DECAY = 0.05
DROP_PATH = 0.2
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.999
NUM_WORKERS = 4
SEED = 42
OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def find_dir_bounded(root, expected_subdirs, max_depth=4):
    """Fast bounded-depth directory locator (never walks 160k image files!)."""
    expected = set(expected_subdirs)
    best_dp, best_hits = None, 0

    def _walk(cur, depth):
        nonlocal best_dp, best_hits
        if depth > max_depth:
            return
        try:
            entries = [e for e in os.scandir(cur) if e.is_dir()]
        except Exception:
            return
        names = [e.name.strip().lower().replace(" ", "_").replace("-", "_") for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= 2:
            return  # Found class root; do not descend into leaf image folders
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    if best_dp is None or best_hits < 2:
        raise FileNotFoundError(f"Could not locate root matching {list(expected)[:3]} under {root}")
    return best_dp


def build_contiguous_train_val_splits(train_root, classes, val_frac=0.15):
    """Contiguous tail split on sorted filenames to minimize sequential-augmentation leakage."""
    train_by_cls = {}
    val_rows = []
    cls2idx = {c: i for i, c in enumerate(classes)}

    for c in sorted(os.listdir(train_root)):
        norm_c = c.strip().lower().replace(" ", "_").replace("-", "_")
        if norm_c not in cls2idx:
            continue
        cdir = os.path.join(train_root, c)
        if not os.path.isdir(cdir):
            continue
        files = sorted(
            e.path for e in os.scandir(cdir)
            if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXT
        )
        n_val = int(len(files) * val_frac)
        n_tr = len(files) - n_val
        train_files = files[:n_tr]
        val_files = files[n_tr:]

        # Deterministic subsample of val_files (evenly spaced across the tail block)
        if len(val_files) > VAL_IMGS_PER_CLS:
            idxs = np.linspace(0, len(val_files) - 1, VAL_IMGS_PER_CLS, dtype=int)
            val_files = [val_files[i] for i in idxs]

        # Shuffle train_files deterministically for non-overlapping cyclic epoch slices
        rng = random.Random(SEED + cls2idx[norm_c])
        rng.shuffle(train_files)
        train_by_cls[norm_c] = train_files
        for p in val_files:
            val_rows.append((p, cls2idx[norm_c]))

    val_df = pd.DataFrame(val_rows, columns=["path", "label"])
    return train_by_cls, val_df


def sample_epoch_df(train_by_cls, classes, per_cls, epoch_idx):
    """Non-overlapping cyclic slice per class across epochs."""
    cls2idx = {c: i for i, c in enumerate(classes)}
    rows = []
    for c in classes:
        pool = train_by_cls[c]
        n = len(pool)
        start = (epoch_idx * per_cls) % n
        if start + per_cls <= n:
            chosen = pool[start : start + per_cls]
        else:
            chosen = pool[start:] + pool[: (start + per_cls) - n]
        lbl = cls2idx[c]
        for p in chosen:
            rows.append((p, lbl))
    rng = random.Random(SEED + 1000 + epoch_idx)
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["path", "label"])


class PathDataset(Dataset):
    def __init__(self, df, tf):
        self.paths = df.path.tolist()
        self.labels = df.label.tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        return self.tf(img), self.labels[idx]


def get_llrd_param_groups(model, base_lr, weight_decay, layer_decay):
    """Layer-wise learning rate decay for timm ViT/DINOv2 models."""
    num_layers = len(model.blocks) + 1  # blocks 0..11 -> layer_id 1..12, head -> 13
    no_decay_keys = {"pos_embed", "cls_token", "reg_token", "dist_token"}
    groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or any(k in name for k in no_decay_keys):
            wd = 0.0
            wd_tag = "no_wd"
        else:
            wd = weight_decay
            wd_tag = "wd"

        if name.startswith(("patch_embed", "cls_token", "pos_embed", "reg_token")):
            layer_id = 0
        elif name.startswith("blocks."):
            layer_id = int(name.split(".")[1]) + 1
        else:
            layer_id = num_layers  # final norm + head

        scale = layer_decay ** (num_layers - layer_id)
        lr = base_lr * scale
        key = (layer_id, wd_tag)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": wd}
        groups[key]["params"].append(param)

    return list(groups.values())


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
    s = logits / temp
    s = s - s.max(axis=1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return float(-lp[np.arange(len(gts)), gts].mean())


def softmax_np(logits, temp=1.0):
    s = logits / temp
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_logits(name, logits, gts, classes):
    probs = softmax_np(logits, 1.0)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    preds = top2[:, 0]
    acc = float(accuracy_score(gts, preds))
    top2_acc = float(np.mean((top2[:, 0] == gts) | (top2[:, 1] == gts)))
    wf1 = float(f1_score(gts, preds, average="weighted", zero_division=0))
    mf1_9 = float(f1_score(gts, preds, average="macro", zero_division=0))
    keep8 = [i for i, c in enumerate(classes) if c != "spider_mites"]
    mf1_8 = float(f1_score(gts, preds, labels=keep8, average="macro", zero_division=0))
    rep = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    ece = compute_ece(probs, gts)
    nll = nll_from_logits(logits, gts, 1.0)
    wrong = preds != gts
    hi_err = float((probs.max(1)[wrong] >= 0.80).mean()) if wrong.any() else 0.0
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
        "err_conf_ge_80_pct": hi_err,
        "classification_report": rep,
    }
    print(
        f"[{name:22s}] Top1={acc*100:5.2f}% | Top2={top2_acc*100:5.2f}% | "
        f"wF1={wf1:.4f} | mF1(8)={mf1_8:.4f} | bact={res['bacterial_spot_recall']*100:5.1f}% | "
        f"ylcv={res['yellow_leaf_curl_recall']*100:5.1f}% | ECE={ece:.4f} | hiErr={hi_err*100:4.1f}%"
    )
    return res


def oof_calibration(logits, gts):
    counts = collections.Counter(gts.tolist())
    strat_y = np.array([y if counts[y] >= 5 else -1 for y in gts])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(logits, dtype=np.float64)
    temps = []
    cov90, sz90 = [], []
    for tr, va in skf.split(logits, strat_y):
        opt = minimize_scalar(lambda t: nll_from_logits(logits[tr], gts[tr], t), bounds=(0.2, 10.0), method="bounded")
        t_star = float(opt.x)
        temps.append(t_star)
        tr_p = softmax_np(logits[tr], t_star)
        va_p = softmax_np(logits[va], t_star)
        oof_probs[va] = va_p
        cal_s = 1.0 - tr_p[np.arange(len(tr)), gts[tr]]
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
def evaluate_val(model, dl, device):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    ce = nn.CrossEntropyLoss()
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = ce(out, y)
        tot_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return tot_loss / n, correct / n


def main():
    seed_everything(SEED)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")

    train_root = find_dir_bounded("/kaggle/input", CLASSES_ORDER, max_depth=4)
    test_root = find_dir_bounded("/kaggle/input", FOLDER_TO_CLASS.keys(), max_depth=4)
    print(f"Located roots in {time.time() - t_start:.1f}s:\n  TRAIN: {train_root}\n  TEST : {test_root}")

    classes = list(CLASSES_ORDER)
    cls2idx = {c: i for i, c in enumerate(classes)}
    train_by_cls, val_df = build_contiguous_train_val_splits(train_root, classes, val_frac=0.15)
    print(f"Contiguous split ready: train_pool={sum(len(v) for v in train_by_cls.values())}, val={len(val_df)}")

    # Build DINOv2-Base/14-reg4 at 280x280
    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=len(classes),
        img_size=IMG_SIZE,
        drop_path_rate=DROP_PATH,
    )
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {MODEL_NAME} | img_size={IMG_SIZE} | params={n_params:,} ({n_params/1e6:.2f}M) | norm=({mean}, {std})")

    # Pathology-safe field-domain augmentations (hue strictly <= 0.02!)
    train_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.25),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.02),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.25),
        T.RandomAutocontrast(p=0.2),
        T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.25, scale=(0.02, 0.20), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    val_dl = DataLoader(PathDataset(val_df, val_tf), batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = model.to(device)
    model_ema = ModelEmaV2(model, decay=EMA_DECAY, device=device)

    mixup_fn = Mixup(
        mixup_alpha=0.4,
        cutmix_alpha=1.0,
        prob=0.8,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=LABEL_SMOOTH,
        num_classes=len(classes),
    )
    train_criterion = SoftTargetCrossEntropy()
    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_val_loss = float("inf")
    best_state = None
    best_tag = ""

    # -------- PHASE 2A: Frozen-Backbone Head Warmup (1 epoch) --------
    print("\n=== Phase 2A: Frozen-Backbone Head Warmup (1 epoch) ===")
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("head", "fc_norm", "norm"))
    opt_head = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HEAD_LR, weight_decay=0.01)

    ep_df = sample_epoch_df(train_by_cls, classes, HEAD_WARMUP_IMGS_PER_CLS, epoch_idx=0)
    tr_dl = DataLoader(PathDataset(ep_df, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    t0 = time.time()
    model.train()
    running_loss, steps = 0.0, 0
    opt_head.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(tr_dl, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x, y_soft = mixup_fn(x, y)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = train_criterion(out, y_soft) / GRAD_ACCUM
        scaler.scale(loss).backward()
        running_loss += loss.item() * GRAD_ACCUM
        steps += 1
        if step % GRAD_ACCUM == 0:
            scaler.unscale_(opt_head)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_head)
            scaler.update()
            opt_head.zero_grad(set_to_none=True)
            model_ema.update(model)

    vl, va = evaluate_val(model, val_dl, device)
    history.append({"epoch": 0, "phase": "head_warmup", "train_loss": running_loss / steps, "val_loss": vl, "val_acc": va, "ema_val_loss": vl, "ema_val_acc": va, "sec": round(time.time() - t0, 1)})
    print(f"Warmup Ep 0 | train_loss={running_loss/steps:.4f} | val_loss={vl:.4f} val_acc={va:.4f} | {time.time()-t0:.0f}s")
    if vl < best_val_loss:
        best_val_loss = vl
        best_state = copy.deepcopy(model.state_dict())
        best_tag = "ep0_raw"

    # -------- PHASE 2B: Full Unfreeze with LLRD + Cosine Schedule + EMA --------
    print(f"\n=== Phase 2B: Full Fine-Tuning with LLRD={LLRD_DECAY} ({FINETUNE_EPOCHS} epochs) ===")
    for p in model.parameters():
        p.requires_grad = True
    # Re-init EMA from warmed-up model so EMA doesn't lag behind random head
    model_ema = ModelEmaV2(model, decay=EMA_DECAY, device=device)

    param_groups = get_llrd_param_groups(model, base_lr=BASE_LR, weight_decay=WEIGHT_DECAY, layer_decay=LLRD_DECAY)
    opt = torch.optim.AdamW(param_groups)

    steps_per_ep = (TRAIN_IMGS_PER_CLS_PER_EP * len(classes)) // (BATCH_SIZE * GRAD_ACCUM)
    total_opt_steps = FINETUNE_EPOCHS * steps_per_ep
    warmup_opt_steps = max(1, int(0.5 * steps_per_ep))

    def lr_lambda(cur_step):
        if cur_step < warmup_opt_steps:
            return (cur_step + 1) / warmup_opt_steps
        prog = (cur_step - warmup_opt_steps) / max(1, total_opt_steps - warmup_opt_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    for ep in range(1, FINETUNE_EPOCHS + 1):
        t0 = time.time()
        ep_df = sample_epoch_df(train_by_cls, classes, TRAIN_IMGS_PER_CLS_PER_EP, epoch_idx=ep)
        tr_dl = DataLoader(PathDataset(ep_df, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        model.train()
        running_loss, steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(tr_dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x, y_soft = mixup_fn(x, y)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = train_criterion(out, y_soft) / GRAD_ACCUM
            scaler.scale(loss).backward()
            running_loss += loss.item() * GRAD_ACCUM
            steps += 1
            if step % GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                model_ema.update(model)

        vl, va = evaluate_val(model, val_dl, device)
        evl, eva = evaluate_val(model_ema.module, val_dl, device)
        history.append({
            "epoch": ep,
            "phase": "finetune_llrd",
            "train_loss": running_loss / steps,
            "val_loss": vl,
            "val_acc": va,
            "ema_val_loss": evl,
            "ema_val_acc": eva,
            "sec": round(time.time() - t0, 1),
        })

        saved_msg = ""
        if evl < best_val_loss:
            best_val_loss = evl
            best_state = copy.deepcopy(model_ema.module.state_dict())
            best_tag = f"ep{ep}_ema"
            saved_msg = " * saved (EMA)"
        if vl < best_val_loss:
            best_val_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            best_tag = f"ep{ep}_raw"
            saved_msg = " * saved (RAW)"

        print(
            f"Ep {ep}/{FINETUNE_EPOCHS} | tr_loss={running_loss/steps:.4f} | "
            f"val_loss={vl:.4f} acc={va:.4f} | ema_loss={evl:.4f} acc={eva:.4f} | "
            f"{time.time()-t0:.0f}s{saved_msg}"
        )

    # Save best checkpoint selected strictly by held-out val_loss
    ckpt_out = os.path.join(OUT_DIR, "best_stage2_dinov2.pth")
    torch.save({
        "model": best_state,
        "classes": classes,
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "best_tag": best_tag,
        "best_val_loss": best_val_loss,
        "n_params": n_params,
    }, ckpt_out)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "stage2_history.csv"), index=False)
    print(f"\nSaved best checkpoint ({best_tag}, val_loss={best_val_loss:.4f}) to {ckpt_out}")

    # -------- HELD-OUT PLAN-DOC EVALUATION (ZERO LEAKAGE) --------
    print("\n================ STAGE 2: HELD-OUT PLAN-DOC EVALUATION (n=743) ================")
    model.load_state_dict(best_state)
    model.eval()

    test_rows = []
    for folder in sorted(os.listdir(test_root)):
        fdir = os.path.join(test_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None or mapped not in cls2idx:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                test_rows.append((os.path.join(fdir, fn), folder, mapped))
    test_df = pd.DataFrame(test_rows, columns=["path", "folder", "label"])
    gts = np.array([cls2idx[l] for l in test_df.label])

    to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    r_base = T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.CenterCrop(IMG_SIZE)])  # 319 -> 280
    r_wide = T.Compose([T.Resize(IMG_SIZE), T.CenterCrop(IMG_SIZE)])               # 280 -> 280
    r_zoom = T.Compose([T.Resize(int(IMG_SIZE * 1.28)), T.CenterCrop(IMG_SIZE)])  # 358 -> 280
    r_full = T.Resize((IMG_SIZE, IMG_SIZE))
    r_five = T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.FiveCrop(IMG_SIZE)])

    class MultiViewTestDS(Dataset):
        def __init__(self, df):
            self.paths = df.path.tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            img_f = T.functional.hflip(img)
            views = [
                r_base(img), r_base(img_f),   # 0, 1
                r_wide(img), r_wide(img_f),   # 2, 3
                r_zoom(img), r_zoom(img_f),   # 4, 5
                r_full(img), r_full(img_f),   # 6, 7
            ]
            views.extend(list(r_five(img)))    # 8..12
            views.extend(list(r_five(img_f)))  # 13..17
            return torch.stack([to_norm(v) for v in views], dim=0)

    test_dl = DataLoader(MultiViewTestDS(test_df), batch_size=8, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    all_logits = []
    with torch.no_grad():
        for x in test_dl:
            b, v, c, h, w = x.shape
            x_flat = x.view(b * v, c, h, w).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x_flat)
            all_logits.append(out.float().view(b, v, -1).cpu().numpy())
    view_logits = np.concatenate(all_logits, axis=0)  # (743, 18, 9)

    strategies = {
        "Stage2_1view":       view_logits[:, [0], :].mean(axis=1),
        "Stage2_TTA2_HFlip":  view_logits[:, [0, 1], :].mean(axis=1),
        "Stage2_TTA6_MS":     view_logits[:, [0, 1, 2, 3, 4, 5], :].mean(axis=1),
        "Stage2_TTA8_MSFull": view_logits[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(axis=1),
        "Stage2_TTA12_5Crop": view_logits[:, [6, 7] + list(range(8, 18)), :].mean(axis=1),
        "Stage2_TTA18_Logit": view_logits.mean(axis=1),
    }

    eval_list = []
    for sname, sl in strategies.items():
        eval_list.append(evaluate_logits(sname, sl, gts, classes))

    # Save logits for Stage 4 cross-family ensembling
    np.save(os.path.join(OUT_DIR, "stage2_dinov2_1view_logits.npy"), strategies["Stage2_1view"])
    np.save(os.path.join(OUT_DIR, "stage2_dinov2_tta6_logits.npy"), strategies["Stage2_TTA6_MS"])
    np.save(os.path.join(OUT_DIR, "stage2_dinov2_tta18_logits.npy"), strategies["Stage2_TTA18_Logit"])

    # Detailed report + confusion matrix for Stage2_TTA6_MS (pre-committed Stage 1 TTA recipe!)
    main_logits = strategies["Stage2_TTA6_MS"]
    probs = softmax_np(main_logits, 1.0)
    top2_i = np.argsort(-probs, axis=1)[:, :2]
    preds = top2_i[:, 0]
    confs = probs[np.arange(len(gts)), preds]
    top2_p = probs[np.arange(len(gts)), top2_i[:, 1]]

    rep_str = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0)
    print("\n--- Stage 2 (DINOv2-B/14-reg4 + TTA6) Classification Report ---")
    print(rep_str)
    with open(os.path.join(OUT_DIR, "stage2_classification_report.txt"), "w") as f:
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
    }).to_csv(os.path.join(OUT_DIR, "stage2_predictions.csv"), index=False)

    # Confusion Matrix PNG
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
    ax.set_title(f"Stage 2 DINOv2-B/14-reg4 (280px, TTA6) on plan-doc (n={len(gts)}, Acc={acc_main*100:.2f}%, Macro-F1={mf1_main:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage2_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    cal_tta6 = oof_calibration(main_logits, gts)
    cal_1view = oof_calibration(strategies["Stage2_1view"], gts)

    summary = {
        "stage": "stage2_dinov2_b14_reg4_280",
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "n_params": int(n_params),
        "best_tag": best_tag,
        "best_val_loss": float(best_val_loss),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "history": history,
        "eval_strategies": [{k: v for k, v in d.items() if k != "classification_report"} for d in eval_list],
        "tta6_classification_report": [d["classification_report"] for d in eval_list if d["strategy"] == "Stage2_TTA6_MS"][0],
        "calibration_1view_oof": cal_1view,
        "calibration_tta6_oof": cal_tta6,
    }
    with open(os.path.join(OUT_DIR, "stage2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 2 finished completely in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
