"""Stage 4b: ViT-Base/16 at 384x384 (augreg_in21k_ft_in1k, 86.1M params, 576 tokens) on T4x2.

Why ViT-B/16-384 next (combining every empirical lesson from Stages 0-4a):
  1. Direct 4x scale-up of our winning Stage 0/1 backbone (vit_small_patch16_224.augreg_in21k_ft_in1k,
     82.23% TTA6) — exact same ImageNet-21k AugReg supervised pretraining + global self-attention
     that beat ConvNeXt-Small by +12 pts on yellow_leaf_curl and +6.4 pts on bacterial_spot.
  2. 3x spatial token density (24x24 = 576 tokens vs 14x14 = 196 tokens) using PyTorch fused SDPA
     to resolve fine bacterial_spot vs septoria_spot micro-lesions while preserving global curling context.
  3. 100% clean balanced-classifier-plantdoc training (reverted noisy web-scraped PlantWild from Stage 4a):
     each epoch trains on ALL ~41,627 stratified _v64_ originals + 35,000 fresh _aug_ samples (~76.6k/ep,
     8 epochs) for full original coverage with ~2x faster runtime than redundant 136k epochs.
  4. Pathology-safe augmentations (NO CutMix, NO GaussianBlur), consistent label-smoothed train/val loss,
     Model EMA, and full TTA (1-view, TTA2, TTA6, TTA8, TTA12, TTA18) + OOF Calibration & Conformal audit
     on plan-doc (n=743), plus zero-shot generalization & OOD audit on Tomato-Village/test.
"""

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
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------- CONFIG -----------------------------
MODEL_NAME = "vit_base_patch16_384.augreg_in21k_ft_in1k"
IMG_SIZE = 384
BATCH_PER_GPU = 24       # 48 global batch size on T4x2 (safe in 16GB VRAM w/ fused SDPA)
EPOCHS = 8
WARMUP_EPOCHS = 1
LR = 8.0e-5
WEIGHT_DECAY = 0.05
DROP_PATH = 0.15
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.9995
AUG_PER_CLS_PER_EP = 4000  # 36,000 fresh _aug_ + all ~41,627 _v64_ originals = ~77.6k/ep
VAL_FRAC = 0.15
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

TOMATOVILLAGE_IN_MAP = {
    "early_blight": "early_blight",
    "late_blight": "late_blight",
    "healthy": "healthy",
}


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def find_dir_bounded(root, expected_subdirs, max_depth=5):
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
        names = [e.name.strip().lower().replace(" ", "_").replace("-", "_") for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= 2:
            return
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    if best_dp is None or best_hits < 2:
        raise FileNotFoundError(f"Could not locate root under {root}")
    return best_dp


def scan_train(train_root, classes):
    cls2idx = {c: i for i, c in enumerate(classes)}
    rows = []
    for c in classes:
        cdir = os.path.join(train_root, c)
        if not os.path.isdir(cdir):
            continue
        for entry in os.scandir(cdir):
            if not entry.is_file():
                continue
            if os.path.splitext(entry.name)[1].lower() not in IMG_EXT:
                continue
            src = "v64" if "_v64_" in entry.name else ("aug" if "_aug_" in entry.name else "other")
            rows.append((entry.path, cls2idx[c], c, src, f"{c}_{src}"))
    return pd.DataFrame(rows, columns=["path", "label", "class_name", "src", "strat_key"])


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


class OriginalPriorityDataset(Dataset):
    """Every epoch includes 100% of _v64_ originals + fresh per-class balanced _aug_ samples."""

    def __init__(self, df, transform, aug_per_cls=4000, n_classes=9, seed=42):
        self.transform = transform
        self.aug_per_cls = aug_per_cls
        self.n_classes = n_classes
        self.seed = seed
        self.v64_items = [(p, int(l)) for p, l in zip(df[df.src == "v64"].path, df[df.src == "v64"].label)]
        self.aug_by_cls = {c: df[(df.label == c) & (df.src != "v64")].path.tolist() for c in range(n_classes)}
        self.samples = []
        self.resample(epoch=0)

    def resample(self, epoch):
        rng = random.Random(self.seed + epoch * 997)
        items = list(self.v64_items)
        for c in range(self.n_classes):
            pool = self.aug_by_cls[c]
            k = min(self.aug_per_cls, len(pool))
            if k > 0:
                for p in rng.sample(pool, k):
                    items.append((p, c))
        rng.shuffle(items)
        self.samples = items

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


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
    print(f"torch {torch.__version__} | timm {timm.__version__} | fused_attn={timm.layers.use_fused_attn()} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]} | global BS={bs}")

    train_root = find_dir_bounded("/kaggle/input", CLASSES_ORDER, max_depth=5)
    test_root = find_dir_bounded("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    print(f"Located roots in {time.time() - t_start:.1f}s:\n  TRAIN: {train_root}\n  TEST : {test_root}")

    classes = list(CLASSES_ORDER)
    cls2idx = {c: i for i, c in enumerate(classes)}
    all_df = scan_train(train_root, classes)
    train_df, val_full = train_test_split(all_df, test_size=VAL_FRAC, stratify=all_df.strat_key, random_state=SEED)
    train_df = train_df.reset_index(drop=True)
    val_df = val_full.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 800), random_state=SEED)).reset_index(drop=True)

    base_model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=len(classes),
        drop_path_rate=DROP_PATH,
    )
    cfg = timm.data.resolve_data_config({}, model=base_model)
    mean, std = cfg["mean"], cfg["std"]
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model: {MODEL_NAME} | img_size={IMG_SIZE} | params={n_params:,} ({n_params/1e6:.2f}M) | norm=({mean}, {std})")

    train_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.55, 1.0)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.2),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.10, scale=(0.02, 0.10), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_ds = OriginalPriorityDataset(train_df, train_tf, aug_per_cls=AUG_PER_CLS_PER_EP, n_classes=len(classes), seed=SEED)
    val_dl = DataLoader(PathDataset(val_df.path, val_df.label, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Dataset split: train_per_ep={len(train_ds):,} (v64={len(train_ds.v64_items):,} + fresh aug), val={len(val_df):,}")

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
    best_val_loss = float("inf")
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

        vl, va = evaluate_val(model, val_dl, criterion, device)
        ema_eval = nn.DataParallel(model_ema.module) if n_gpu > 1 else model_ema.module
        evl, eva = evaluate_val(ema_eval, val_dl, criterion, device)

        saved = ""
        if evl < best_val_loss:
            best_val_loss, best_state, best_tag = evl, copy.deepcopy(model_ema.module.state_dict()), f"ep{ep}_ema"
            saved = " * saved (EMA)"
        if vl < best_val_loss:
            best_val_loss, best_state, best_tag = vl, copy.deepcopy(unwrap(model).state_dict()), f"ep{ep}_raw"
            saved = " * saved (RAW)"

        history.append({
            "epoch": ep,
            "train_loss": tot_loss / n,
            "train_acc": correct / n,
            "val_loss": vl,
            "val_acc": va,
            "ema_val_loss": evl,
            "ema_val_acc": eva,
            "sec": round(time.time() - t0, 1),
        })
        print(
            f"Ep {ep}/{EPOCHS} | tr_loss={tot_loss/n:.4f} acc={correct/n:.4f} | "
            f"val_loss={vl:.4f} acc={va:.4f} | ema_loss={evl:.4f} acc={eva:.4f} | {time.time()-t0:.0f}s{saved}"
        )

    ckpt_out = os.path.join(OUT_DIR, "best_stage4b_vit_b16_384.pth")
    torch.save({
        "model": best_state,
        "classes": classes,
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "best_tag": best_tag,
        "best_val_loss": best_val_loss,
        "n_params": n_params,
    }, ckpt_out)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "stage4b_history.csv"), index=False)
    print(f"\nSaved best checkpoint ({best_tag}, val_loss={best_val_loss:.4f}) to {ckpt_out}")

    # -------- HELD-OUT PLAN-DOC EVALUATION (ZERO LEAKAGE) --------
    print("\n================ STAGE 4b: HELD-OUT PLAN-DOC EVALUATION (n=743) ================")
    eval_model = unwrap(model)
    eval_model.load_state_dict(best_state)
    eval_model = nn.DataParallel(eval_model) if n_gpu > 1 else eval_model
    eval_model.eval()

    test_rows = []
    for folder in sorted(os.listdir(test_root)):
        fdir = os.path.join(test_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = PLANDOC_FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None or mapped not in cls2idx:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                test_rows.append((os.path.join(fdir, fn), folder, mapped))
    test_df = pd.DataFrame(test_rows, columns=["path", "folder", "label"])
    gts = np.array([cls2idx[l] for l in test_df.label])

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
        "Stage4b_1view":       view_logits[:, [0], :].mean(axis=1),
        "Stage4b_TTA2_HFlip":  view_logits[:, [0, 1], :].mean(axis=1),
        "Stage4b_TTA6_MS":     view_logits[:, [0, 1, 2, 3, 4, 5], :].mean(axis=1),
        "Stage4b_TTA8_MSFull": view_logits[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(axis=1),
        "Stage4b_TTA12_5Crop": view_logits[:, [6, 7] + list(range(8, 18)), :].mean(axis=1),
        "Stage4b_TTA18_Logit": view_logits.mean(axis=1),
    }

    eval_list = [evaluate_logits(sname, sl, gts, classes) for sname, sl in strategies.items()]

    np.save(os.path.join(OUT_DIR, "stage4b_vitb384_1view_logits.npy"), strategies["Stage4b_1view"])
    np.save(os.path.join(OUT_DIR, "stage4b_vitb384_tta6_logits.npy"), strategies["Stage4b_TTA6_MS"])
    np.save(os.path.join(OUT_DIR, "stage4b_vitb384_tta18_logits.npy"), strategies["Stage4b_TTA18_Logit"])

    main_logits = strategies["Stage4b_TTA6_MS"]
    probs = softmax_np(main_logits, 1.0)
    top2_i = np.argsort(-probs, axis=1)[:, :2]
    preds = top2_i[:, 0]
    confs = probs[np.arange(len(gts)), preds]
    top2_p = probs[np.arange(len(gts)), top2_i[:, 1]]

    rep_str = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0)
    print("\n--- Stage 4b (ViT-B/16 384px + TTA6) Classification Report ---")
    print(rep_str)
    with open(os.path.join(OUT_DIR, "stage4b_classification_report.txt"), "w") as f:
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
    }).to_csv(os.path.join(OUT_DIR, "stage4b_predictions.csv"), index=False)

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
    ax.set_title(f"Stage 4b ViT-B/16 (384px, TTA6) on plan-doc (n={len(gts)}, Acc={acc_main*100:.2f}%, Macro-F1={mf1_main:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage4b_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # -------- ZERO-SHOT GENERALIZATION & OOD AUDIT ON TOMATO-VILLAGE/TEST --------
    tv_eval = {}
    tv_test_dir = None
    for dirpath, dirnames, _ in os.walk("/kaggle/input"):
        if "balanced-classifier" in dirpath.lower() or "plan-doc" in dirpath.lower():
            dirnames[:] = []
            continue
        if "variant-a" in dirpath.lower() and os.path.basename(dirpath).lower() == "test":
            tv_test_dir = dirpath
            break
    if tv_test_dir and os.path.isdir(tv_test_dir):
        tv_in, tv_ood = [], []
        for folder in sorted(os.listdir(tv_test_dir)):
            fdir = os.path.join(tv_test_dir, folder)
            if not os.path.isdir(fdir):
                continue
            mapped = TOMATOVILLAGE_IN_MAP.get(folder.strip().lower())
            files = sorted([os.path.join(fdir, fn) for fn in os.listdir(fdir) if os.path.splitext(fn)[1].lower() in IMG_EXT])
            if mapped is not None:
                tv_in.extend([(p, cls2idx[mapped], mapped) for p in files])
            else:
                tv_ood.extend([(p, folder) for p in files])
        if tv_in:
            in_logits = infer_single_view(eval_model, [r[0] for r in tv_in], val_tf, device, bs=bs)
            in_gts = np.array([r[1] for r in tv_in])
            in_probs = softmax_np(in_logits, 1.0)
            tv_eval["in_dist_n"] = len(in_gts)
            tv_eval["in_dist_zero_shot_top1"] = float(accuracy_score(in_gts, in_probs.argmax(1)))
            if tv_ood:
                ood_logits = infer_single_view(eval_model, [r[0] for r in tv_ood], val_tf, device, bs=bs)
                ood_probs = softmax_np(ood_logits, 1.0)
                id_energy = -np.log(np.exp(in_logits - in_logits.max(1, keepdims=True)).sum(1)) - in_logits.max(1)
                ood_energy = -np.log(np.exp(ood_logits - ood_logits.max(1, keepdims=True)).sum(1)) - ood_logits.max(1)
                y_ood = np.concatenate([np.zeros(len(in_logits)), np.ones(len(ood_logits))])
                tv_eval["ood_n"] = len(ood_logits)
                tv_eval["ood_msp_auroc"] = float(roc_auc_score(y_ood, np.concatenate([1.0 - in_probs.max(1), 1.0 - ood_probs.max(1)])))
                tv_eval["ood_energy_auroc"] = float(roc_auc_score(y_ood, np.concatenate([id_energy, ood_energy])))
            print(f"\n[Tomato-Village Zero-Shot + OOD] {tv_eval}")

    summary = {
        "stage": "stage4b_vit_b16_384_augreg_in21k",
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "n_params": int(n_params),
        "best_tag": best_tag,
        "best_val_loss": float(best_val_loss),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "history": history,
        "eval_strategies": [{k: v for k, v in d.items() if k != "classification_report"} for d in eval_list],
        "tta6_classification_report": [d["classification_report"] for d in eval_list if d["strategy"] == "Stage4b_TTA6_MS"][0],
        "calibration_1view_oof": oof_calibration(strategies["Stage4b_1view"], gts),
        "calibration_tta6_oof": oof_calibration(main_logits, gts),
        "tomato_village_zero_shot_and_ood": tv_eval,
    }
    with open(os.path.join(OUT_DIR, "stage4b_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 4b finished completely in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
