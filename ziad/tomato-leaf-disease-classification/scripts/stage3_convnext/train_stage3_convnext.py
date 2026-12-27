"""Stage 3: ConvNeXt-Small (ImageNet-22k -> 1k 384px, 49.5M params) at 288x288 on T4x2.

Why ConvNeXt-Small next (fixing all lessons from Stage 2 & 2b):
  1. ImageNet-22k supervised pretraining (same pretraining family as our 82.23% ViT-S/16,
     without self-supervised DINOv2's strong background/domain sensitivity).
  2. Hierarchical 4x4 CNN stem -> 72x72 fine feature map at 288px (26x finer spatial grid
     than ViT-S/16's 14x14), directly targeting bacterial_spot vs septoria_spot micro-lesions.
  3. Consistent label-smoothed validation loss (fixes Stage 2b's unsmoothed val_loss bug
     that prematurely stopped at Epoch 2 EMA).
  4. Full stratified training over ALL 136k train images on T4x2 (8 epochs, AdamW + cosine
     + Model EMA + pathology-safe augmentations) + TTA6/TTA12/TTA18 eval on plan-doc.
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
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------- CONFIG -----------------------------
MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
IMG_SIZE = 288
BATCH_PER_GPU = 48     # 96 global batch size on T4x2 (fast & safe in 16GB VRAM)
EPOCHS = 8
WARMUP_EPOCHS = 1
LR = 1.5e-4
WEIGHT_DECAY = 0.05
DROP_PATH = 0.2
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.9995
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
    for c in sorted(os.listdir(train_root)):
        norm_c = c.strip().lower().replace(" ", "_").replace("-", "_")
        if norm_c not in cls2idx:
            continue
        cdir = os.path.join(train_root, c)
        if not os.path.isdir(cdir):
            continue
        lbl = cls2idx[norm_c]
        for e in os.scandir(cdir):
            if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXT:
                src = "aug" if "_aug_" in e.name.lower() else "v64"
                rows.append((e.path, lbl, f"{lbl}_{src}"))
    return pd.DataFrame(rows, columns=["path", "label", "strat_key"])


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


def unwrap(m):
    return m.module if isinstance(m, nn.DataParallel) else m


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
        f"[{name:24s}] Top1={acc*100:5.2f}% | Top2={top2_acc*100:5.2f}% | "
        f"wF1={wf1:.4f} | mF1(8)={mf1_8:.4f} | bact={res['bacterial_spot_recall']*100:5.1f}% | "
        f"ylcv={res['yellow_leaf_curl_recall']*100:5.1f}% | ECE={ece:.4f} | hiErr={hi_err*100:4.1f}%"
    )
    return res


def oof_calibration(logits, gts):
    counts = collections.Counter(gts.tolist())
    strat_y = np.array([y if counts[y] >= 5 else -1 for y in gts])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(logits, dtype=np.float64)
    temps, cov90, sz90 = [], [], []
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
    return tot_loss / n, correct / n


def main():
    seed_everything(SEED)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    bs = BATCH_PER_GPU * max(1, n_gpu)
    print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {n_gpu} {[torch.cuda.get_device_name(i) for i in range(n_gpu)]} | global BS={bs}")

    train_root = find_dir_bounded("/kaggle/input", CLASSES_ORDER, max_depth=4)
    test_root = find_dir_bounded("/kaggle/input", FOLDER_TO_CLASS.keys(), max_depth=4)
    print(f"Located roots in {time.time() - t_start:.1f}s:\n  TRAIN: {train_root}\n  TEST : {test_root}")

    classes = list(CLASSES_ORDER)
    cls2idx = {c: i for i, c in enumerate(classes)}
    all_df = scan_train(train_root, classes)
    train_df, val_df = train_test_split(all_df, test_size=VAL_FRAC, stratify=all_df.strat_key, random_state=SEED)
    train_df = train_df.reset_index(drop=True)
    # Use a fast representative val subset of 9,000 images (1,000/cls, source-stratified)
    val_df = val_df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 1000), random_state=SEED)).reset_index(drop=True)
    print(f"Dataset split: train={len(train_df):,}, val={len(val_df):,}")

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
        T.RandomErasing(p=0.15, scale=(0.02, 0.12), value="random"),
    ])
    val_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_dl = DataLoader(PathDataset(train_df, train_tf), batch_size=bs, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(PathDataset(val_df, val_tf), batch_size=bs * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

    base_model = base_model.to(device)
    model = nn.DataParallel(base_model) if n_gpu > 1 else base_model
    model_ema = ModelEmaV2(unwrap(model), decay=EMA_DECAY, device=device)

    # Consistent label-smoothed criterion for BOTH train and val (fixes Stage 2b bug!)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_ep = len(train_dl)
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

        saved = ""
        if evl < best_val_loss:
            best_val_loss, best_state, best_tag = evl, copy.deepcopy(model_ema.module.state_dict()), f"ep{ep}_ema"
            saved = " * saved (EMA)"
        if vl < best_val_loss:
            best_val_loss, best_state, best_tag = vl, copy.deepcopy(unwrap(model).state_dict()), f"ep{ep}_raw"
            saved = " * saved (RAW)"

        print(
            f"Ep {ep}/{EPOCHS} | tr_loss={tot_loss/n:.4f} acc={correct/n:.4f} | "
            f"val_loss={vl:.4f} acc={va:.4f} | ema_loss={evl:.4f} acc={eva:.4f} | {time.time()-t0:.0f}s{saved}"
        )

    ckpt_out = os.path.join(OUT_DIR, "best_stage3_convnext_s.pth")
    torch.save({
        "model": best_state,
        "classes": classes,
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "best_tag": best_tag,
        "best_val_loss": best_val_loss,
        "n_params": n_params,
    }, ckpt_out)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "stage3_history.csv"), index=False)
    print(f"\nSaved best checkpoint ({best_tag}, val_loss={best_val_loss:.4f}) to {ckpt_out}")

    # -------- HELD-OUT PLAN-DOC EVALUATION (ZERO LEAKAGE) --------
    print("\n================ STAGE 3: HELD-OUT PLAN-DOC EVALUATION (n=743) ================")
    eval_model = unwrap(model)
    eval_model.load_state_dict(best_state)
    eval_model = nn.DataParallel(eval_model) if n_gpu > 1 else eval_model
    eval_model.eval()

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
            img = Image.open(self.paths[idx]).convert("RGB")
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

    test_dl = DataLoader(MultiViewTestDS(test_df), batch_size=12, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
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
        "Stage3_1view":       view_logits[:, [0], :].mean(axis=1),
        "Stage3_TTA2_HFlip":  view_logits[:, [0, 1], :].mean(axis=1),
        "Stage3_TTA6_MS":     view_logits[:, [0, 1, 2, 3, 4, 5], :].mean(axis=1),
        "Stage3_TTA8_MSFull": view_logits[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(axis=1),
        "Stage3_TTA12_5Crop": view_logits[:, [6, 7] + list(range(8, 18)), :].mean(axis=1),
        "Stage3_TTA18_Logit": view_logits.mean(axis=1),
    }

    eval_list = [evaluate_logits(sname, sl, gts, classes) for sname, sl in strategies.items()]

    np.save(os.path.join(OUT_DIR, "stage3_convnext_1view_logits.npy"), strategies["Stage3_1view"])
    np.save(os.path.join(OUT_DIR, "stage3_convnext_tta6_logits.npy"), strategies["Stage3_TTA6_MS"])
    np.save(os.path.join(OUT_DIR, "stage3_convnext_tta18_logits.npy"), strategies["Stage3_TTA18_Logit"])

    main_logits = strategies["Stage3_TTA6_MS"]
    probs = softmax_np(main_logits, 1.0)
    top2_i = np.argsort(-probs, axis=1)[:, :2]
    preds = top2_i[:, 0]
    confs = probs[np.arange(len(gts)), preds]
    top2_p = probs[np.arange(len(gts)), top2_i[:, 1]]

    rep_str = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0)
    print("\n--- Stage 3 (ConvNeXt-Small 288px + TTA6) Classification Report ---")
    print(rep_str)
    with open(os.path.join(OUT_DIR, "stage3_classification_report.txt"), "w") as f:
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
    }).to_csv(os.path.join(OUT_DIR, "stage3_predictions.csv"), index=False)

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
    ax.set_title(f"Stage 3 ConvNeXt-Small (288px, TTA6) on plan-doc (n={len(gts)}, Acc={acc_main*100:.2f}%, Macro-F1={mf1_main:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "stage3_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    summary = {
        "stage": "stage3_convnext_small_in22k_288",
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "n_params": int(n_params),
        "best_tag": best_tag,
        "best_val_loss": float(best_val_loss),
        "total_runtime_sec": round(time.time() - t_start, 1),
        "history": history,
        "eval_strategies": [{k: v for k, v in d.items() if k != "classification_report"} for d in eval_list],
        "tta6_classification_report": [d["classification_report"] for d in eval_list if d["strategy"] == "Stage3_TTA6_MS"][0],
        "calibration_1view_oof": oof_calibration(strategies["Stage3_1view"], gts),
        "calibration_tta6_oof": oof_calibration(main_logits, gts),
    }
    with open(os.path.join(OUT_DIR, "stage3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 3 finished completely in {(time.time() - t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
