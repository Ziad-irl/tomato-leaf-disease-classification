"""Stage 5a: Zero-Retrain Attention-Guided Leaf-ROI Zoom-In + ExG Vegetation Cropping
on our winning Stage 0/1 ViT-S/16 (224px, 21.7M params) + Tomato-Village Zero-Shot/OOD Audit.

Hypothesis:
  plan-doc contains many wide whole-plant / cluttered outdoor photos where the diseased leaf
  occupies only 15-40% of the frame, while balanced-classifier-plantdoc has tightly framed leaves.
  Instead of blind center crops that can hit soil/sky/hands/cages, we use ViT-S/16's own
  final-block [CLS]-to-patch self-attention map (Attention Rollout / Last-Layer CLS Attention)
  AND Excess-Green (ExG = 2G - R - B) vegetation salience to locate the diseased leaf ROI,
  crop around it at 224x224, and fuse global TTA6 + Attentive Leaf-ROI views (zero test tuning,
  zero leakage, zero retraining).
"""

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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MODEL_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"
IMG_SIZE = 224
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


def find_file(root, target_name):
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower() == target_name.lower():
                return os.path.join(dp, fn)
    raise FileNotFoundError(f"{target_name} not found under {root}")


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
        names = [e.name.strip().lower() for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= 2:
            return
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    return best_dp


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


def eval_logits(name, logits, gts, classes):
    probs = softmax_np(logits, 1.0)
    preds = probs.argmax(1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    top1 = float(accuracy_score(gts, preds))
    top2_acc = float(np.mean([gts[i] in top2[i] for i in range(len(gts))]))
    wf1 = float(f1_score(gts, preds, average="weighted", zero_division=0))
    rep = classification_report(gts, preds, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    mf1_8 = float(np.mean([rep[c]["f1-score"] for c in classes if c != "spider_mites"]))
    ece = compute_ece(probs, gts)
    nll = float(-np.log(np.clip(probs[np.arange(len(gts)), gts], 1e-12, 1.0)).mean())
    wrong = preds != gts
    hi_err = float((probs.max(1)[wrong] >= 0.80).mean()) if wrong.any() else 0.0
    print(
        f"[{name:28s}] Top1={top1*100:6.2f}% | Top2={top2_acc*100:6.2f}% | W-F1={wf1:.4f} | "
        f"8M-F1={mf1_8:.4f} | Bact={rep['bacterial_spot']['recall']*100:5.1f}% | "
        f"YLCV={rep['yellow_leaf_curl']['recall']*100:5.1f}% | ECE={ece:.4f} | NLL={nll:.4f} | HiErr={hi_err*100:4.1f}%"
    )
    return {
        "strategy": name,
        "top1": top1,
        "top2": top2_acc,
        "weighted_f1": wf1,
        "macro_f1_8": mf1_8,
        "bact_rec": rep["bacterial_spot"]["recall"],
        "ylcv_rec": rep["yellow_leaf_curl"]["recall"],
        "leaf_mold_rec": rep["leaf_mold"]["recall"],
        "ece": ece,
        "nll": nll,
        "err_conf_ge_80": hi_err,
    }


def extract_cls_attention_map(model, x_tensor):
    """Extract manual attention weights from the final 2 ViT blocks (CLS -> 14x14 patches)."""
    attn_maps = []
    hooks = []

    # Temporarily disable fused_attn on last 2 blocks so we can read exact Q@K^T softmax weights
    orig_flags = []
    target_blocks = model.blocks[-2:]
    for blk in target_blocks:
        orig_flags.append(blk.attn.fused_attn)
        blk.attn.fused_attn = False

        def _hook(mod, inp, out):
            # inp[0] is post-softmax attn weights [B, H, N, N] before attn_drop
            attn_maps.append(inp[0].detach().float().cpu())

        hooks.append(blk.attn.attn_drop.register_forward_hook(_hook))

    with torch.no_grad():
        logits = model(x_tensor)

    for h in hooks:
        h.remove()
    for blk, fl in zip(target_blocks, orig_flags):
        blk.attn.fused_attn = fl

    # Average CLS -> patch attention across heads and last 2 blocks -> [B, 14, 14]
    cls_maps = [a[:, :, 0, 1:].mean(dim=1) for a in attn_maps]
    sal = torch.stack(cls_maps, dim=0).mean(dim=0)  # [B, 196]
    return logits.float().cpu().numpy(), sal.view(-1, 14, 14).numpy()


def crop_from_heatmap(pil_img, heat_14x14, keep_frac=0.65, min_box_frac=0.45):
    """Crop tight bounding box around the top-attention region (mapped to original image coords)."""
    w, h = pil_img.size
    flat = heat_14x14.flatten()
    thr = np.quantile(flat, 1.0 - keep_frac)
    ys, xs = np.where(heat_14x14 >= thr)
    if len(xs) == 0:
        return pil_img
    x0 = (xs.min() / 14.0) * w
    x1 = ((xs.max() + 1) / 14.0) * w
    y0 = (ys.min() / 14.0) * h
    y1 = ((ys.max() + 1) / 14.0) * h

    # Ensure box is at least min_box_frac of image dimensions so we don't over-zoom onto 1 spot
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw = max(x1 - x0, w * min_box_frac)
    bh = max(y1 - y0, h * min_box_frac)
    nx0 = int(max(0, round(cx - bw / 2)))
    nx1 = int(min(w, round(cx + bw / 2)))
    ny0 = int(max(0, round(cy - bh / 2)))
    ny1 = int(min(h, round(cy + bh / 2)))
    if (nx1 - nx0) < 32 or (ny1 - ny0) < 32:
        return pil_img
    return pil_img.crop((nx0, ny0, nx1, ny1))


def crop_exg_vegetation(pil_img, min_box_frac=0.50):
    """Excess-Green (ExG = 2G - R - B) + warm-lesion foreground leaf bounding box crop."""
    arr = np.asarray(pil_img.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # Vegetation + yellow/brown chlorotic leaf index (excludes gray/blue sky & dark soil)
    exg = 2.0 * g - r - b
    sat = arr.max(axis=2) - arr.min(axis=2)
    mask = (exg > np.quantile(exg, 0.55)) | ((sat > 0.25) & (g > b))
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return pil_img
    w, h = pil_img.size
    x0 = (np.percentile(xs, 5) / 64.0) * w
    x1 = (np.percentile(xs, 95) / 64.0) * w
    y0 = (np.percentile(ys, 5) / 64.0) * h
    y1 = (np.percentile(ys, 95) / 64.0) * h
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw = max(x1 - x0, w * min_box_frac)
    bh = max(y1 - y0, h * min_box_frac)
    nx0 = int(max(0, round(cx - bw / 2)))
    nx1 = int(min(w, round(cx + bw / 2)))
    ny0 = int(max(0, round(cy - bh / 2)))
    ny1 = int(min(h, round(cy + bh / 2)))
    return pil_img.crop((nx0, ny0, nx1, ny1))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = find_file("/kaggle/input", "best_vit_s16.pth")
    test_root = find_dir_bounded("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    print(f"Checkpoint: {ckpt_path}\nTest root : {test_root}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = list(ckpt.get("classes", CLASSES_ORDER))
    cls2idx = {c: i for i, c in enumerate(classes)}

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    to_norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    # Collect sorted plan-doc paths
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
    print(f"Loaded {len(test_df)} plan-doc images")

    # Pass 1: Extract full-image 224x224 CLS attention heatmaps (in batches)
    r_full = T.Resize((IMG_SIZE, IMG_SIZE))
    r_224 = T.Compose([T.Resize(224), T.CenterCrop(224)])
    r_255 = T.Compose([T.Resize(255), T.CenterCrop(224)])
    r_288 = T.Compose([T.Resize(288), T.CenterCrop(224)])

    imgs = [Image.open(p).convert("RGB") for p in test_df.path]

    heatmaps = []
    bs = 32
    for i in range(0, len(imgs), bs):
        batch_t = torch.stack([to_norm(r_full(im)) for im in imgs[i : i + bs]]).to(device)
        _, hm = extract_cls_attention_map(model, batch_t)
        heatmaps.append(hm)
    heatmaps = np.concatenate(heatmaps, axis=0)  # [743, 14, 14]
    print(f"Extracted 743 ViT CLS attention heatmaps in {time.time() - t0:.1f}s")

    # Pass 2: Run Global TTA6 + Attention-ROI (tight 50% & medium 70%) + ExG Vegetation ROI (each x HFlip)
    # Views per image (12 views):
    #   0-5: Global TTA6 (255, 224, 288 x HFlip)
    #   6-7: Attention-ROI Medium (keep_frac=0.55, min_box=0.55 x HFlip)
    #   8-9: Attention-ROI Tight  (keep_frac=0.35, min_box=0.42 x HFlip)
    #   10-11: ExG Vegetation ROI (x HFlip)
    all_view_logits = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            batch_views = []
            for j in range(i, min(i + 16, len(imgs))):
                im = imgs[j]
                im_f = T.functional.hflip(im)
                hm = heatmaps[j]
                roi_med = crop_from_heatmap(im, hm, keep_frac=0.55, min_box_frac=0.55)
                roi_tgt = crop_from_heatmap(im, hm, keep_frac=0.35, min_box_frac=0.42)
                roi_exg = crop_exg_vegetation(im, min_box_frac=0.50)

                vs = [
                    r_255(im), r_255(im_f),
                    r_224(im), r_224(im_f),
                    r_288(im), r_288(im_f),
                    r_full(roi_med), r_full(T.functional.hflip(roi_med)),
                    r_full(roi_tgt), r_full(T.functional.hflip(roi_tgt)),
                    r_full(roi_exg), r_full(T.functional.hflip(roi_exg)),
                ]
                batch_views.append(torch.stack([to_norm(v) for v in vs], dim=0))
            x = torch.stack(batch_views, dim=0)  # [B, 12, 3, 224, 224]
            b, v, c, h, w = x.shape
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x.view(b * v, c, h, w).to(device))
            all_view_logits.append(out.float().view(b, v, -1).cpu().numpy())

    vl = np.concatenate(all_view_logits, axis=0)  # [743, 12, 9]

    strategies = {
        "ViTS16_1view":            vl[:, [0], :].mean(1),
        "ViTS16_Global_TTA6":      vl[:, [0, 1, 2, 3, 4, 5], :].mean(1),
        "ViTS16_AttnROI_Med":      vl[:, [6, 7], :].mean(1),
        "ViTS16_AttnROI_Tight":    vl[:, [8, 9], :].mean(1),
        "ViTS16_ExG_ROI":          vl[:, [10, 11], :].mean(1),
        "ViTS16_TTA6+AttnMed":     vl[:, [0, 1, 2, 3, 4, 5, 6, 7], :].mean(1),
        "ViTS16_TTA6+AttnAll":     vl[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], :].mean(1),
        "ViTS16_TTA6+ExG":         vl[:, [0, 1, 2, 3, 4, 5, 10, 11], :].mean(1),
        "ViTS16_TTA6+Attn+ExG":    vl.mean(1),
    }

    print("\n================ STAGE 5a: ATTENTION-GUIDED LEAF-ROI ZOOM RESULTS ================")
    res_list = [eval_logits(k, v, gts, classes) for k, v in strategies.items()]

    np.save(os.path.join(OUT_DIR, "stage5a_vits16_tta6_attnmed_logits.npy"), strategies["ViTS16_TTA6+AttnMed"])
    np.save(os.path.join(OUT_DIR, "stage5a_vits16_tta6_attnall_logits.npy"), strategies["ViTS16_TTA6+AttnAll"])
    np.save(os.path.join(OUT_DIR, "stage5a_vits16_all12_logits.npy"), strategies["ViTS16_TTA6+Attn+ExG"])

    # Also benchmark Stage 0/1 ViT-S/16 zero-shot on Tomato-Village/test & OOD unseen diseases!
    tv_eval = {}
    tv_test_dir = None
    for dirpath, dirnames, _ in os.walk("/kaggle/input"):
        if "plan-doc" in dirpath.lower() or "weights" in dirpath.lower():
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
                tv_in.extend([(p, cls2idx[mapped]) for p in files])
            else:
                tv_ood.extend([(p, folder) for p in files])

        def _infer(paths):
            outs = []
            with torch.no_grad():
                for i in range(0, len(paths), 32):
                    bt = torch.stack([to_norm(r_255(Image.open(p).convert("RGB"))) for p in paths[i : i + 32]]).to(device)
                    with torch.autocast("cuda", dtype=torch.float16):
                        outs.append(model(bt).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        if tv_in:
            in_l = _infer([r[0] for r in tv_in])
            in_g = np.array([r[1] for r in tv_in])
            in_p = softmax_np(in_l, 1.0)
            tv_eval["in_dist_n"] = len(in_g)
            tv_eval["in_dist_zero_shot_top1"] = float(accuracy_score(in_g, in_p.argmax(1)))
            if tv_ood:
                ood_l = _infer([r[0] for r in tv_ood])
                ood_p = softmax_np(ood_l, 1.0)
                id_e = -np.log(np.exp(in_l - in_l.max(1, keepdims=True)).sum(1)) - in_l.max(1)
                ood_e = -np.log(np.exp(ood_l - ood_l.max(1, keepdims=True)).sum(1)) - ood_l.max(1)
                y_ood = np.concatenate([np.zeros(len(in_l)), np.ones(len(ood_l))])
                tv_eval["ood_n"] = len(ood_l)
                tv_eval["ood_msp_auroc"] = float(roc_auc_score(y_ood, np.concatenate([1.0 - in_p.max(1), 1.0 - ood_p.max(1)])))
                tv_eval["ood_energy_auroc"] = float(roc_auc_score(y_ood, np.concatenate([id_e, ood_e])))
            print(f"\n[ViT-S/16 Tomato-Village Zero-Shot + OOD] {tv_eval}")

    summary = {
        "stage": "stage5a_attention_guided_leaf_roi_zoom",
        "runtime_sec": round(time.time() - t0, 1),
        "strategies": res_list,
        "tomato_village_zero_shot_and_ood": tv_eval,
    }
    with open(os.path.join(OUT_DIR, "stage5a_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nStage 5a finished in {summary['runtime_sec']}s!")


if __name__ == "__main__":
    main()
