"""Stage D2 + D3 (v3) — Multi-Level Deduplication, Zero-Leakage Shield & 4-Family Label-Noise Forensics.

Audits ALL approved Train Pool datasets and ALL 5 Strict Unseen Holdout datasets:
  Train Pool:
    1. balanced-classifier-plantdoc (_v64_ originals only; strips _aug_ copies)
    2. CCMT Ghana (ID + OOD verticillium wilt)
    3. Sylhet Bangladesh (Full 640x640 + non-tiny Leaf Crops + OOD)
    4. Eng-2026 E1 (Hossain et al. 2025) & Target (Rachin et al.)
    5. SLIF-Tomato Sri Lanka (Raw_Dataset 890 unaugmented field originals)
  5-Region Strict Unseen Holdout Suite (NEVER trained on — verified 0.00% leakage):
    1. plan-doc (n=743, 9 classes)
    2. FieldPlant Cameroon (unique full images + leaf crops)
    3. PlantWild Global (8 classes)
    4. Eng-2026 E2 (Sheikh et al. 2026)
    5. Taiwan Tomato Leaves (Huang & Chang Mendeley, 3 ID + 3 OOD classes)

Deduplication & Leakage Shield (Zero False Positives, Zero Leakage):
  - Layer 1: Exact MD5
  - Layer 2: Tight Perceptual dHash <= 2 (orig + HFlip) — exact resized/re-encoded copies only
  - Layer 3: Frozen DINOv2-B/14 (LVD-142M) GPU cosine >= 0.96 across ALL Train (incl. all 48.6k balanced_orig!) vs ALL 5 Holdouts,
             plus within-dataset DINOv2 clustering (>= 0.96) for leak-free grouped splits!

Label-Noise Forensics (Stage D3):
  - 4 diverse trained models (ViT-S/16, Swin-B/224, ConvNeXt-B/224, DG-Cosine-Swin-B/224)
    + Within-dataset DINOv2 k-NN (domain-shift immune!)
  - Exports 4x5 visual contact sheets of worst suspect images per dataset + near-dup proof PNG
  - Saves clean_multidomain_manifest_v1.json.gz + d2_d3_integrity_summary.json
"""

import collections
import csv
import gzip
import hashlib
import json
import math
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPUS = torch.cuda.device_count()
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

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
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES_ORDER)}
BLIGHT_MERGED = -1
OOD_LABEL = -2

print(f"Device: {DEVICE} (GPUs={N_GPUS}) | PyTorch {torch.__version__} | timm {timm.__version__}")
print("\n=== /kaggle/input directory inventory ===")
ALL_INPUT_DIRS = []
for root_base in ("/kaggle/input", "/kaggle/input/datasets", "/kaggle/input/notebooks"):
    if not os.path.isdir(root_base):
        continue
    for d in sorted(os.listdir(root_base)):
        p = os.path.join(root_base, d)
        if not os.path.isdir(p) or d in ("datasets", "notebooks"):
            continue
        if root_base in ("/kaggle/input/datasets", "/kaggle/input/notebooks"):
            for slug in sorted(os.listdir(p)):
                sp = os.path.join(p, slug)
                if os.path.isdir(sp):
                    ALL_INPUT_DIRS.append(sp)
                    print(f"  {sp:85s} -> {sorted(os.listdir(sp))[:6]}")
        else:
            ALL_INPUT_DIRS.append(p)
            print(f"  {p:85s} -> {sorted(os.listdir(p))[:6]}")


def find_input_dir(*keywords):
    for p in ALL_INPUT_DIRS:
        pl = p.lower()
        if all(k.lower() in pl for k in keywords):
            return p
    raise FileNotFoundError(f"Could not find input dir matching {keywords}. Available: {ALL_INPUT_DIRS}")


def find_file_recursive(root, filename):
    for r, _, files in os.walk(root):
        if filename in files:
            return os.path.join(r, filename)
    return None


def compute_dhash64(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.BILINEAR)
    px = np.asarray(gray, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def inspect_image_meta(item):
    path = item["path"]
    bbox = item.get("bbox")
    try:
        with open(path, "rb") as f:
            raw = f.read()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(path) as im:
            w, h = im.size
            if bbox is None:
                # Fast JPEG draft downsample for huge multi-megapixel field photos
                try:
                    im.draft("RGB", (512, 512))
                except Exception:
                    pass
                im = im.convert("RGB")
                cw, ch = w, h
            else:
                im = im.convert("RGB")
                x1, y1, x2, y2 = bbox
                x1 = max(0, min(w - 1, int(round(x1 * w))))
                y1 = max(0, min(h - 1, int(round(y1 * h))))
                x2 = max(x1 + 1, min(w, int(round(x2 * w))))
                y2 = max(y1 + 1, min(h, int(round(y2 * h))))
                im = im.crop((x1, y1, x2, y2))
                cw, ch = im.size
                md5 = hashlib.md5(f"{md5}:{x1},{y1},{x2},{y2}".encode()).hexdigest()
            dh = compute_dhash64(im)
            dh_flip = compute_dhash64(im.transpose(Image.FLIP_LEFT_RIGHT))
        aspect = max(cw, ch) / max(1, min(cw, ch))
        return {
            **item,
            "ok": True,
            "w": cw,
            "h": ch,
            "aspect": round(aspect, 3),
            "tiny": (min(cw, ch) < 64),
            "extreme_aspect": (aspect > 4.0),
            "md5": md5,
            "dhash": dh,
            "dhash_flip": dh_flip,
        }
    except Exception as e:
        return {**item, "ok": False, "error": str(e)[:120]}


def map_class_name(raw_name):
    s = raw_name.lower().replace("_", " ").replace("-", " ").strip()
    if "bacterial wilt" in s:
        return OOD_LABEL
    if "bacterial" in s:
        return CLS_TO_IDX["bacterial_spot"]
    if "early blight" in s:
        return CLS_TO_IDX["early_blight"]
    if "late blight" in s:
        return CLS_TO_IDX["late_blight"]
    if "health" in s or s == "tomato leaf" or s == "healthy leaf":
        return CLS_TO_IDX["healthy"]
    if "black mold" in s or "black leaf mold" in s or "black spot" in s:
        return OOD_LABEL
    if "gray" in s or "grey" in s or "brown spot" in s or "target" in s:
        return OOD_LABEL
    if "powdery" in s or "wilt" in s or "vertic" in s or "miner" in s:
        return OOD_LABEL
    if "leaf mold" in s or "mold" in s:
        return CLS_TO_IDX["leaf_mold"]
    if "mosaic" in s:
        return CLS_TO_IDX["mosaic_virus"]
    if "septoria" in s:
        return CLS_TO_IDX["septoria_spot"]
    if "spider" in s or "mite" in s:
        return CLS_TO_IDX["spider_mites"]
    if "yellow" in s or "curl" in s or "ylcv" in s:
        return CLS_TO_IDX["yellow_leaf_curl"]
    if "blight" in s:
        return BLIGHT_MERGED
    return OOD_LABEL


def parse_yolo_yaml_names(yaml_path):
    names = {}
    if not yaml_path or not os.path.isfile(yaml_path):
        return names
    txt = open(yaml_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt, re.S)
    if m:
        parts = [p.strip().strip("'\"") for p in m.group(1).split(",") if p.strip()]
        return {i: v for i, v in enumerate(parts)}
    in_names = False
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if not s or (not s[0].isdigit() and not s.startswith("-")):
                if ":" in s and not s.startswith("#"):
                    break
            m2 = re.match(r"(\d+)\s*:\s*(.+)", s)
            if m2:
                names[int(m2.group(1))] = m2.group(2).strip().strip("'\"")
            elif s.startswith("- "):
                names[len(names)] = s[2:].strip().strip("'\"")
    return names


# ---------------------------------------------------------------------------
# Dataset Loaders (Verified Exact Folder Discovery)
# ---------------------------------------------------------------------------
def load_plan_doc():
    root = find_input_dir("plan-doc")
    items = []
    folders_seen = collections.Counter()
    for r, _, files in os.walk(root):
        imgs = [fn for fn in sorted(files) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        if not imgs:
            continue
        folder = os.path.basename(r).strip()
        lbl = map_class_name(folder)
        folders_seen[(folder, lbl)] += len(imgs)
        if lbl >= 0:
            for fn in imgs:
                items.append({
                    "dataset": "HOLDOUT_plan_doc",
                    "role": "holdout",
                    "path": os.path.join(r, fn),
                    "label": lbl,
                    "raw_class": folder,
                    "group_id": fn,
                })
    print(f"  plan-doc folders: {dict(folders_seen)}")
    return items


def load_balanced_v64():
    root = find_input_dir("balanced-classifier")
    items = []
    aug_count = 0
    for r, _, files in os.walk(root):
        folder = os.path.basename(r).lower().strip()
        if folder in CLS_TO_IDX:
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() not in IMG_EXTS:
                    continue
                if "_aug_" in fn.lower():
                    aug_count += 1
                    continue
                items.append({
                    "dataset": "TRAIN_balanced_orig",
                    "role": "train",
                    "path": os.path.join(r, fn),
                    "label": CLS_TO_IDX[folder],
                    "raw_class": folder,
                    "group_id": f"bal_{folder}_{fn}",
                })
    print(f"  balanced-classifier-plantdoc: kept {len(items)} originals; skipped {aug_count} _aug_ copies")
    return items, {"aug_skipped": aug_count, "orig_kept": len(items)}


def load_ccmt_ghana():
    root = find_input_dir("crop-pest")
    items = []
    folders_seen = collections.Counter()
    for r, _, files in os.walk(root):
        imgs = [fn for fn in sorted(files) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        if not imgs:
            continue
        if "tomato" not in r.lower():
            continue
        folder = os.path.basename(r).strip()
        lbl = map_class_name(folder)
        folders_seen[(folder, lbl)] += len(imgs)
        for fn in imgs:
            items.append({
                "dataset": "TRAIN_CCMT_Ghana",
                "role": "train",
                "path": os.path.join(r, fn),
                "label": lbl,
                "raw_class": folder,
                "group_id": f"ccmt_{folder}_{fn}",
            })
    print(f"  CCMT Ghana folders: {dict(folders_seen)}")
    return items


def load_sylhet_bd():
    root = find_input_dir("tomato-leaf-diseases-detection")
    yml = find_file_recursive(root, "data.yaml")
    names = parse_yolo_yaml_names(yml) or {
        0: "Bacterial Spot", 1: "Early_Blight", 2: "Healthy", 3: "Late_blight",
        4: "Leaf Mold", 5: "Target_Spot", 6: "black spot",
    }
    items_full, items_crop = [], []
    seen_img = set()
    for r, _, files in os.walk(root):
        if os.path.basename(r).lower() != "labels":
            continue
        img_dir = os.path.join(os.path.dirname(r), "images")
        if not os.path.isdir(img_dir):
            continue
        for fn in sorted(files):
            if not fn.endswith(".txt"):
                continue
            stem = os.path.splitext(fn)[0]
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
                cand = os.path.join(img_dir, stem + ext)
                if os.path.isfile(cand):
                    img_path = cand
                    break
            if not img_path or img_path in seen_img:
                continue
            seen_img.add(img_path)
            lines = [l.strip() for l in open(os.path.join(r, fn), errors="replace") if l.strip()]
            boxes = []
            for ln in lines:
                ps = ln.split()
                if len(ps) >= 5:
                    cid = int(float(ps[0]))
                    cx, cy, bw, bh = map(float, ps[1:5])
                    if bw > 0.03 and bh > 0.03:
                        raw_c = names.get(cid, str(cid))
                        lbl = map_class_name(raw_c)
                        boxes.append((lbl, raw_c, (max(0.0, cx - bw * 0.55), max(0.0, cy - bh * 0.55),
                                                   min(1.0, cx + bw * 0.55), min(1.0, cy + bh * 0.55))))
            if not boxes:
                continue
            base_grp = stem.split(".rf.")[0]
            uniq_lbls = {b[0] for b in boxes}
            if len(uniq_lbls) == 1:
                items_full.append({
                    "dataset": "TRAIN_Sylhet_BD_Full",
                    "role": "train",
                    "path": img_path,
                    "label": boxes[0][0],
                    "raw_class": boxes[0][1],
                    "group_id": f"syl_{base_grp}",
                })
            for lbl, raw_c, bb in boxes:
                items_crop.append({
                    "dataset": "TRAIN_Sylhet_BD_Crop",
                    "role": "train",
                    "path": img_path,
                    "bbox": bb,
                    "label": lbl,
                    "raw_class": raw_c,
                    "group_id": f"syl_{base_grp}",
                })
    return items_full, items_crop


def load_eng2026():
    root = find_input_dir("eng-2026")
    man = find_file_recursive(root, "image_manifest.csv")
    man_dir = os.path.dirname(man)
    train_items, holdout_e2 = [], []
    with open(man, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"].strip()
            if ds.endswith("_sample"):
                continue
            rel = row["relative_path"].strip().replace("\\", "/")
            p = os.path.join(man_dir, rel)
            if not os.path.isfile(p):
                continue
            raw_c = row["canonical_label"].strip()
            lbl = map_class_name(raw_c)
            rec = {
                "dataset": "HOLDOUT_Eng2026_E2" if ds == "E2" else f"TRAIN_Eng2026_{ds}",
                "role": "holdout" if ds == "E2" else "train",
                "path": p,
                "label": lbl,
                "raw_class": raw_c,
                "source_doi": row.get("source_doi", ""),
                "group_id": f"eng_{ds}_{row.get('image_id', os.path.basename(p))}",
            }
            if ds == "E2":
                holdout_e2.append(rec)
            else:
                train_items.append(rec)
    print(f"  Eng-2026: train={len(train_items)}, holdout_E2={len(holdout_e2)}")
    return train_items, holdout_e2


def load_slif_tomato():
    root = find_input_dir("slif-tomato")
    raw_dir = os.path.join(root, "Raw_Dataset")
    items = []
    folders_seen = collections.Counter()
    for r, _, files in os.walk(raw_dir):
        imgs = [fn for fn in sorted(files) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        if not imgs:
            continue
        bn = os.path.basename(r).strip()
        lbl = map_class_name(bn)
        folders_seen[(bn, lbl)] += len(imgs)
        for fn in imgs:
            items.append({
                "dataset": "TRAIN_SLIF_SriLanka",
                "role": "train",
                "path": os.path.join(r, fn),
                "label": lbl,
                "raw_class": bn,
                "group_id": f"slif_{os.path.splitext(fn)[0]}",
            })
    print(f"  SLIF-Tomato Raw_Dataset folders: {dict(folders_seen)}")
    return items


def load_taiwan_holdout():
    root = find_input_dir("taiwan-tomato")
    items = []
    folders_seen = collections.Counter()
    for r, _, files in os.walk(root):
        imgs = [fn for fn in sorted(files) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        if not imgs:
            continue
        bn = os.path.basename(r).strip()
        lbl = map_class_name(bn)
        folders_seen[(bn, lbl)] += len(imgs)
        for fn in imgs:
            items.append({
                "dataset": "HOLDOUT_Taiwan",
                "role": "holdout",
                "path": os.path.join(r, fn),
                "label": lbl,
                "raw_class": bn,
                "group_id": f"tw_{bn}_{fn}",
            })
    print(f"  Taiwan folders: {dict(folders_seen)}")
    return items


def load_fieldplant_holdout():
    """Load unique FieldPlant Cameroon full tomato images (fast & clean for leakage audit)."""
    root = find_input_dir("fieldplant")
    yml = find_file_recursive(root, "data.yaml")
    names = parse_yolo_yaml_names(yml)
    tomato_cids = {cid: nm for cid, nm in names.items() if "tomato" in nm.lower()}
    items = []
    seen = set()
    for r, _, files in os.walk(root):
        if os.path.basename(r).lower() != "labels":
            continue
        img_dir = os.path.join(os.path.dirname(r), "images")
        if not os.path.isdir(img_dir):
            continue
        for fn in sorted(files):
            if not fn.endswith(".txt"):
                continue
            lines = [l.strip() for l in open(os.path.join(r, fn), errors="replace") if l.strip()]
            t_lbls = []
            for ln in lines:
                ps = ln.split()
                if len(ps) >= 5:
                    cid = int(float(ps[0]))
                    if cid in tomato_cids:
                        rc = tomato_cids[cid]
                        t_lbls.append((map_class_name(rc), rc))
            if not t_lbls:
                continue
            stem = os.path.splitext(fn)[0]
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG"):
                cand = os.path.join(img_dir, stem + ext)
                if os.path.isfile(cand):
                    img_path = cand
                    break
            if not img_path or img_path in seen:
                continue
            seen.add(img_path)
            items.append({
                "dataset": "HOLDOUT_FieldPlant_CM",
                "role": "holdout",
                "path": img_path,
                "label": t_lbls[0][0],
                "raw_class": t_lbls[0][1],
                "group_id": f"fp_{stem}",
            })
    print(f"  FieldPlant Cameroon unique tomato images: {len(items)}")
    return items


def load_plantwild_holdout():
    root = find_input_dir("plantwild")
    items = []
    folders_seen = collections.Counter()
    for r, _, files in os.walk(root):
        imgs = [fn for fn in sorted(files) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        if not imgs:
            continue
        bn = os.path.basename(r).lower().strip()
        if "tomato" not in bn:
            continue
        lbl = map_class_name(bn)
        folders_seen[(bn, lbl)] += len(imgs)
        if lbl != OOD_LABEL:
            for fn in imgs:
                items.append({
                    "dataset": "HOLDOUT_PlantWild",
                    "role": "holdout",
                    "path": os.path.join(r, fn),
                    "label": lbl,
                    "raw_class": bn,
                    "group_id": f"pw_{bn}_{fn}",
                })
    print(f"  PlantWild folders: {dict(folders_seen)}")
    return items


# ---------------------------------------------------------------------------
# STEP 1: Load & Assert All 10 Datasets Non-Empty
# ---------------------------------------------------------------------------
print("\n=== [STAGE D2] Loading all candidate Train & Holdout datasets ===")
bal_items, bal_meta = load_balanced_v64()
ccmt_items = load_ccmt_ghana()
syl_full, syl_crop = load_sylhet_bd()
eng_train, eng_e2 = load_eng2026()
slif_items = load_slif_tomato()

pd_items = load_plan_doc()
fp_items = load_fieldplant_holdout()
pw_items = load_plantwild_holdout()
tw_items = load_taiwan_holdout()

all_datasets = {
    "TRAIN_balanced_orig": bal_items,
    "TRAIN_CCMT_Ghana": ccmt_items,
    "TRAIN_Sylhet_BD_Full": syl_full,
    "TRAIN_Sylhet_BD_Crop": syl_crop,
    "TRAIN_Eng2026_E1_Target": eng_train,
    "TRAIN_SLIF_SriLanka": slif_items,
    "HOLDOUT_plan_doc": pd_items,
    "HOLDOUT_FieldPlant_CM": fp_items,
    "HOLDOUT_PlantWild": pw_items,
    "HOLDOUT_Eng2026_E2": eng_e2,
    "HOLDOUT_Taiwan": tw_items,
}
for name, lst in all_datasets.items():
    assert len(lst) > 0, f"Dataset {name} loaded 0 items! Fix loader."
    cc = collections.Counter(x["label"] for x in lst)
    print(f"  {name:26s}: raw={len(lst):6d} | labels={dict(sorted(cc.items()))}")

print("\n=== Hashing & quality-checking all images (ThreadPool) ===")
inspected = {}
quality_stats = {}
for name, lst in all_datasets.items():
    t_s = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(inspect_image_meta, lst))
    ok_res = [r for r in res if r.get("ok")]
    corrupt = len(res) - len(ok_res)
    tiny = sum(1 for r in ok_res if r["tiny"])
    ext_asp = sum(1 for r in ok_res if r["extreme_aspect"])
    ws = [r["w"] for r in ok_res]
    hs = [r["h"] for r in ok_res]
    inspected[name] = ok_res
    quality_stats[name] = {
        "raw": len(res),
        "ok": len(ok_res),
        "corrupt": corrupt,
        "tiny_lt64": tiny,
        "extreme_aspect_gt4": ext_asp,
        "median_w": int(np.median(ws)) if ws else 0,
        "median_h": int(np.median(hs)) if hs else 0,
    }
    print(f"  {name:26s}: ok={len(ok_res):6d} corrupt={corrupt} tiny={tiny:3d} aspect>4={ext_asp} "
          f"med={quality_stats[name]['median_w']}x{quality_stats[name]['median_h']} ({time.time()-t_s:.1f}s)")


# ---------------------------------------------------------------------------
# STEP 2: Exact MD5 + Tight dHash <= 2 Deduplication (Zero False Positives!)
# ---------------------------------------------------------------------------
print("\n=== [STAGE D2] Exact MD5 + Tight dHash <= 2 Leakage & Dedup Audit ===")
holdout_names = [k for k in inspected if k.startswith("HOLDOUT_")]
train_names = [k for k in inspected if k.startswith("TRAIN_")]

holdout_md5 = {hn: {r["md5"] for r in inspected[hn]} for hn in holdout_names}
holdout_dh = {hn: np.array([r["dhash"] for r in inspected[hn]], dtype=np.uint64) for hn in holdout_names}

LUT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def min_hamming_batch(q_arr: np.ndarray, ref_arr: np.ndarray, thresh: int = 2):
    if len(q_arr) == 0 or len(ref_arr) == 0:
        return np.zeros(len(q_arr), dtype=bool)
    out = np.zeros(len(q_arr), dtype=bool)
    for i in range(0, len(q_arr), 512):
        q = q_arr[i:i + 512][:, None]
        xor = np.bitwise_xor(q, ref_arr[None, :])
        bv = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1], 8)
        out[i:i + 512] = (LUT8[bv].sum(axis=2).min(axis=1) <= thresh)
    return out

dedup_report = {"within_dataset": {}, "train_vs_holdout_leakage_hash": {}}
clean_after_hash = {}

for name in train_names + holdout_names:
    recs = inspected[name]
    seen_md5 = set()
    kept_md5 = []
    md5_dups = 0
    for r in recs:
        if r["md5"] in seen_md5:
            md5_dups += 1
            continue
        seen_md5.add(r["md5"])
        kept_md5.append(r)

    # Exact dHash==0 (orig or HFlip) within-dataset dedup (exact resized/flipped copies)
    seen_dh = set()
    kept_dh = []
    dh_dups = 0
    for r in kept_md5:
        if r["dhash"] in seen_dh or r["dhash_flip"] in seen_dh:
            dh_dups += 1
            continue
        seen_dh.add(r["dhash"])
        kept_dh.append(r)

    dedup_report["within_dataset"][name] = {
        "before": len(recs),
        "md5_dups_removed": md5_dups,
        "exact_dhash0_dups_removed": dh_dups,
        "after_within_hash": len(kept_dh),
    }

    if name.startswith("TRAIN_"):
        q_dh = np.array([r["dhash"] for r in kept_dh], dtype=np.uint64)
        q_fl = np.array([r["dhash_flip"] for r in kept_dh], dtype=np.uint64)
        blocked_any = np.zeros(len(kept_dh), dtype=bool)
        leak_by_h = {}
        for hn in holdout_names:
            m_md5 = np.array([r["md5"] in holdout_md5[hn] for r in kept_dh], dtype=bool)
            m_dh = min_hamming_batch(q_dh, holdout_dh[hn], thresh=2) | min_hamming_batch(q_fl, holdout_dh[hn], thresh=2)
            m_tot = m_md5 | m_dh
            leak_by_h[hn] = {"md5": int(m_md5.sum()), "dhash_le2": int(m_dh.sum()), "total_blocked": int(m_tot.sum())}
            blocked_any |= m_tot
        dedup_report["train_vs_holdout_leakage_hash"][name] = leak_by_h
        final_kept = [r for r, b in zip(kept_dh, blocked_any) if not b]
        print(f"  {name:26s}: {len(recs):5d} -> within(-{md5_dups} md5, -{dh_dups} dH0)={len(kept_dh):5d} "
              f"-> holdout_hash_blocked={int(blocked_any.sum()):3d} -> kept={len(final_kept):5d}")
        clean_after_hash[name] = final_kept
    else:
        print(f"  {name:26s}: {len(recs):5d} -> within(-{md5_dups} md5, -{dh_dups} dH0)={len(kept_dh):5d} (HOLDOUT)")
        clean_after_hash[name] = kept_dh


# ---------------------------------------------------------------------------
# STEP 3: Frozen DINOv2-B/14 Embedding Near-Duplicate Shield (ALL Datasets!)
# ---------------------------------------------------------------------------
print("\n=== [STAGE D2] Frozen DINOv2-B/14 Embedding Extraction & Near-Dup Audit (GPU) ===")
dino_tf = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

class MetaImageDS(Dataset):
    def __init__(self, records, tf):
        self.records = records
        self.tf = tf
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(r["path"]) as im:
            if r.get("bbox") is None:
                try:
                    im.draft("RGB", (512, 512))
                except Exception:
                    pass
                im = im.convert("RGB")
            else:
                im = im.convert("RGB")
                w, h = im.size
                x1, y1, x2, y2 = r["bbox"]
                im = im.crop((max(0, int(round(x1*w))), max(0, int(round(y1*h))),
                              min(w, int(round(x2*w))), min(h, int(round(y2*h)))))
            return self.tf(im), i

dino_model = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
dino_model.eval().to(DEVICE)
if N_GPUS > 1:
    dino_model = nn.DataParallel(dino_model)

@torch.no_grad()
def extract_dino_embs(records, batch_size=256):
    ds = MetaImageDS(records, dino_tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    embs = np.zeros((len(records), 768), dtype=np.float32)
    for x, idxs in dl:
        x = x.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            feat = dino_model(x)
            feat = F.normalize(feat.float(), dim=-1)
        embs[idxs.numpy()] = feat.cpu().numpy()
    return embs

emb_store = {}
for name in holdout_names + train_names:
    t_s = time.time()
    emb_store[name] = extract_dino_embs(clean_after_hash[name])
    print(f"  DINOv2 emb {name:26s}: shape={emb_store[name].shape} ({time.time()-t_s:.1f}s)")

del dino_model
torch.cuda.empty_cache()

# 3a. Cross-dataset DINOv2 near-duplicate check: EVERY Train set (incl. ALL 48k balanced_orig!) vs ALL 5 Holdouts!
dino_leak_report = {}
near_dup_examples = []
for tn in train_names:
    Et = torch.from_numpy(emb_store[tn]).to(DEVICE)
    recs_t = clean_after_hash[tn]
    dino_leak_report[tn] = {}
    blocked_dino = np.zeros(len(recs_t), dtype=bool)
    for hn in holdout_names:
        Eh = torch.from_numpy(emb_store[hn]).to(DEVICE)
        max_sim = np.zeros(len(recs_t), dtype=np.float32)
        arg_sim = np.zeros(len(recs_t), dtype=np.int64)
        for i in range(0, len(recs_t), 1024):
            sims = Et[i:i+1024] @ Eh.T
            mv, mi = sims.max(dim=1)
            max_sim[i:i+1024] = mv.cpu().numpy()
            arg_sim[i:i+1024] = mi.cpu().numpy()
        hits = np.where(max_sim >= 0.96)[0]
        dino_leak_report[tn][hn] = {
            "cosine_ge_096": int(len(hits)),
            "max_sim": round(float(max_sim.max()), 4) if len(max_sim) else 0.0,
        }
        blocked_dino[hits] = True
        for ti in hits[:4]:
            near_dup_examples.append((recs_t[ti], clean_after_hash[hn][arg_sim[ti]], float(max_sim[ti])))
    for r, b in zip(recs_t, blocked_dino):
        r["dino_holdout_blocked"] = bool(b)
    print(f"  DINOv2 vs Holdouts | {tn:24s}: total_blocked={int(blocked_dino.sum()):3d} | { {h: dino_leak_report[tn][h]['cosine_ge_096'] for h in holdout_names} }")

# 3b. Within-dataset DINOv2 near-duplicate clustering (cosine >= 0.96) for all real-field datasets
field_train_names = [n for n in train_names if n != "TRAIN_balanced_orig"]
within_dino_stats = {}
for tn in field_train_names:
    E = torch.from_numpy(emb_store[tn]).to(DEVICE)
    N = len(E)
    parent = list(range(N))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    n_pairs = 0
    for i in range(0, N, 512):
        sims = (E[i:i+512] @ E.T).cpu().numpy()
        for r_off in range(sims.shape[0]):
            gi = i + r_off
            js = np.where(sims[r_off, gi + 1:] >= 0.96)[0] + gi + 1
            for gj in js:
                union(gi, int(gj))
                n_pairs += 1
    clusters = collections.Counter(find(i) for i in range(N))
    multi = sum(1 for c, sz in clusters.items() if sz > 1)
    for i, r in enumerate(clean_after_hash[tn]):
        r["dino_cluster"] = f"{tn}_c{find(i)}"
    within_dino_stats[tn] = {
        "n_items": N,
        "n_unique_clusters": len(clusters),
        "n_multi_item_clusters": multi,
        "n_near_dup_pairs_ge096": n_pairs,
    }
    print(f"  Within DINOv2 clusters | {tn:24s}: {N:5d} items -> {len(clusters):5d} clusters ({multi:3d} multi-item, {n_pairs:4d} pairs>=0.96)")


# ---------------------------------------------------------------------------
# STEP 4: [STAGE D3] 4-Family Consensus + Within-Dataset DINOv2 k-NN Label Audit
# ---------------------------------------------------------------------------
print("\n=== [STAGE D3] Loading 4 Diverse Trained Classifiers for Label-Noise Forensics ===")

class DGCosineSwinClassifier(nn.Module):
    def __init__(self, model_name="swin_base_patch4_window7_224.ms_in22k_ft_in1k", num_classes=9):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.feat_dim = self.backbone.num_features
        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(0.25) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        nn.init.xavier_uniform_(self.prototypes)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
    def forward(self, x):
        f = self.feat_norm(self.backbone(x))
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 28.0)
        emb = F.normalize(f, p=2, dim=-1)
        return scale * F.linear(emb, w)

def unwrap_sd(sd):
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    return {k.replace("module.", ""): v for k, v in sd.items()}

def load_4_models():
    models = {}
    p_vit = find_file_recursive(find_input_dir("vit-s16"), "best_vit_s16.pth")
    m = timm.create_model("vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=False, num_classes=9)
    m.load_state_dict(unwrap_sd(torch.load(p_vit, map_location="cpu", weights_only=False)), strict=False)
    models["ViT_S16"] = m.eval().to(DEVICE)

    p_swin = find_file_recursive(find_input_dir("stage-5b"), "best_stage5b_swin_b_224.pth")
    m = timm.create_model("swin_base_patch4_window7_224.ms_in22k_ft_in1k", pretrained=False, num_classes=9)
    m.load_state_dict(unwrap_sd(torch.load(p_swin, map_location="cpu", weights_only=False)), strict=True)
    models["Swin_B224"] = m.eval().to(DEVICE)

    p_cnx = find_file_recursive(find_input_dir("stage-6"), "best_stage6_convnext_b_224.pth")
    m = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=False, num_classes=9)
    m.load_state_dict(unwrap_sd(torch.load(p_cnx, map_location="cpu", weights_only=False)), strict=True)
    models["ConvNeXt_B224"] = m.eval().to(DEVICE)

    p_dg = find_file_recursive(find_input_dir("stage-8"), "best_stage8_dg_swin_b_224.pth")
    m = DGCosineSwinClassifier()
    m.load_state_dict(unwrap_sd(torch.load(p_dg, map_location="cpu", weights_only=False)), strict=True)
    models["DG_Swin_B224"] = m.eval().to(DEVICE)
    print(f"  Loaded all 4 models cleanly: {list(models.keys())}")
    return models

cls_models = load_4_models()

@torch.no_grad()
def predict_4_models(records, batch_size=128):
    ds = MetaImageDS(records, dino_tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    probs_dict = {mn: np.zeros((len(records), 9), dtype=np.float32) for mn in cls_models}
    for x, idxs in dl:
        x = x.to(DEVICE, non_blocking=True)
        idx_np = idxs.numpy()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for mn, m in cls_models.items():
                probs_dict[mn][idx_np] = F.softmax(m(x).float(), dim=-1).cpu().numpy()
    return probs_dict

def compute_within_dataset_knn(embs, labels, k=15):
    E = torch.from_numpy(embs).to(DEVICE)
    N = len(E)
    lbl_arr = np.array(labels)
    valid_mask = (lbl_arr >= 0) | (lbl_arr == BLIGHT_MERGED)
    knn_pred = np.full(N, -99, dtype=np.int32)
    knn_agree_frac = np.ones(N, dtype=np.float32)
    if valid_mask.sum() < k + 2:
        return knn_pred, knn_agree_frac
    for i in range(0, N, 512):
        sims = (E[i:i+512] @ E.T).cpu().numpy()
        for r_off in range(sims.shape[0]):
            gi = i + r_off
            if not valid_mask[gi]:
                continue
            sims[r_off, gi] = -999.0
            sims[r_off, ~valid_mask] = -999.0
            topk = np.argpartition(sims[r_off], -k)[-k:]
            nb_lbls = lbl_arr[topk]
            cnt = collections.Counter(nb_lbls.tolist())
            knn_pred[gi] = cnt.most_common(1)[0][0]
            knn_agree_frac[gi] = cnt[lbl_arr[gi]] / float(k)
    return knn_pred, knn_agree_frac

def render_contact_sheet(suspects, title, out_path, max_n=20):
    if not suspects:
        return
    items = suspects[:max_n]
    cols = 5
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.4 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.flatten():
        ax.axis("off")
    for idx, sp in enumerate(items):
        r_i, c_i = divmod(idx, cols)
        ax = axes[r_i, c_i]
        try:
            with Image.open(sp["path"]) as im:
                im = im.convert("RGB")
                if sp.get("bbox") is not None:
                    w, h = im.size
                    x1, y1, x2, y2 = sp["bbox"]
                    im = im.crop((max(0, int(round(x1*w))), max(0, int(round(y1*h))),
                                  min(w, int(round(x2*w))), min(h, int(round(y2*h)))))
                ax.imshow(im.resize((224, 224)))
        except Exception:
            pass
        ax.set_title(sp["caption"], fontsize=8, pad=3)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=120)
    plt.close(fig)

# Stratified 4,500 sample of balanced_orig (500/class) for D3 forensics
rng = np.random.RandomState(42)
bal_by_c = collections.defaultdict(list)
for idx, r in enumerate(clean_after_hash["TRAIN_balanced_orig"]):
    bal_by_c[r["label"]].append(idx)
bal_sample_idxs = []
for c in range(9):
    pool = bal_by_c[c]
    bal_sample_idxs.extend(rng.choice(pool, size=min(500, len(pool)), replace=False).tolist())
bal_sample_recs = [clean_after_hash["TRAIN_balanced_orig"][i] for i in bal_sample_idxs]
bal_sample_embs = emb_store["TRAIN_balanced_orig"][bal_sample_idxs]

d3_report = {}
audit_targets = [
    ("TRAIN_balanced_sample4500", bal_sample_recs, bal_sample_embs),
    ("TRAIN_CCMT_Ghana", clean_after_hash["TRAIN_CCMT_Ghana"], emb_store["TRAIN_CCMT_Ghana"]),
    ("TRAIN_Sylhet_BD_Full", clean_after_hash["TRAIN_Sylhet_BD_Full"], emb_store["TRAIN_Sylhet_BD_Full"]),
    ("TRAIN_Sylhet_BD_Crop", clean_after_hash["TRAIN_Sylhet_BD_Crop"], emb_store["TRAIN_Sylhet_BD_Crop"]),
    ("TRAIN_Eng2026_E1_Target", clean_after_hash["TRAIN_Eng2026_E1_Target"], emb_store["TRAIN_Eng2026_E1_Target"]),
    ("TRAIN_SLIF_SriLanka", clean_after_hash["TRAIN_SLIF_SriLanka"], emb_store["TRAIN_SLIF_SriLanka"]),
    ("HOLDOUT_Eng2026_E2", clean_after_hash["HOLDOUT_Eng2026_E2"], emb_store["HOLDOUT_Eng2026_E2"]),
    ("HOLDOUT_Taiwan", clean_after_hash["HOLDOUT_Taiwan"], emb_store["HOLDOUT_Taiwan"]),
]

for ds_name, recs, embs in audit_targets:
    t_s = time.time()
    pdict = predict_4_models(recs)
    avg_p = sum(pdict.values()) / float(len(pdict))
    m_preds = {mn: p.argmax(axis=1) for mn, p in pdict.items()}
    lbls = [r["label"] for r in recs]
    knn_pred, knn_self_frac = compute_within_dataset_knn(embs, lbls, k=15)

    n_id = n_4m_hard = n_knn_hard = n_both = 0
    per_cls_suspects = collections.Counter()
    suspect_list = []
    # Also log 4-model zero-shot Top-1 on HOLDOUT_Eng2026_E2 & HOLDOUT_Taiwan!
    zs_hits = {mn: 0 for mn in cls_models}
    zs_n = 0

    for i, r in enumerate(recs):
        y = r["label"]
        if y == OOD_LABEL:
            continue
        n_id += 1
        p = avg_p[i]
        top_c = int(p.argmax())
        top_conf = float(p[top_c])
        if y == BLIGHT_MERGED:
            p_true = float(p[CLS_TO_IDX["early_blight"]] + p[CLS_TO_IDX["late_blight"]])
            disagree_cnt = sum(1 for mn in m_preds if m_preds[mn][i] not in (CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]))
            gt_name = "blight"
        else:
            p_true = float(p[y])
            disagree_cnt = sum(1 for mn in m_preds if m_preds[mn][i] != y)
            gt_name = CLASSES_ORDER[y]
            zs_n += 1
            for mn in m_preds:
                if m_preds[mn][i] == y:
                    zs_hits[mn] += 1

        hard_4m = (disagree_cnt == len(m_preds)) and (top_conf >= 0.80) and (p_true <= 0.08)
        hard_knn = (knn_pred[i] != -99) and (knn_pred[i] != y) and (knn_self_frac[i] <= 0.15)
        both = hard_4m and hard_knn
        if hard_4m: n_4m_hard += 1
        if hard_knn: n_knn_hard += 1
        if both:
            n_both += 1
            per_cls_suspects[gt_name] += 1

        r["p_true_4m"] = round(p_true, 4)
        r["pred_4m"] = CLASSES_ORDER[top_c]
        r["conf_4m"] = round(top_conf, 4)
        r["knn_self_frac"] = round(float(knn_self_frac[i]), 3)
        r["quarantine_flag"] = bool(both)

        score = (1.0 - knn_self_frac[i]) * 0.6 + (top_conf - p_true) * 0.4 + (0.5 if both else 0.0)
        if hard_knn or both or (hard_4m and ds_name == "TRAIN_balanced_sample4500"):
            knn_nm = "blight" if knn_pred[i] == BLIGHT_MERGED else (CLASSES_ORDER[knn_pred[i]] if knn_pred[i] >= 0 else "?")
            suspect_list.append({
                "score": score,
                "path": r["path"],
                "bbox": r.get("bbox"),
                "gt": gt_name,
                "pred_4m": CLASSES_ORDER[top_c],
                "conf_4m": round(top_conf, 2),
                "knn_pred": knn_nm,
                "knn_self": round(float(knn_self_frac[i]), 2),
                "both": both,
                "caption": f"GT:{gt_name[:9]}\n4M:{CLASSES_ORDER[top_c][:9]}({top_conf:.2f})\nkNN:{knn_nm[:9]}({knn_self_frac[i]:.2f})",
            })

    suspect_list.sort(key=lambda x: x["score"], reverse=True)
    render_contact_sheet(suspect_list, f"Stage D3 Top Suspects — {ds_name} (both={n_both}/{n_id})", f"d3_suspects_{ds_name}.png")

    d3_report[ds_name] = {
        "n_id_audited": n_id,
        "hard_4m_disagree": n_4m_hard,
        "hard_4m_pct": round(100.0 * n_4m_hard / max(1, n_id), 2),
        "hard_dino_knn_disagree": n_knn_hard,
        "hard_dino_knn_pct": round(100.0 * n_knn_hard / max(1, n_id), 2),
        "quarantine_both_agree": n_both,
        "quarantine_both_pct": round(100.0 * n_both / max(1, n_id), 2),
        "per_class_quarantine": dict(per_cls_suspects),
        "model_exact_top1_reference": {mn: round(zs_hits[mn] / max(1, zs_n), 4) for mn in cls_models} if zs_n else {},
        "top_10_suspects": [{k: v for k, v in s.items() if k != "caption"} for s in suspect_list[:10]],
    }
    print(f"  D3 {ds_name:24s}: n_id={n_id:5d} | 4M-hard={n_4m_hard:4d} ({d3_report[ds_name]['hard_4m_pct']:5.2f}%) "
          f"| DINO-kNN={n_knn_hard:4d} ({d3_report[ds_name]['hard_dino_knn_pct']:5.2f}%) "
          f"| BOTH={n_both:3d} ({d3_report[ds_name]['quarantine_both_pct']:4.2f}%) | Top1={d3_report[ds_name]['model_exact_top1_reference']} ({time.time()-t_s:.1f}s)")

if near_dup_examples:
    k_show = min(6, len(near_dup_examples))
    fig, axes = plt.subplots(k_show, 2, figsize=(8, 3.0 * k_show))
    axes = np.atleast_2d(axes)
    for row_i, (tr, hr, sim) in enumerate(near_dup_examples[:k_show]):
        for col_i, rec in enumerate((tr, hr)):
            ax = axes[row_i, col_i]
            ax.axis("off")
            try:
                ax.imshow(Image.open(rec["path"]).convert("RGB").resize((224, 224)))
            except Exception:
                pass
            ax.set_title(f"{rec['dataset']}\n{os.path.basename(rec['path'])[:28]} (sim={sim:.3f})", fontsize=8)
    plt.tight_layout()
    plt.savefig("d2_near_dups_train_vs_holdout.png", dpi=120)
    plt.close(fig)

# ---------------------------------------------------------------------------
# STEP 5: Save Clean Multi-Domain Manifest v1 + Integrity Summary JSON
# ---------------------------------------------------------------------------
manifest = {}
for name in train_names + holdout_names:
    clean_list = []
    for r in clean_after_hash[name]:
        if r.get("dino_holdout_blocked", False):
            continue
        if r.get("tiny", False) or r.get("extreme_aspect", False):
            continue
        clean_list.append({
            "path": r["path"],
            "bbox": r.get("bbox"),
            "label": r["label"],
            "raw_class": r["raw_class"],
            "group_id": r.get("dino_cluster") or r["group_id"],
            "md5": r["md5"],
            "w": r["w"],
            "h": r["h"],
            "quarantine_flag": r.get("quarantine_flag", False),
            "p_true_4m": r.get("p_true_4m"),
            "knn_self_frac": r.get("knn_self_frac"),
        })
    manifest[name] = clean_list

manifest_counts = {
    k: {
        "n_clean_total": len(v),
        "n_quarantined": sum(1 for x in v if x["quarantine_flag"]),
        "n_final_usable": sum(1 for x in v if not x["quarantine_flag"]),
        "by_label": dict(sorted(collections.Counter(x["label"] for x in v if not x["quarantine_flag"]).items())),
    }
    for k, v in manifest.items()
}

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)

with gzip.open("clean_multidomain_manifest_v1.json.gz", "wt", encoding="utf-8") as f:
    json.dump(manifest, f, default=_json_default)

summary = {
    "stage": "stage_d2_d3_data_integrity_audit_v5",
    "runtime_sec": round(time.time() - T0, 1),
    "balanced_orig_filter": bal_meta,
    "quality_stats": quality_stats,
    "d2_hash_dedup_report": dedup_report,
    "d2_dino_near_dup_vs_holdout": dino_leak_report,
    "d2_within_dino_clusters": within_dino_stats,
    "d3_label_noise_report": d3_report,
    "clean_manifest_v1_counts": manifest_counts,
}
with open("d2_d3_integrity_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=_json_default)

print("\n=== FINAL CLEAN MANIFEST v1 SUMMARY ===")
for k, v in manifest_counts.items():
    print(f"  {k:26s}: clean={v['n_clean_total']:5d} | quarantined={v['n_quarantined']:3d} | usable={v['n_final_usable']:5d} | by_lbl={v['by_label']}")
print(f"\nDONE in {time.time() - T0:.1f}s!")
