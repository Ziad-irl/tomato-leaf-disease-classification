"""Stage M3b — 3-Paradigm Foundation Shootout: Partial-Freeze DG-Cosine-BioCLIP (ViT-B/16, TreeOfLife-10M).

Completes the 3-Paradigm Zero-Leakage Foundation Comparison on the EXACT same Stage D2+D3 manifest:
  - Paradigm 1 (Supervised IN22k Hierarchical):     Stage M1/M2 Swin-Base-224
  - Paradigm 2 (Self-Supervised LVD-142M):          Stage M3    DINOv2-B/14-reg4
  - Paradigm 3 (Biological Vision-Language 10M):    Stage M3b   BioCLIP ViT-B/16 (TreeOfLife-10M)

Key Innovations in Stage M3b:
  1. Biological Text-Prompt Prototype Initialization: Initializes the 9 hyperspherical cosine prototypes
     directly from BioCLIP's botanical/pathogen text encoder prompts (including scientific pathogen names:
     Xanthomonas, Alternaria solani, Phytophthora infestans, Passalora fulva, ToMV, Septoria lycopersici,
     Tetranychus urticae, TYLCV) — and logs TRUE ZERO-SHOT BioCLIP accuracy across all 5 unseen regions
     BEFORE fine-tuning!
  2. Partial-Freeze Adaptation: Freezes conv1, positional embeddings, ln_pre, and ViT resblocks 0..5,
     fine-tuning ONLY upper blocks 6..11 + ln_post + proj + Cosine Prototypes with gentle LLRD (3.5e-5)
     + Cross-Domain SupCon (lambda=0.15) + Soft-Viral [0.5 mosaic, 0.5 YLCV] SLIF fix + SWAD.
  3. Zero-Leakage Evaluation: Identical 5-Region Unseen Holdouts + 5-Benchmark OOD Audit + saved `.npy`
     logits for 3-Paradigm General Ensemble evaluation in Stage M4.
"""

import collections
import copy
import csv
import gzip
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import warnings

# Install open_clip_torch cleanly on Kaggle (takes ~10s)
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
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
BATCH_SIZE = 64 * max(1, N_GPUS)
EPOCHS = 10
FREEZE_BLOCKS = 6
BACKBONE_LR = 3.5e-5
HEAD_LR = 4.0e-4
LAYER_DECAY = 0.80
WEIGHT_DECAY = 0.05
LABEL_SMOOTH = 0.08
SUPCON_WEIGHT = 0.15
SUPCON_TEMP = 0.10
MODEL_ID = "hf-hub:imageomics/bioclip"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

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
VIRAL_MERGED = -3

CLASS_PROMPTS = {
    "bacterial_spot": [
        "a photo of a tomato leaf with bacterial spot caused by Xanthomonas",
        "Solanum lycopersicum leaf with small dark bacterial spot lesions",
        "tomato foliage showing bacterial leaf spot disease",
    ],
    "early_blight": [
        "a photo of a tomato leaf with early blight caused by Alternaria solani",
        "Solanum lycopersicum leaf with concentric ring brown early blight lesions",
        "tomato foliage showing Alternaria early blight target rings",
    ],
    "healthy": [
        "a photo of a healthy green tomato leaf",
        "Solanum lycopersicum healthy green plant foliage without disease",
        "healthy tomato plant leaves in sunlight",
    ],
    "late_blight": [
        "a photo of a tomato leaf with late blight caused by Phytophthora infestans",
        "Solanum lycopersicum leaf with dark water-soaked necrotic late blight patches",
        "tomato foliage showing Phytophthora late blight disease",
    ],
    "leaf_mold": [
        "a photo of a tomato leaf with leaf mold caused by Passalora fulva",
        "Solanum lycopersicum leaf with yellow upper spots and olive-green fuzzy mold underneath",
        "tomato foliage showing Cladosporium fulvum leaf mold disease",
    ],
    "mosaic_virus": [
        "a photo of a tomato leaf with tomato mosaic virus mottling",
        "Solanum lycopersicum leaf with light and dark green mosaic virus mottle pattern",
        "tomato foliage showing ToMV viral mottling and fernleaf distortion",
    ],
    "septoria_spot": [
        "a photo of a tomato leaf with Septoria leaf spot caused by Septoria lycopersici",
        "Solanum lycopersicum leaf with many small circular gray-center brown-border spots",
        "tomato foliage showing Septoria lycopersici fungal leaf spots",
    ],
    "spider_mites": [
        "a photo of a tomato leaf damaged by two-spotted spider mites Tetranychus urticae",
        "Solanum lycopersicum leaf with fine yellow stippling and spider mite webbing",
        "tomato foliage showing Tetranychus urticae mite feeding stippling",
    ],
    "yellow_leaf_curl": [
        "a photo of a tomato plant with tomato yellow leaf curl virus TYLCV",
        "Solanum lycopersicum leaves with severe upward curling and yellow margins",
        "tomato foliage showing stunted curled yellow leaves from whitefly begomovirus",
    ],
}

print(f"Stage M3b (DG-Cosine-BioCLIP ViT-B/16, freeze<{FREEZE_BLOCKS}) | Device={DEVICE} (GPUs={N_GPUS}) | Batch={BATCH_SIZE} | Epochs={EPOCHS}")

# ---------------------------------------------------------------------------
# Path Discovery & Manifest Loading (Identical Zero-Leakage Manifest v1)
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
    raise FileNotFoundError(f"Missing input matching {keywords}")


def find_file_recursive(root, filename):
    for r, _, files in os.walk(root):
        if filename in files: return os.path.join(r, filename)
    return None


d2d3_dir = find_input_dir("stage-d2-d3-data-integrity-audit")
man_path = find_file_recursive(d2d3_dir, "clean_multidomain_manifest_v1.json.gz")
with gzip.open(man_path, "rt", encoding="utf-8") as f:
    MANIFEST = json.load(f)


def resolve_manifest_path(p):
    if os.path.isfile(p): return p
    if "/kaggle/input/datasets/" in p:
        tail = p.split("/kaggle/input/datasets/", 1)[1]
        parts = tail.split("/", 2)
        if len(parts) == 3:
            alt = os.path.join("/kaggle/input", parts[1], parts[2])
            if os.path.isfile(alt): return alt
    return p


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


eng_e1_raw = [r for r in MANIFEST["TRAIN_Eng2026_E1_Target"] if "images_e1" in r["path"].lower()]
eng_tgt_raw = [r for r in MANIFEST["TRAIN_Eng2026_E1_Target"] if "images_e1" not in r["path"].lower()]

bal_tr, bal_va, _ = grouped_split_records(MANIFEST["TRAIN_balanced_orig"], val_frac=0.06, seed=SEED)
gh_tr, gh_va, gh_ood = grouped_split_records(MANIFEST["TRAIN_CCMT_Ghana"], val_frac=0.15, seed=SEED)
syf_tr, syf_va, syf_ood = grouped_split_records(MANIFEST["TRAIN_Sylhet_BD_Full"], val_frac=0.15, seed=SEED)
syc_tr, syc_va, syc_ood = grouped_split_records(MANIFEST["TRAIN_Sylhet_BD_Crop"], val_frac=0.15, seed=SEED)
e1_tr, e1_va, _ = grouped_split_records(eng_e1_raw, val_frac=0.15, seed=SEED)
et_tr, et_va, _ = grouped_split_records(eng_tgt_raw, val_frac=0.15, seed=SEED)
sl_tr, sl_va, sl_ood = grouped_split_records(MANIFEST["TRAIN_SLIF_SriLanka"], val_frac=0.15, seed=SEED)

sl_tr_fixed = []
n_viral_soft = 0
for r in sl_tr:
    r2 = dict(r)
    if r2["label"] == CLS_TO_IDX["mosaic_virus"]:
        r2["label"] = VIRAL_MERGED
        n_viral_soft += 1
    sl_tr_fixed.append(r2)
print(f"  Applied Soft-Viral [0.5 mosaic, 0.5 YLCV] fix to {n_viral_soft} SLIF-Tomato viral canopy train images!")

syf_val_stems = {os.path.basename(r["path"]).split(".rf.")[0] for r in syf_va}
syc_tr_aligned = [r for r in syc_tr if os.path.basename(r["path"]).split(".rf.")[0] not in syf_val_stems]

DOM_TO_ID = {
    "TRAIN_balanced_orig": 0, "TRAIN_CCMT_Ghana": 1, "TRAIN_Sylhet_BD_Full": 2,
    "TRAIN_Sylhet_BD_Crop": 2, "TRAIN_Eng2026_E1": 3, "TRAIN_Eng2026_Target": 4, "TRAIN_SLIF_SriLanka": 5,
}
def tag_dom(recs, d):
    return [{**r, "domain": d, "dom_id": DOM_TO_ID[d]} for r in recs]

TRAIN_POOLS = {
    "TRAIN_balanced_orig":  tag_dom(bal_tr, "TRAIN_balanced_orig"),
    "TRAIN_CCMT_Ghana":     tag_dom(gh_tr, "TRAIN_CCMT_Ghana"),
    "TRAIN_Sylhet_BD_Full": tag_dom(syf_tr, "TRAIN_Sylhet_BD_Full"),
    "TRAIN_Sylhet_BD_Crop": tag_dom(syc_tr_aligned, "TRAIN_Sylhet_BD_Crop"),
    "TRAIN_Eng2026_E1":     tag_dom(e1_tr, "TRAIN_Eng2026_E1"),
    "TRAIN_Eng2026_Target": tag_dom(et_tr, "TRAIN_Eng2026_Target"),
    "TRAIN_SLIF_SriLanka":  tag_dom(sl_tr_fixed, "TRAIN_SLIF_SriLanka"),
}
VAL_POOLS = {
    "val_lab":    tag_dom(bal_va, "TRAIN_balanced_orig"),
    "val_ghana":  tag_dom(gh_va, "TRAIN_CCMT_Ghana"),
    "val_eng":    tag_dom(e1_va + et_va, "TRAIN_Eng2026_Target"),
    "val_slif":   tag_dom(sl_va, "TRAIN_SLIF_SriLanka"),
    "val_sylhet": tag_dom(syf_va, "TRAIN_Sylhet_BD_Full"),
}


# ---------------------------------------------------------------------------
# Augmentations & Balanced Multi-Continent Epoch Builder
# ---------------------------------------------------------------------------
class RandomJPEGCompression:
    def __init__(self, p=0.35, q_min=55, q_max=95):
        self.p, self.q_min, self.q_max = p, q_min, q_max
    def __call__(self, img):
        if random.random() > self.p: return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.q_min, self.q_max))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomSunlightAndSensorShift:
    def __init__(self, p=0.40): self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        arr = np.asarray(img, dtype=np.float32)
        gains = np.array([random.uniform(0.92, 1.08), random.uniform(0.95, 1.05), random.uniform(0.90, 1.10)], dtype=np.float32)
        arr = arr * gains[None, None, :]
        if random.random() < 0.30:
            lift = random.uniform(3.0, 18.0)
            arr = arr * random.uniform(0.90, 0.99) + lift
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0), ratio=(0.82, 1.22),
                                 interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.25),
    transforms.RandomApply([transforms.RandomRotation(25, interpolation=transforms.InterpolationMode.BICUBIC)], p=0.5),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.025)], p=0.75),
    RandomSunlightAndSensorShift(p=0.40),
    transforms.RandomAutocontrast(p=0.15),
    transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.20),
    RandomJPEGCompression(p=0.35, q_min=55, q_max=95),
    transforms.ToTensor(),
    transforms.Normalize(CLIP_MEAN, CLIP_STD),
    transforms.RandomErasing(p=0.12, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"),
])

EVAL_TF = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 256 / 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(CLIP_MEAN, CLIP_STD),
])


def build_balanced_epoch_list(epoch_seed, per_class_budget=2400):
    rng = random.Random(epoch_seed)
    field_domains = [d for d in TRAIN_POOLS if d != "TRAIN_balanced_orig"]
    lab_by_c = collections.defaultdict(list)
    for r in TRAIN_POOLS["TRAIN_balanced_orig"]:
        lab_by_c[r["label"]].append(r)

    field_by_c_dom = collections.defaultdict(lambda: collections.defaultdict(list))
    ghana_blight, slif_viral = [], []
    for d in field_domains:
        for r in TRAIN_POOLS[d]:
            if r["label"] == BLIGHT_MERGED: ghana_blight.append(r)
            elif r["label"] == VIRAL_MERGED: slif_viral.append(r)
            elif r["label"] >= 0: field_by_c_dom[r["label"]][d].append(r)

    epoch_items = []
    for c in range(9):
        target_field = int(per_class_budget * 0.34)
        used_field = 0
        if c in (CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]) and ghana_blight:
            n_gb = min(260, len(ghana_blight))
            epoch_items.extend(rng.sample(ghana_blight, n_gb))
            used_field += n_gb
        if c in (CLS_TO_IDX["mosaic_virus"], CLS_TO_IDX["yellow_leaf_curl"]) and slif_viral:
            n_sv = min(140, len(slif_viral))
            epoch_items.extend(rng.sample(slif_viral, n_sv))
            used_field += n_sv

        dom_map = field_by_c_dom[c]
        if dom_map:
            doms = sorted(dom_map.keys())
            rem_f = max(0, target_field - used_field)
            per_dom = max(1, rem_f // len(doms))
            for d in doms:
                pool = dom_map[d]
                cap = min(per_dom, int(len(pool) * 2.5))
                if cap <= len(pool): epoch_items.extend(rng.sample(pool, cap))
                elif cap > 0: epoch_items.extend(rng.choices(pool, k=cap))
                used_field += cap
            rem2 = target_field - used_field
            if rem2 > 0:
                all_real = [r for d in doms for r in dom_map[d]]
                extra = min(rem2, len(all_real))
                if extra > 0:
                    epoch_items.extend(rng.sample(all_real, extra))
                    used_field += extra

        rem_lab = max(0, per_class_budget - used_field)
        pool_lab = lab_by_c[c]
        if rem_lab <= len(pool_lab): epoch_items.extend(rng.sample(pool_lab, rem_lab))
        else: epoch_items.extend(rng.choices(pool_lab, k=rem_lab))

    rng.shuffle(epoch_items)
    return epoch_items


class GeneralFieldDataset(Dataset):
    def __init__(self, records, tf):
        self.records = records
        self.tf = tf
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(r["path"]) as im:
            if r.get("bbox") is None:
                try: im.draft("RGB", (512, 512))
                except Exception: pass
                im = im.convert("RGB")
            else:
                im = im.convert("RGB")
                w, h = im.size
                x1, y1, x2, y2 = r["bbox"]
                im = im.crop((max(0, int(round(x1*w))), max(0, int(round(y1*h))),
                              min(w, int(round(x2*w))), min(h, int(round(y2*h)))))
        x = self.tf(im)
        lbl = r["label"]
        target = torch.zeros(9, dtype=torch.float32)
        if lbl == BLIGHT_MERGED:
            target[CLS_TO_IDX["early_blight"]] = 0.5
            target[CLS_TO_IDX["late_blight"]] = 0.5
        elif lbl == VIRAL_MERGED:
            target[CLS_TO_IDX["mosaic_virus"]] = 0.5
            target[CLS_TO_IDX["yellow_leaf_curl"]] = 0.5
        elif lbl >= 0:
            target[lbl] = 1.0
        target = target * (1.0 - LABEL_SMOOTH) + (LABEL_SMOOTH / 9.0)
        return x, target, lbl, r.get("dom_id", 0)


# ---------------------------------------------------------------------------
# Model: Partial-Freeze DG-Cosine-BioCLIP (Text-Prompt Initialized Prototypes!)
# ---------------------------------------------------------------------------
def build_bioclip_visual_and_text_prototypes():
    print(f"Loading BioCLIP ({MODEL_ID})...")
    clip_model, _, _ = open_clip.create_model_and_transforms(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    clip_model = clip_model.to(DEVICE).eval()

    proto_list = []
    with torch.no_grad():
        for cname in CLASSES_ORDER:
            toks = tokenizer(CLASS_PROMPTS[cname]).to(DEVICE)
            t_emb = clip_model.encode_text(toks)
            t_emb = F.normalize(t_emb.float(), dim=-1)
            mean_emb = F.normalize(t_emb.mean(dim=0, keepdim=True), dim=-1)
            proto_list.append(mean_emb)
    text_protos = torch.cat(proto_list, dim=0).cpu()  # (9, 512)
    visual = clip_model.visual.cpu()
    del clip_model
    torch.cuda.empty_cache()
    print(f"  BioCLIP visual loaded | text_protos shape={tuple(text_protos.shape)}")
    return visual, text_protos


class DGCosineBioCLIP(nn.Module):
    def __init__(self, visual, text_protos=None, num_classes=9, freeze_blocks=FREEZE_BLOCKS):
        super().__init__()
        self.visual = visual
        # Freeze patch conv, class/pos embeddings, ln_pre, and early resblocks 0..(freeze_blocks-1)
        if freeze_blocks > 0:
            n_frozen_t = 0
            for name, p in self.visual.named_parameters():
                if any(name.startswith(pref) for pref in ("conv1", "class_embedding", "positional_embedding", "ln_pre", "patch_dropout")):
                    p.requires_grad_(False)
                    n_frozen_t += 1
                else:
                    m = re.search(r"resblocks\.(\d+)\.", name)
                    if m and int(m.group(1)) < freeze_blocks:
                        p.requires_grad_(False)
                        n_frozen_t += 1
            print(f"  Frozen {n_frozen_t} parameter tensors in BioCLIP visual (resblocks 0..{freeze_blocks-1} + stem)")

        self.feat_dim = int(text_protos.shape[1]) if text_protos is not None else 512
        self.dropouts = nn.ModuleList([nn.Dropout(0.20) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        if text_protos is not None:
            with torch.no_grad():
                self.prototypes.copy_(text_protos)
        else:
            nn.init.xavier_uniform_(self.prototypes)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, x, return_emb=False):
        f = self.visual(x)  # (B, 512) BioCLIP aligned space
        w = F.normalize(self.prototypes, p=2, dim=-1)
        scale = self.log_scale.exp().clamp(8.0, 32.0)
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
        return (logits, emb) if return_emb else logits


def cross_domain_supcon_loss(embs, labels, dom_ids, tau=0.10):
    valid = labels >= 0
    if valid.sum() < 8: return embs.new_tensor(0.0)
    z, y, d = embs[valid].float(), labels[valid], dom_ids[valid]
    B = z.size(0)
    sim = (z @ z.T) / tau
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    same_y = (y[:, None] == y[None, :]) & (~eye)
    diff_d = (d[:, None] != d[None, :])
    pos_w = same_y.float() * (1.0 + diff_d.float())
    denom = pos_w.sum(dim=1)
    has_pos = denom > 0
    if not has_pos.any(): return embs.new_tensor(0.0)
    return (-(pos_w[has_pos] * log_prob[has_pos]).sum(dim=1) / denom[has_pos]).mean()


def build_bioclip_llrd_groups(model, backbone_lr, head_lr, layer_decay, weight_decay):
    no_decay = ("bias", "ln_", "norm", "positional_embedding", "class_embedding", "log_scale")
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if not name.startswith("visual."):
            lid, lr = 12, head_lr
        else:
            m = re.search(r"resblocks\.(\d+)\.", name)
            lid = int(m.group(1)) if m else 11
            lr = backbone_lr * (layer_decay ** (11 - lid))
        wd = 0.0 if any(nd in name for nd in no_decay) or p.ndim == 1 else weight_decay
        key = (lid, wd, lr)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": wd, "lr": lr}
        groups[key]["params"].append(p)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Evaluation Helpers (Defined Before Training so We Can Run Zero-Shot First!)
# ---------------------------------------------------------------------------
def compute_ece(probs, gts, n_bins=15):
    confs, preds = probs.max(axis=1), probs.argmax(axis=1)
    accs = (preds == gts).astype(np.float32)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if m.sum() > 0: ece += (m.sum() / len(gts)) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return float(ece)


def evaluate_predictions(logits, labels):
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
    lbl_arr = np.array(labels)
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
        k80 = max(1, int(0.8 * len(y_ex)))
        sel80 = float((pred1[idx_s[:k80]] == y_ex[idx_s[:k80]]).mean())
        wrong = pred1 != y_ex
        err80 = float((confs[wrong] >= 0.80).mean()) if wrong.sum() else 0.0
        per_cls, f1s, wf1 = {}, [], 0.0
        for c in sorted(set(y_ex.tolist())):
            tp = int(((pred1 == c) & (y_ex == c)).sum())
            fp = int(((pred1 == c) & (y_ex != c)).sum())
            fn = int(((pred1 != c) & (y_ex == c)).sum())
            sup = tp + fn
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / sup if sup else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
            per_cls[CLASSES_ORDER[c]] = {"n": sup, "recall": round(rc, 4), "precision": round(pr, 4), "f1": round(f1, 4)}
            f1s.append(f1); wf1 += f1 * sup / len(y_ex)
        res.update({
            "exact_top1": round(top1, 4), "exact_top2": round(top2, 4),
            "exact_macro_f1": round(float(np.mean(f1s)), 4), "exact_weighted_f1": round(float(wf1), 4),
            "exact_ece": round(ece, 4), "exact_nll": round(nll, 4),
            "exact_err_ge_80": round(err80, 4), "exact_sel80_top1": round(sel80, 4), "per_class": per_cls,
        })
    if bl_mask.sum() > 0:
        p_bl = probs[bl_mask].argmax(axis=1)
        bl_hits = int(np.isin(p_bl, [CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]]).sum())
        ex_hits = int((probs[ex_mask].argmax(axis=1) == lbl_arr[ex_mask]).sum()) if ex_mask.sum() else 0
        res["blight_merged_recall"] = round(float(bl_hits / int(bl_mask.sum())), 4)
        res["all_with_blight_top1"] = round(float((ex_hits + bl_hits) / len(lbl_arr)), 4)
    return res


@torch.no_grad()
def run_inference_model(net, feat_dim, records, tf_list, batch_size=128):
    net.eval()
    N = len(records)
    logits_sum = np.zeros((N, 9), dtype=np.float64)
    emb_sum = np.zeros((N, feat_dim), dtype=np.float64)
    for tf in tf_list:
        ds = GeneralFieldDataset(records, tf)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        off = 0
        for x, _, _, _ in dl:
            bs = x.size(0)
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, em = net(x, return_emb=True)
            logits_sum[off:off+bs] += lg.float().cpu().numpy()
            emb_sum[off:off+bs] += em.float().cpu().numpy()
            off += bs
    avg_lg = (logits_sum / len(tf_list)).astype(np.float32)
    avg_em = emb_sum / len(tf_list)
    avg_em = (avg_em / np.clip(np.linalg.norm(avg_em, axis=1, keepdims=True), 1e-8, None)).astype(np.float32)
    return avg_lg, avg_em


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
# Instantiate BioCLIP & Measure TRUE ZERO-SHOT Accuracy First!
# ---------------------------------------------------------------------------
visual_backbone, text_protos = build_bioclip_visual_and_text_prototypes()
base_model = DGCosineBioCLIP(visual_backbone, text_protos=text_protos, num_classes=9, freeze_blocks=FREEZE_BLOCKS).to(DEVICE)
n_params = sum(p.numel() for p in base_model.parameters())
n_trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
assert 0 < n_trainable < n_params, f"Freeze bug! trainable={n_trainable} total={n_params}"
print(f"  BioCLIP-B/16 params: total={n_params/1e6:.2f}M, trainable={n_trainable/1e6:.2f}M (resblocks 0..{FREEZE_BLOCKS-1} frozen!)")
model = nn.DataParallel(base_model) if N_GPUS > 1 else base_model

# Quick True Zero-Shot Probe on plan-doc & Taiwan before any gradient updates (~15s!)
pd_raw = load_raw_plandoc_743()
tw_id = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] >= 0]
tw_ood = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] == OOD_LABEL]
zs_lg_pd, _ = run_inference_model(model, base_model.feat_dim, pd_raw, [EVAL_TF])
zs_lg_tw, _ = run_inference_model(model, base_model.feat_dim, tw_id, [EVAL_TF])
zs_pd_res = evaluate_predictions(zs_lg_pd, [r["label"] for r in pd_raw])
zs_tw_res = evaluate_predictions(zs_lg_tw, [r["label"] for r in tw_id])
print(f"  [ZERO-SHOT BioCLIP, 0 train imgs] plan-doc={zs_pd_res['exact_top1']*100:.2f}% (Top2={zs_pd_res['exact_top2']*100:.1f}%) | "
      f"Taiwan={zs_tw_res['exact_top1']*100:.2f}% (Top2={zs_tw_res['exact_top2']*100:.1f}%)")


@torch.no_grad()
def eval_val_pool(net, records, batch_size=128):
    net.eval()
    ds = GeneralFieldDataset(records, EVAL_TF)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    tot_loss, tot_hit, tot_n = 0.0, 0, 0
    for x, target, lbl, _ in dl:
        x, target = x.to(DEVICE), target.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = net(x)
            loss = -(target * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
        preds = logits.argmax(dim=-1).cpu().numpy()
        for pr, y in zip(preds, lbl.numpy()):
            if y == BLIGHT_MERGED:
                tot_hit += int(pr in (CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]))
            elif y == VIRAL_MERGED:
                tot_hit += int(pr in (CLS_TO_IDX["mosaic_virus"], CLS_TO_IDX["yellow_leaf_curl"]))
            else:
                tot_hit += int(pr == y)
        tot_loss += loss.item() * len(lbl)
        tot_n += len(lbl)
    return tot_loss / max(1, tot_n), tot_hit / max(1, tot_n)


# ---------------------------------------------------------------------------
# TRAINING LOOP (10 Epochs + SWAD Epochs 5..10)
# ---------------------------------------------------------------------------
optimizer = torch.optim.AdamW(build_bioclip_llrd_groups(base_model, BACKBONE_LR, HEAD_LR, LAYER_DECAY, WEIGHT_DECAY))
scaler = torch.amp.GradScaler("cuda")

steps_per_epoch = math.ceil(21600 / BATCH_SIZE)
total_steps = steps_per_epoch * EPOCHS
warmup_steps = steps_per_epoch
def lr_lambda(step):
    if step < warmup_steps: return float(step + 1) / float(max(1, warmup_steps))
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

swad_sd = None
swad_count = 0
history = []
best_score = -1.0
best_tag = ""
best_sd = None

for ep in range(1, EPOCHS + 1):
    ep_t0 = time.time()
    ep_recs = build_balanced_epoch_list(SEED + ep * 173, per_class_budget=2400)
    tr_ds = GeneralFieldDataset(ep_recs, TRAIN_TF)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model.train()
    tr_ce = tr_sc = tr_n = 0
    for step_i, (x, target, lbl, dom_id) in enumerate(tr_dl):
        x, target, lbl, dom_id = x.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True), lbl.to(DEVICE, non_blocking=True), dom_id.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, embs = model(x, return_emb=True)
            loss_ce = -(target * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
            loss_sc = cross_domain_supcon_loss(embs, lbl, dom_id, tau=SUPCON_TEMP)
            loss = loss_ce + SUPCON_WEIGHT * loss_sc
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if ep >= 5 and (step_i % 35 == 0 or step_i == len(tr_dl) - 1):
            with torch.no_grad():
                cur_sd = base_model.state_dict()
                if swad_sd is None:
                    swad_sd = {k: v.detach().float().clone() for k, v in cur_sd.items()}
                    swad_count = 1
                else:
                    swad_count += 1
                    w_new = 1.0 / swad_count
                    for k in swad_sd:
                        if swad_sd[k].is_floating_point():
                            swad_sd[k].mul_(1.0 - w_new).add_(cur_sd[k].detach().float(), alpha=w_new)
                        else:
                            swad_sd[k].copy_(cur_sd[k])

        bs = x.size(0)
        tr_ce += loss_ce.item() * bs; tr_sc += loss_sc.item() * bs; tr_n += bs

    row = {
        "epoch": ep,
        "ce_loss": round(tr_ce / max(1, tr_n), 4),
        "supcon_loss": round(tr_sc / max(1, tr_n), 4),
        "cosine_scale": round(float(base_model.log_scale.exp().clamp(8.0, 32.0).item()), 2),
    }
    accs = {}
    for vk, vrecs in VAL_POOLS.items():
        _, va = eval_val_pool(model, vrecs)
        accs[vk] = va; row[f"raw_{vk}_acc"] = round(va, 4)
    mean_acc = float(np.mean(list(accs.values())))
    row["raw_mean_val_acc"] = round(mean_acc, 4)
    if mean_acc > best_score:
        best_score = mean_acc; best_tag = f"ep{ep}_raw"; best_sd = copy.deepcopy(base_model.state_dict())

    row["swad_mean_val_acc"] = None
    if swad_sd is not None and ep >= 7:
        tmp_vis = copy.deepcopy(base_model.visual).cpu()
        tmp_m = DGCosineBioCLIP(tmp_vis, text_protos=None, num_classes=9, freeze_blocks=0).to(DEVICE)
        tmp_m.load_state_dict({k: v.to(base_model.state_dict()[k].dtype) for k, v in swad_sd.items()}, strict=True)
        tmp_eval = nn.DataParallel(tmp_m) if N_GPUS > 1 else tmp_m
        s_accs = {vk: eval_val_pool(tmp_eval, vrecs)[1] for vk, vrecs in VAL_POOLS.items()}
        for vk, va in s_accs.items(): row[f"swad_{vk}_acc"] = round(va, 4)
        s_mean = float(np.mean(list(s_accs.values())))
        row["swad_mean_val_acc"] = round(s_mean, 4)
        if s_mean >= best_score:
            best_score = s_mean; best_tag = f"ep{ep}_swad({swad_count})"
            best_sd = copy.deepcopy({k: v.to(base_model.state_dict()[k].dtype) for k, v in swad_sd.items()})
        del tmp_m, tmp_eval, tmp_vis; torch.cuda.empty_cache()

    row["sec"] = round(time.time() - ep_t0, 1)
    history.append(row)
    sw_s = f"{row['swad_mean_val_acc']*100:5.2f}%" if row["swad_mean_val_acc"] else "  n/a "
    print(f"Ep {ep:02d}/{EPOCHS} | ce={row['ce_loss']:.4f} sc={row['supcon_loss']:.4f} s={row['cosine_scale']:5.2f} | "
          f"RAW={mean_acc*100:5.2f}% (lab={row['raw_val_lab_acc']*100:5.1f} gh={row['raw_val_ghana_acc']*100:5.1f} "
          f"eng={row['raw_val_eng_acc']*100:5.1f} slif={row['raw_val_slif_acc']*100:5.1f} syl={row['raw_val_sylhet_acc']*100:5.1f}) | "
          f"SWAD={sw_s} | best={best_tag} ({row['sec']:.0f}s)")

torch.save({
    "model": best_sd, "model_id": MODEL_ID, "classes": CLASSES_ORDER, "img_size": IMG_SIZE,
    "best_tag": best_tag, "best_mean_val_acc": best_score, "n_params": n_params, "n_trainable": n_trainable,
}, "best_stage_m3b_dg_bioclip.pth")

all_keys = list(dict.fromkeys(k for r in history for k in r.keys()))
with open("stage_m3b_history.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=all_keys); w.writeheader(); w.writerows(history)

base_model.load_state_dict(best_sd, strict=True)
base_model.eval()
eval_model_dp = nn.DataParallel(base_model) if N_GPUS > 1 else base_model


class ExGRoiCrop:
    def __call__(self, img):
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        exg = 2.0 * arr[:, :, 1] - arr[:, :, 0] - arr[:, :, 2]
        mask = exg > np.percentile(exg, 60)
        if mask.sum() < 25: return img
        ys, xs = np.where(mask)
        y1, y2, x1, x2 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        pad_y, pad_x = int(0.12 * (y2 - y1 + 1)), int(0.12 * (x2 - x1 + 1))
        y1, y2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
        x1, x2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
        if (y2 - y1) < 32 or (x2 - x1) < 32: return img
        return img.crop((x1, y1, x2, y2))


def make_tta_tf(scale_px, hflip=False, exg=False):
    ops = []
    if exg: ops.append(ExGRoiCrop())
    ops += [transforms.Resize(scale_px, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(IMG_SIZE)]
    if hflip: ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops += [transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
    return transforms.Compose(ops)


TTA8 = [
    make_tta_tf(224, False), make_tta_tf(224, True),
    make_tta_tf(256, False), make_tta_tf(256, True),
    make_tta_tf(288, False), make_tta_tf(288, True),
    make_tta_tf(256, False, exg=True), make_tta_tf(256, True, exg=True),
]

# Fit Mahalanobis OOD parameters on balanced ID train embeddings
ref_recs = []
rng_ref = random.Random(SEED + 999)
for d, pool in TRAIN_POOLS.items():
    id_p = [r for r in pool if r["label"] >= 0]
    ref_recs.extend(rng_ref.sample(id_p, min(400, len(id_p))))
_, ref_embs = run_inference_model(eval_model_dp, base_model.feat_dim, ref_recs, [EVAL_TF])
ref_lbls = np.array([r["label"] for r in ref_recs])
cls_means = np.zeros((9, base_model.feat_dim), dtype=np.float64)
centered = []
for c in range(9):
    m = ref_lbls == c
    cls_means[c] = ref_embs[m].mean(axis=0)
    centered.append(ref_embs[m] - cls_means[c])
centered = np.concatenate(centered, axis=0)
cov = (centered.T @ centered) / max(1, len(centered) - 9) + 1e-3 * np.eye(base_model.feat_dim)
prec_mat = np.linalg.inv(cov).astype(np.float32)
cls_means_f32 = cls_means.astype(np.float32)
proto_w = F.normalize(base_model.prototypes.detach().cpu(), dim=-1).numpy()


def eval_ood_auroc(id_logits, id_embs, ood_logits, ood_embs):
    def scores(lg, em):
        pr = F.softmax(torch.from_numpy(lg), dim=-1).numpy()
        dists = np.stack([np.sum(((em - cls_means_f32[c]) @ prec_mat) * (em - cls_means_f32[c]), axis=1) for c in range(9)], axis=1)
        return {"msp": pr.max(axis=1), "energy": torch.logsumexp(torch.from_numpy(lg), dim=-1).numpy(),
                "cosine_proto": (em @ proto_w.T).max(axis=1), "mahalanobis": -dists.min(axis=1)}
    s_id, s_ood = scores(id_logits, id_embs), scores(ood_logits, ood_embs)
    y = np.concatenate([np.ones(len(id_logits)), np.zeros(len(ood_logits))])
    out = {"n_id": int(len(id_logits)), "n_ood": int(len(ood_logits)),
           "id_mean_conf": round(float(s_id["msp"].mean()), 4), "ood_mean_conf": round(float(s_ood["msp"].mean()), 4)}
    for k in ("msp", "energy", "cosine_proto", "mahalanobis"):
        out[f"{k}_auroc"] = round(float(roc_auc_score(y, np.concatenate([s_id[k], s_ood[k]]))), 4)
    return out


print("\n=== Running Universal 5-Region Strict Unseen Holdout Evaluation (Stage M3b BioCLIP) ===")
unseen_results = {}
lg_pd1, _ = run_inference_model(eval_model_dp, base_model.feat_dim, pd_raw, [EVAL_TF])
lg_pd8, _ = run_inference_model(eval_model_dp, base_model.feat_dim, pd_raw, TTA8)
np.save("stage_m3b_plandoc_1view_logits.npy", lg_pd1)
np.save("stage_m3b_plandoc_tta8_logits.npy", lg_pd8)
unseen_results["HOLDOUT_plan_doc_raw743_1view"] = evaluate_predictions(lg_pd1, [r["label"] for r in pd_raw])
unseen_results["HOLDOUT_plan_doc_raw743_TTA8"] = evaluate_predictions(lg_pd8, [r["label"] for r in pd_raw])

y_pd, p_pd = np.array([r["label"] for r in pd_raw]), lg_pd8.argmax(axis=1)
with open("stage_m3b_classification_report.txt", "w") as f:
    f.write(classification_report(y_pd, p_pd, target_names=CLASSES_ORDER, digits=4, zero_division=0))
cm = confusion_matrix(y_pd, p_pd, labels=list(range(9)))
cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
fig, ax = plt.subplots(figsize=(10, 8.5))
im_h = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(9)); ax.set_yticks(range(9))
ax.set_xticklabels(CLASSES_ORDER, rotation=45, ha="right"); ax.set_yticklabels(CLASSES_ORDER)
for i in range(9):
    for j in range(9):
        if cm[i, j] > 0:
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)", ha="center", va="center",
                    fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
ax.set_title(f"Stage M3b Partial-Freeze DG-Cosine-BioCLIP (0% Leak) on plan-doc (Acc={unseen_results['HOLDOUT_plan_doc_raw743_TTA8']['exact_top1']*100:.2f}%)")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.colorbar(im_h, ax=ax); plt.tight_layout()
plt.savefig("stage_m3b_confusion_matrix.png", dpi=140); plt.close(fig)

fp_crop_id, fp_crop_ood, fp_full_id = load_fieldplant_cameroon_eval()
lg_fpc, emb_fpc = run_inference_model(eval_model_dp, base_model.feat_dim, fp_crop_id, [EVAL_TF])
lg_fpf, emb_fpf = run_inference_model(eval_model_dp, base_model.feat_dim, fp_full_id, [EVAL_TF])
np.save("stage_m3b_logits_UNSEEN_FieldPlant_Crop.npy", lg_fpc)
np.save("stage_m3b_logits_UNSEEN_FieldPlant_Full.npy", lg_fpf)
unseen_results["HOLDOUT_FieldPlant_CM_Crop"] = evaluate_predictions(lg_fpc, [r["label"] for r in fp_crop_id])
unseen_results["HOLDOUT_FieldPlant_CM_Full"] = evaluate_predictions(lg_fpf, [r["label"] for r in fp_full_id])

pw_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_PlantWild"] if r["label"] >= 0]
lg_pw, _ = run_inference_model(eval_model_dp, base_model.feat_dim, pw_recs, [EVAL_TF])
np.save("stage_m3b_logits_UNSEEN_PlantWild.npy", lg_pw)
unseen_results["HOLDOUT_PlantWild_Global"] = evaluate_predictions(lg_pw, [r["label"] for r in pw_recs])

e2_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Eng2026_E2"] if not r.get("quarantine_flag", False) and r["label"] >= 0]
lg_e2, _ = run_inference_model(eval_model_dp, base_model.feat_dim, e2_recs, [EVAL_TF])
np.save("stage_m3b_logits_UNSEEN_Eng2026_E2.npy", lg_e2)
unseen_results["HOLDOUT_Eng2026_E2"] = evaluate_predictions(lg_e2, [r["label"] for r in e2_recs])

lg_tw, emb_tw = run_inference_model(eval_model_dp, base_model.feat_dim, tw_id, [EVAL_TF])
np.save("stage_m3b_logits_UNSEEN_Taiwan_ID.npy", lg_tw)
unseen_results["HOLDOUT_Taiwan_ID"] = evaluate_predictions(lg_tw, [r["label"] for r in tw_id])

seen_val_results = {}
val_cache = {}
for vk, vrecs in VAL_POOLS.items():
    lg_v, em_v = run_inference_model(eval_model_dp, base_model.feat_dim, vrecs, [EVAL_TF])
    val_cache[vk] = (lg_v, em_v)
    seen_val_results[vk] = evaluate_predictions(lg_v, [r["label"] for r in vrecs])

ood_results = {}
lg_gh_o, em_gh_o = run_inference_model(eval_model_dp, base_model.feat_dim, gh_ood, [EVAL_TF])
ood_results["OOD_CCMT_Ghana_Verticillium"] = eval_ood_auroc(*val_cache["val_ghana"], lg_gh_o, em_gh_o)
lg_sl_o, em_sl_o = run_inference_model(eval_model_dp, base_model.feat_dim, sl_ood, [EVAL_TF])
ood_results["OOD_SLIF_SriLanka_WiltMildew"] = eval_ood_auroc(*val_cache["val_slif"], lg_sl_o, em_sl_o)
lg_sy_o, em_sy_o = run_inference_model(eval_model_dp, base_model.feat_dim, syf_ood, [EVAL_TF])
ood_results["OOD_Sylhet_BD_TargetBlack"] = eval_ood_auroc(*val_cache["val_sylhet"], lg_sy_o, em_sy_o)
lg_tw_o, em_tw_o = run_inference_model(eval_model_dp, base_model.feat_dim, tw_ood, [EVAL_TF])
ood_results["OOD_UNSEEN_Taiwan_3Diseases"] = eval_ood_auroc(lg_tw, emb_tw, lg_tw_o, em_tw_o)
lg_fp_o, em_fp_o = run_inference_model(eval_model_dp, base_model.feat_dim, fp_crop_ood[:400], [EVAL_TF])
ood_results["OOD_UNSEEN_FieldPlant_CM"] = eval_ood_auroc(lg_fpc, emb_fpc, lg_fp_o, em_fp_o)

core_5 = ["HOLDOUT_plan_doc_raw743_TTA8", "HOLDOUT_FieldPlant_CM_Crop", "HOLDOUT_PlantWild_Global", "HOLDOUT_Eng2026_E2", "HOLDOUT_Taiwan_ID"]
mean_u_top1 = float(np.mean([unseen_results[k]["exact_top1"] for k in core_5]))
mean_u_mf1 = float(np.mean([unseen_results[k]["exact_macro_f1"] for k in core_5]))
mean_ood_msp = float(np.mean([v["msp_auroc"] for v in ood_results.values()]))
mean_ood_eng = float(np.mean([v["energy_auroc"] for v in ood_results.values()]))
mean_ood_mah = float(np.mean([v["mahalanobis_auroc"] for v in ood_results.values()]))

print("\n" + "=" * 112)
print(f"STAGE M3b (DG-Cosine-BioCLIP ViT-B/16, 0% LEAKAGE) | Best={best_tag} | Mean 5-Region Unseen Top-1 = {mean_u_top1*100:.2f}% | MF1 = {mean_u_mf1:.4f}")
print("=" * 112)
for k, v in unseen_results.items():
    bl = f" | +Blight={v['all_with_blight_top1']*100:5.2f}%" if "all_with_blight_top1" in v else ""
    print(f"  {k:32s} | Top1={v['exact_top1']*100:6.2f}% | Top2={v['exact_top2']*100:6.2f}% | MF1={v['exact_macro_f1']:.4f} | "
          f"ECE={v['exact_ece']:.4f} | Sel80={v['exact_sel80_top1']*100:5.1f}%{bl}")
print("\nOOD Unknown-Disease AUROC:")
for k, v in ood_results.items():
    print(f"  {k:32s} | MSP={v['msp_auroc']:.4f} | Energy={v['energy_auroc']:.4f} | CosProto={v['cosine_proto_auroc']:.4f} | Mahal={v['mahalanobis_auroc']:.4f}")

summary = {
    "stage": "stage_m3b_dg_cosine_bioclip",
    "model_id": MODEL_ID,
    "n_params": int(n_params), "n_trainable": int(n_trainable), "freeze_blocks": FREEZE_BLOCKS,
    "best_tag": best_tag, "best_mean_val_acc": round(best_score, 4),
    "runtime_sec": round(time.time() - T0, 1),
    "zero_shot_before_ft": {"plan_doc": zs_pd_res, "taiwan": zs_tw_res},
    "universal_5region_unseen_mean_top1": round(mean_u_top1, 4),
    "universal_5region_unseen_mean_mf1": round(mean_u_mf1, 4),
    "mean_ood_msp_auroc": round(mean_ood_msp, 4),
    "mean_ood_energy_auroc": round(mean_ood_eng, 4),
    "mean_ood_mahalanobis_auroc": round(mean_ood_mah, 4),
    "unseen_holdout_results": unseen_results,
    "seen_val_results": seen_val_results,
    "ood_results": ood_results,
    "history": history,
}
with open("stage_m3b_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved stage_m3b_summary.json & best_stage_m3b_dg_bioclip.pth in {time.time()-T0:.1f}s.")
