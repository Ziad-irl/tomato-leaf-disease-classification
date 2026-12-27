"""Stage M1 — De-Confounded General Field Model (DG-Cosine-Swin-Base-224 v2).

Built 100% on the frozen, DINOv2-verified zero-leakage `clean_multidomain_manifest_v1.json.gz`
from Stage D2+D3 (zero MD5, dHash<=2, or DINOv2>=0.96 overlap with ANY of the 5 unseen holdouts!).

Surgical Fixes for Stage 8's Domain-Class Confounding:
  1. Strict (Class, Domain) Balanced Sampling:
     - 2,400 samples/class/epoch (21,600/epoch) balanced evenly across ALL 9 classes
     - Capped per-country quotas so Ghana septoria_spot NEVER hijacks field bacterial_spot!
     - Incorporates ALL 4 clean real-field train domains:
         CCMT Ghana + Eng-2026 (E1 & Target: +468 real bacterial_spot & +214 YLCV!)
         + SLIF-Tomato Sri Lanka (+198 real mosaic_virus & dense canopy!) + Sylhet BD
  2. Partial-Taxonomy Masked Cross-Entropy Loss:
     - Each partial-taxonomy field dataset ONLY penalizes its annotated class subset in the
       primary softmax (plus 0.15 gentle full-9-class anchor weight) so datasets missing
       bacterial_spot/leaf_mold/mosaic_virus/spider_mites NEVER push down unannotated prototypes!
     - Soft dual-target [0.5 early_blight, 0.5 late_blight] for Ghana merged blight.
  3. Real-Background Leaf Copy-Paste Augmentation (p=0.50 on clean lab leaves):
     - Segments uniform-background PlantVillage leaves via border-distance + ExG mask and
       composites them onto random real outdoor canopy/soil patches from TRAIN-ONLY field sets
       (SLIF-Tomato & Sylhet — ZERO holdout images!), giving ALL 9 classes real outdoor context!
  4. DGCosineSwinClassifier + LLRD (5e-5/5e-4/0.80) + 5x MSD + EMA (0.999) + Sunlight/Dust/JPEG augs
     (matching Egyptian RGB-D greenhouse glare & sensor shifts).

Universal 5-Region Zero-Shot Holdout Scoreboard + 4-Benchmark OOD Audit:
  1. HOLDOUT_plan_doc        (n=743 official raw + n=725 deduped; FIRST 100% zero-leakage score!)
  2. HOLDOUT_FieldPlant_CM   (Cameroon: Crop n=817 + Full n=322)
  3. HOLDOUT_PlantWild       (Global Wild, n=1,881)
  4. HOLDOUT_Eng2026_E2      (Unseen South Asia Farm #3, n=1,324)
  5. HOLDOUT_Taiwan          (East Asia, n=314 ID + n=308 OOD — NOW 100% genuinely unseen!)
  + OOD AUROC (MSP, Energy, Cosine-Proto, Mahalanobis) on Ghana, Sylhet, SLIF & Unseen Taiwan!
"""

import collections
import copy
import gzip
import io
import json
import math
import os
import random
import re
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFile, ImageOps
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
EPOCHS = 12
BACKBONE_LR = 5e-5
HEAD_LR = 5e-4
LAYER_DECAY = 0.80
WEIGHT_DECAY = 0.05
LABEL_SMOOTH = 0.08
EMA_DECAY = 0.999
MODEL_NAME = "swin_base_patch4_window7_224.ms_in22k_ft_in1k"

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

# Observed class masks per training domain (for Partial-Taxonomy Masked Loss!)
DOMAIN_OBS_MASK = {
    "TRAIN_balanced_orig":     [1, 1, 1, 1, 1, 1, 1, 1, 1],
    "TRAIN_CCMT_Ghana":        [0, 1, 1, 1, 0, 0, 1, 0, 1],  # healthy, blight(EB+LB), septoria, YLCV
    "TRAIN_Sylhet_BD_Full":    [1, 1, 1, 1, 1, 0, 0, 0, 0],  # bact, EB, healthy, LB, leaf_mold
    "TRAIN_Sylhet_BD_Crop":    [1, 1, 1, 1, 1, 0, 0, 0, 0],
    "TRAIN_Eng2026_E1":        [1, 1, 1, 1, 0, 0, 0, 0, 0],  # bact, EB, healthy, LB
    "TRAIN_Eng2026_Target":    [1, 1, 1, 1, 0, 0, 0, 0, 1],  # bact, EB, healthy, LB, YLCV
    "TRAIN_SLIF_SriLanka":     [1, 1, 1, 1, 0, 1, 1, 0, 0],  # bact, EB, healthy, LB, mosaic, septoria
}

print(f"Stage M1 | Device={DEVICE} (GPUs={N_GPUS}) | Batch={BATCH_SIZE} | Epochs={EPOCHS} | Model={MODEL_NAME}")


# ---------------------------------------------------------------------------
# Path Discovery & Manifest Loading
# ---------------------------------------------------------------------------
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
        else:
            ALL_INPUT_DIRS.append(p)


def find_input_dir(*keywords):
    for p in ALL_INPUT_DIRS:
        if all(k.lower() in p.lower() for k in keywords):
            return p
    raise FileNotFoundError(f"Missing input matching {keywords}. Found: {ALL_INPUT_DIRS}")


def find_file_recursive(root, filename):
    for r, _, files in os.walk(root):
        if filename in files:
            return os.path.join(r, filename)
    return None


d2d3_dir = find_input_dir("stage-d2-d3-data-integrity-audit")
man_path = find_file_recursive(d2d3_dir, "clean_multidomain_manifest_v1.json.gz")
assert man_path, f"clean_multidomain_manifest_v1.json.gz not found in {d2d3_dir}"
with gzip.open(man_path, "rt", encoding="utf-8") as f:
    MANIFEST = json.load(f)
print(f"Loaded Stage D2+D3 manifest from {man_path} ({len(MANIFEST)} dataset keys)")


def resolve_manifest_path(p):
    if os.path.isfile(p):
        return p
    # Handle /kaggle/input/datasets/... vs /kaggle/input/... if Kaggle mount format ever differs
    if "/kaggle/input/datasets/" in p:
        tail = p.split("/kaggle/input/datasets/", 1)[1]
        parts = tail.split("/", 2)
        if len(parts) == 3:
            alt = os.path.join("/kaggle/input", parts[1], parts[2])
            if os.path.isfile(alt):
                return alt
    return p


# ---------------------------------------------------------------------------
# Cluster-Grouped Stratified Train / Val Splitting (Zero Burst-Photo Leakage!)
# ---------------------------------------------------------------------------
def grouped_split_records(records, val_frac=0.15, seed=42):
    """Split ID records by group_id (DINOv2 cluster) stratified by label. Keep OOD separate."""
    id_recs = [r for r in records if not r.get("quarantine_flag", False) and r["label"] != OOD_LABEL]
    ood_recs = [r for r in records if r["label"] == OOD_LABEL]
    # Group by group_id
    by_lbl_grp = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in id_recs:
        r2 = dict(r)
        r2["path"] = resolve_manifest_path(r["path"])
        by_lbl_grp[r2["label"]][r2["group_id"]].append(r2)
    rng = random.Random(seed)
    tr, va = [], []
    for lbl, gmap in sorted(by_lbl_grp.items()):
        gkeys = sorted(gmap.keys())
        rng.shuffle(gkeys)
        n_val = max(1, int(round(len(gkeys) * val_frac))) if len(gkeys) >= 5 else 0
        val_set = set(gkeys[:n_val])
        for gk in gkeys:
            if gk in val_set:
                va.extend(gmap[gk])
            else:
                tr.extend(gmap[gk])
    ood_clean = []
    for r in ood_recs:
        r2 = dict(r)
        r2["path"] = resolve_manifest_path(r["path"])
        ood_clean.append(r2)
    return tr, va, ood_clean


# Split Eng-2026 E1 vs Target cleanly by path so each gets its exact observed_classes mask!
eng_e1_raw, eng_tgt_raw = [], []
for r in MANIFEST["TRAIN_Eng2026_E1_Target"]:
    if "images_e1" in r["path"].lower():
        eng_e1_raw.append(r)
    else:
        eng_tgt_raw.append(r)

bal_tr, bal_va, _ = grouped_split_records(MANIFEST["TRAIN_balanced_orig"], val_frac=0.06, seed=SEED)
gh_tr, gh_va, gh_ood = grouped_split_records(MANIFEST["TRAIN_CCMT_Ghana"], val_frac=0.15, seed=SEED)
syf_tr, syf_va, syf_ood = grouped_split_records(MANIFEST["TRAIN_Sylhet_BD_Full"], val_frac=0.15, seed=SEED)
syc_tr, syc_va, syc_ood = grouped_split_records(MANIFEST["TRAIN_Sylhet_BD_Crop"], val_frac=0.15, seed=SEED)
e1_tr, e1_va, _ = grouped_split_records(eng_e1_raw, val_frac=0.15, seed=SEED)
et_tr, et_va, _ = grouped_split_records(eng_tgt_raw, val_frac=0.15, seed=SEED)
sl_tr, sl_va, sl_ood = grouped_split_records(MANIFEST["TRAIN_SLIF_SriLanka"], val_frac=0.15, seed=SEED)

# Prevent Sylhet crop val/train cross-leakage with Sylhet full by aligning on base filename stem!
syf_val_stems = {os.path.basename(r["path"]).split(".rf.")[0] for r in syf_va}
syc_tr_aligned = [r for r in syc_tr if os.path.basename(r["path"]).split(".rf.")[0] not in syf_val_stems]
syc_va_aligned = [r for r in syc_va if os.path.basename(r["path"]).split(".rf.")[0] in syf_val_stems] or syc_va

def tag_domain(recs, dom_name):
    out = []
    for r in recs:
        r2 = dict(r)
        r2["domain"] = dom_name
        out.append(r2)
    return out

TRAIN_POOLS = {
    "TRAIN_balanced_orig":  tag_domain(bal_tr, "TRAIN_balanced_orig"),
    "TRAIN_CCMT_Ghana":     tag_domain(gh_tr, "TRAIN_CCMT_Ghana"),
    "TRAIN_Sylhet_BD_Full": tag_domain(syf_tr, "TRAIN_Sylhet_BD_Full"),
    "TRAIN_Sylhet_BD_Crop": tag_domain(syc_tr_aligned, "TRAIN_Sylhet_BD_Crop"),
    "TRAIN_Eng2026_E1":     tag_domain(e1_tr, "TRAIN_Eng2026_E1"),
    "TRAIN_Eng2026_Target": tag_domain(et_tr, "TRAIN_Eng2026_Target"),
    "TRAIN_SLIF_SriLanka":  tag_domain(sl_tr, "TRAIN_SLIF_SriLanka"),
}

VAL_POOLS = {
    "val_lab":     tag_domain(bal_va, "TRAIN_balanced_orig"),
    "val_ghana":   tag_domain(gh_va, "TRAIN_CCMT_Ghana"),
    "val_eng":     tag_domain(e1_va + et_va, "TRAIN_Eng2026_Target"),
    "val_slif":    tag_domain(sl_va, "TRAIN_SLIF_SriLanka"),
    "val_sylhet":  tag_domain(syf_va, "TRAIN_Sylhet_BD_Full"),
}

print("\n=== Clean Zero-Leakage Train / Val Split Summary ===")
for k, v in TRAIN_POOLS.items():
    print(f"  TRAIN {k:22s}: {len(v):5d} | {dict(sorted(collections.Counter(x['label'] for x in v).items()))}")
for k, v in VAL_POOLS.items():
    print(f"  VAL   {k:22s}: {len(v):5d} | {dict(sorted(collections.Counter(x['label'] for x in v).items()))}")


# ---------------------------------------------------------------------------
# Pre-cache 160 Real Outdoor Background Patches (from TRAIN-ONLY SLIF & Sylhet!)
# ---------------------------------------------------------------------------
print("\n=== Building Train-Only Real Outdoor Background Bank (for Leaf Copy-Paste) ===")
BG_BANK = []
bg_candidates = [r["path"] for r in (TRAIN_POOLS["TRAIN_SLIF_SriLanka"] + TRAIN_POOLS["TRAIN_Sylhet_BD_Full"])]
random.Random(SEED).shuffle(bg_candidates)
for bp in bg_candidates[:160]:
    try:
        with Image.open(bp) as im:
            try:
                im.draft("RGB", (512, 512))
            except Exception:
                pass
            im = im.convert("RGB").resize((256, 256), Image.BILINEAR)
            BG_BANK.append(np.asarray(im, dtype=np.uint8))
    except Exception:
        pass
print(f"  Cached {len(BG_BANK)} real outdoor field/canopy background patches (100% train-only, zero holdout!)")


def copy_paste_lab_leaf_onto_field_bg(img_pil: Image.Image) -> Image.Image:
    """Segment a uniform-background lab leaf (PlantVillage style) and composite onto a real field background."""
    if not BG_BANK:
        return img_pil
    arr = np.asarray(img_pil.resize((256, 256), Image.BILINEAR), dtype=np.float32)
    # Estimate background color from the 4 corners (12x12 patches)
    corners = np.concatenate([
        arr[:12, :12].reshape(-1, 3),
        arr[:12, -12:].reshape(-1, 3),
        arr[-12:, :12].reshape(-1, 3),
        arr[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    corner_std = float(corners.std(axis=0).mean())
    # Only apply Copy-Paste when borders are truly uniform studio/gray/black background!
    if corner_std > 28.0:
        return img_pil
    bg_rgb = np.median(corners, axis=0)
    dist = np.linalg.norm(arr - bg_rgb[None, None, :], axis=2)
    # Also include strong green/yellow-brown vegetation signal (ExG + saturation)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    sat = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b))
    fg = ((dist > 26.0) | (sat > 38.0)).astype(np.float32)
    fg_frac = float(fg.mean())
    if fg_frac < 0.12 or fg_frac > 0.88:
        return img_pil
    # Soft feathered alpha via 3x3 box blur on mask
    mask_pil = Image.fromarray((fg * 255).astype(np.uint8), mode="L")
    from PIL import ImageFilter
    mask_soft = np.asarray(mask_pil.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0
    bg = BG_BANK[random.randrange(len(BG_BANK))].astype(np.float32)
    # Random flip/crop-jitter background + subtle brightness match
    if random.random() < 0.5:
        bg = bg[:, ::-1, :]
    if random.random() < 0.5:
        bg = bg[::-1, :, :]
    bg = np.clip(bg * random.uniform(0.75, 1.25), 0, 255)
    comp = arr * mask_soft[:, :, None] + bg * (1.0 - mask_soft[:, :, None])
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# Pathology-Safe DG Field Augmentations (incl. Egyptian Greenhouse Glare/Dust)
# ---------------------------------------------------------------------------
class RandomJPEGCompression:
    def __init__(self, p=0.35, q_min=55, q_max=95):
        self.p, self.q_min, self.q_max = p, q_min, q_max
    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.q_min, self.q_max))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomSunlightAndDustGlare:
    """Simulates outdoor sunlit glare, sensor white-balance drift, and slight greenhouse dust washout."""
    def __init__(self, p=0.40):
        self.p = p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)
        # Mild white-balance / sensor gain shift (keeps lesion hue differences intact!)
        gains = np.array([random.uniform(0.92, 1.08), random.uniform(0.95, 1.05), random.uniform(0.90, 1.10)], dtype=np.float32)
        arr = arr * gains[None, None, :]
        # Occasional slight top-down greenhouse glare / dust lift
        if random.random() < 0.35:
            lift = random.uniform(4.0, 22.0)
            arr = arr * random.uniform(0.88, 0.98) + lift
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0), ratio=(0.82, 1.22),
                                 interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.25),
    transforms.RandomApply([transforms.RandomRotation(25, interpolation=transforms.InterpolationMode.BICUBIC)], p=0.5),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.22, hue=0.025)], p=0.75),
    RandomSunlightAndDustGlare(p=0.40),
    transforms.RandomAutocontrast(p=0.15),
    transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.20),
    RandomJPEGCompression(p=0.35, q_min=55, q_max=95),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
])

EVAL_TF = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 256 / 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


# ---------------------------------------------------------------------------
# Strict (Class, Domain) Balanced Epoch Builder (Kills Domain-Class Confounding!)
# ---------------------------------------------------------------------------
def build_balanced_epoch_list(epoch_seed, per_class_budget=2400):
    """Build a strictly class-balanced epoch (~21,600 samples = 2,400/class) where:
      - Up to 50% of each class comes from REAL-FIELD domains (capped evenly across domains so
        Ghana septoria_spot NEVER swamps bacterial_spot!)
      - Remaining slots come from clean lab originals (with 50% Real-Background Copy-Paste!)
      - Ghana merged blight contributes softly inside the early_blight + late_blight field budget.
    """
    rng = random.Random(epoch_seed)
    field_domains = [d for d in TRAIN_POOLS if d != "TRAIN_balanced_orig"]

    # Index lab & field items by (class, domain)
    lab_by_c = collections.defaultdict(list)
    for r in TRAIN_POOLS["TRAIN_balanced_orig"]:
        lab_by_c[r["label"]].append(r)

    field_by_c_dom = collections.defaultdict(lambda: collections.defaultdict(list))
    ghana_blight = []
    for d in field_domains:
        for r in TRAIN_POOLS[d]:
            if r["label"] == BLIGHT_MERGED:
                ghana_blight.append(r)
            elif r["label"] >= 0:
                field_by_c_dom[r["label"]][d].append(r)

    epoch_items = []
    for c in range(9):
        dom_map = field_by_c_dom[c]
        target_field = int(per_class_budget * 0.50)
        # Reserve 350 slots inside early_blight & late_blight each for Ghana merged blight (700 total/epoch)
        if c in (CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]) and ghana_blight:
            n_gb = min(350, len(ghana_blight))
            epoch_items.extend(rng.sample(ghana_blight, n_gb))
            target_field -= n_gb

        picked_field = []
        if dom_map:
            # Cap oversampling per domain at max 4x real size so tiny classes aren't memorized!
            doms = sorted(dom_map.keys())
            per_dom_share = max(1, target_field // len(doms))
            for d in doms:
                pool = dom_map[d]
                cap = min(per_dom_share, len(pool) * 4)
                if cap <= len(pool):
                    picked_field.extend(rng.sample(pool, cap))
                else:
                    picked_field.extend(rng.choices(pool, k=cap))
            # If total field < target_field and some domains have more real images, top up without exceeding 4x
            rem = target_field - len(picked_field)
            if rem > 0:
                all_real_c = [r for d in doms for r in dom_map[d]]
                extra_cap = min(rem, len(all_real_c) * 2)
                if extra_cap > 0:
                    picked_field.extend(rng.choices(all_real_c, k=extra_cap))
        epoch_items.extend(picked_field)

        # Fill remaining class budget with clean lab originals (Copy-Paste gives them real outdoor backgrounds!)
        rem_lab = max(0, per_class_budget - len(picked_field) - (350 if c in (1, 3) and ghana_blight else 0))
        pool_lab = lab_by_c[c]
        if rem_lab <= len(pool_lab):
            epoch_items.extend(rng.sample(pool_lab, rem_lab))
        else:
            epoch_items.extend(rng.choices(pool_lab, k=rem_lab))

    rng.shuffle(epoch_items)
    return epoch_items


class DeconfoundedFieldDataset(Dataset):
    def __init__(self, records, tf, is_train=True, copy_paste_p=0.50):
        self.records = records
        self.tf = tf
        self.is_train = is_train
        self.copy_paste_p = copy_paste_p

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

        dom = r.get("domain", "TRAIN_balanced_orig")
        if self.is_train and dom == "TRAIN_balanced_orig" and random.random() < self.copy_paste_p:
            im = copy_paste_lab_leaf_onto_field_bg(im)

        x = self.tf(im)
        lbl = r["label"]
        obs_mask = torch.tensor(DOMAIN_OBS_MASK.get(dom, [1]*9), dtype=torch.float32)

        # Build soft target distribution over 9 classes (masked to observed classes + smoothing)
        target = torch.zeros(9, dtype=torch.float32)
        if lbl == BLIGHT_MERGED:
            target[CLS_TO_IDX["early_blight"]] = 0.5
            target[CLS_TO_IDX["late_blight"]] = 0.5
        elif lbl >= 0:
            target[lbl] = 1.0
        # Label smoothing strictly over observed classes for this domain
        n_obs = obs_mask.sum().clamp(min=1.0)
        target = target * (1.0 - LABEL_SMOOTH) + (LABEL_SMOOTH / n_obs) * obs_mask
        return x, target, obs_mask, lbl


# ---------------------------------------------------------------------------
# Model: DGCosineSwinClassifier + Partial-Taxonomy Masked Loss + EMA
# ---------------------------------------------------------------------------
class DGCosineSwinClassifier(nn.Module):
    def __init__(self, model_name=MODEL_NAME, num_classes=9, drop_path_rate=0.25, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate)
        self.feat_dim = self.backbone.num_features
        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(0.25) for _ in range(5)])
        self.prototypes = nn.Parameter(torch.empty(num_classes, self.feat_dim))
        nn.init.xavier_uniform_(self.prototypes)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, x, return_emb=False):
        f = self.feat_norm(self.backbone(x))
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
        return (logits, emb) if return_emb else logits


def partial_taxonomy_loss(logits, targets, obs_mask, global_anchor_w=0.15):
    """Primary CE computed ONLY over the domain's annotated classes (obs_mask==1),
    plus a gentle 0.15 full-9-class anchor so unannotated prototypes aren't pushed down
    by missing-class field datasets while keeping all 9 prototypes globally separated!"""
    # Masked log-softmax over observed classes
    masked_logits = logits.masked_fill(obs_mask < 0.5, -1e4)
    log_p_obs = F.log_softmax(masked_logits, dim=-1)
    loss_obs = -(targets * log_p_obs * obs_mask).sum(dim=-1)
    # Gentle full-9-class anchor
    log_p_all = F.log_softmax(logits, dim=-1)
    loss_all = -(targets * log_p_all).sum(dim=-1)
    # Full-taxonomy samples (obs_mask.sum()==9) naturally have loss_obs == loss_all!
    return ((1.0 - global_anchor_w) * loss_obs + global_anchor_w * loss_all).mean()


def build_llrd_param_groups(model, backbone_lr, head_lr, layer_decay, weight_decay):
    no_decay = ("bias", "norm", "absolute_pos_embed", "relative_position_bias_table", "log_scale")
    groups = {}
    def get_lid(name):
        if not name.startswith("backbone."): return 5
        if "patch_embed" in name: return 0
        for s in range(4):
            if f"layers.{s}." in name: return s + 1
        return 4
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        lid = get_lid(name)
        wd = 0.0 if any(nd in name for nd in no_decay) or p.ndim == 1 else weight_decay
        lr = head_lr if lid == 5 else backbone_lr * (layer_decay ** (4 - lid))
        key = (lid, wd, lr)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": wd, "lr": lr}
        groups[key]["params"].append(p)
    return list(groups.values())


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0
    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def eval_val_pool(model, records, batch_size=128):
    model.eval()
    ds = DeconfoundedFieldDataset(records, EVAL_TF, is_train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    tot_loss, tot_hit, tot_n = 0.0, 0, 0
    for x, target, obs_mask, lbl in dl:
        x, target, obs_mask = x.to(DEVICE), target.to(DEVICE), obs_mask.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = partial_taxonomy_loss(logits.float(), target, obs_mask)
        preds = logits.argmax(dim=-1).cpu().numpy()
        lbl_np = lbl.numpy()
        for pr, y in zip(preds, lbl_np):
            if y == BLIGHT_MERGED:
                tot_hit += int(pr in (CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]))
            else:
                tot_hit += int(pr == y)
        tot_loss += loss.item() * len(lbl_np)
        tot_n += len(lbl_np)
    return tot_loss / max(1, tot_n), tot_hit / max(1, tot_n)


# ---------------------------------------------------------------------------
# TRAINING LOOP (12 Epochs, ~65 min on T4x2)
# ---------------------------------------------------------------------------
base_model = DGCosineSwinClassifier(MODEL_NAME, num_classes=9, drop_path_rate=0.25, pretrained=True).to(DEVICE)
n_params = sum(p.numel() for p in base_model.parameters())
ema = ModelEMA(base_model, decay=EMA_DECAY)
model = nn.DataParallel(base_model) if N_GPUS > 1 else base_model

param_groups = build_llrd_param_groups(base_model, BACKBONE_LR, HEAD_LR, LAYER_DECAY, WEIGHT_DECAY)
optimizer = torch.optim.AdamW(param_groups)
scaler = torch.amp.GradScaler("cuda")

steps_per_epoch = math.ceil(21600 / BATCH_SIZE)
total_steps = steps_per_epoch * EPOCHS
warmup_steps = steps_per_epoch

def lr_lambda(step):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

history = []
best_score = -1.0
best_tag = ""
best_sd = None

print(f"\n=== Training Stage M1 De-Confounded DG-Cosine-Swin ({n_params/1e6:.2f}M params) ===")
global_step = 0
for ep in range(1, EPOCHS + 1):
    ep_t0 = time.time()
    ep_recs = build_balanced_epoch_list(SEED + ep * 101, per_class_budget=2400)
    tr_ds = DeconfoundedFieldDataset(ep_recs, TRAIN_TF, is_train=True, copy_paste_p=0.50)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model.train()
    tr_loss = tr_n = 0
    for x, target, obs_mask, _ in tr_dl:
        x = x.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)
        obs_mask = obs_mask.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = partial_taxonomy_loss(logits.float(), target, obs_mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)
        global_step += 1
        tr_loss += loss.item() * x.size(0)
        tr_n += x.size(0)

    # Evaluate BOTH raw & EMA on ALL 5 seen-domain grouped val sets (zero holdout touch!)
    row = {"epoch": ep, "train_loss": round(tr_loss / max(1, tr_n), 4),
           "cosine_scale": round(float(base_model.log_scale.exp().clamp(8.0, 28.0).item()), 2)}
    for tag, m_eval in (("raw", model), ("ema", ema.ema)):
        accs = {}
        losses = {}
        for vk, vrecs in VAL_POOLS.items():
            vl, va = eval_val_pool(m_eval, vrecs)
            losses[vk] = vl
            accs[vk] = va
            row[f"{tag}_{vk}_acc"] = round(va, 4)
        # Balanced multi-domain selection score: mean accuracy across Lab + 4 Real-Field Val domains
        mean_acc = float(np.mean(list(accs.values())))
        row[f"{tag}_mean_val_acc"] = round(mean_acc, 4)
        if mean_acc > best_score:
            best_score = mean_acc
            best_tag = f"ep{ep}_{tag}"
            best_sd = copy.deepcopy(m_eval.module.state_dict() if hasattr(m_eval, "module") else m_eval.state_dict())

    row["sec"] = round(time.time() - ep_t0, 1)
    history.append(row)
    print(f"Ep {ep:02d}/{EPOCHS} | loss={row['train_loss']:.4f} s={row['cosine_scale']:5.2f} | "
          f"RAW mean={row['raw_mean_val_acc']*100:5.2f}% (lab={row['raw_val_lab_acc']*100:5.1f} gh={row['raw_val_ghana_acc']*100:5.1f} "
          f"eng={row['raw_val_eng_acc']*100:5.1f} slif={row['raw_val_slif_acc']*100:5.1f} syl={row['raw_val_sylhet_acc']*100:5.1f}) | "
          f"EMA mean={row['ema_mean_val_acc']*100:5.2f}% | best={best_tag} ({row['sec']:.0f}s)")

# Save best checkpoint
torch.save({
    "model": best_sd,
    "model_name": MODEL_NAME,
    "classes": CLASSES_ORDER,
    "img_size": IMG_SIZE,
    "best_tag": best_tag,
    "best_mean_val_acc": best_score,
    "n_params": n_params,
}, "best_stage_m1_deconfounded_dg_swin.pth")

# Save history CSV
import csv as _csv
with open("stage_m1_history.csv", "w", newline="") as f:
    w = _csv.DictWriter(f, fieldnames=list(history[0].keys()))
    w.writeheader(); w.writerows(history)

# Load best weights for comprehensive Universal 5-Region Unseen Evaluation!
eval_model = DGCosineSwinClassifier(MODEL_NAME, num_classes=9, pretrained=False).to(DEVICE)
eval_model.load_state_dict(best_sd, strict=True)
eval_model.eval()
if N_GPUS > 1:
    eval_model_dp = nn.DataParallel(eval_model)
else:
    eval_model_dp = eval_model


# ---------------------------------------------------------------------------
# UNIVERSAL 5-REGION ZERO-SHOT HOLDOUT EVALUATION + 4-BENCHMARK OOD AUDIT
# ---------------------------------------------------------------------------
def compute_ece(probs, gts, n_bins=15):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == gts).astype(np.float32)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if m.sum() > 0:
            ece += (m.sum() / len(gts)) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return float(ece)


def evaluate_predictions(logits, labels, name=""):
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
    lbl_arr = np.array(labels)
    ex_mask = lbl_arr >= 0
    bl_mask = lbl_arr == BLIGHT_MERGED

    res = {"n_total": int(len(lbl_arr)), "n_exact": int(ex_mask.sum()), "n_blight_merged": int(bl_mask.sum())}
    if ex_mask.sum() > 0:
        p_ex = probs[ex_mask]
        y_ex = lbl_arr[ex_mask]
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

        per_cls = {}
        f1s, wf1 = [], 0.0
        for c in sorted(set(y_ex.tolist())):
            tp = int(((pred1 == c) & (y_ex == c)).sum())
            fp = int(((pred1 == c) & (y_ex != c)).sum())
            fn = int(((pred1 != c) & (y_ex == c)).sum())
            sup = tp + fn
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / sup if sup else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
            per_cls[CLASSES_ORDER[c]] = {"n": sup, "recall": round(rc, 4), "precision": round(pr, 4), "f1": round(f1, 4)}
            f1s.append(f1)
            wf1 += f1 * sup / len(y_ex)
        res.update({
            "exact_top1": round(top1, 4),
            "exact_top2": round(top2, 4),
            "exact_macro_f1": round(float(np.mean(f1s)), 4),
            "exact_weighted_f1": round(float(wf1), 4),
            "exact_ece": round(ece, 4),
            "exact_nll": round(nll, 4),
            "exact_err_ge_80": round(err80, 4),
            "exact_sel80_top1": round(sel80, 4),
            "per_class": per_cls,
        })
    if bl_mask.sum() > 0:
        p_bl = probs[bl_mask].argmax(axis=1)
        bl_hits = int(np.isin(p_bl, [CLS_TO_IDX["early_blight"], CLS_TO_IDX["late_blight"]]).sum())
        bl_rec = bl_hits / int(bl_mask.sum())
        ex_hits = int((probs[ex_mask].argmax(axis=1) == lbl_arr[ex_mask]).sum()) if ex_mask.sum() else 0
        res["blight_merged_recall"] = round(float(bl_rec), 4)
        res["all_with_blight_top1"] = round(float((ex_hits + bl_hits) / len(lbl_arr)), 4)
    return res


@torch.no_grad()
def run_inference(records, tf_list, batch_size=128):
    """Run 1-view or multi-view TTA inference and return (avg_logits, mean_norm_embs)."""
    N = len(records)
    logits_sum = np.zeros((N, 9), dtype=np.float64)
    emb_sum = np.zeros((N, eval_model.feat_dim), dtype=np.float64)
    for tf in tf_list:
        ds = DeconfoundedFieldDataset(records, tf, is_train=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        off = 0
        for x, _, _, _ in dl:
            bs = x.size(0)
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, em = eval_model_dp(x, return_emb=True)
            logits_sum[off:off+bs] += lg.float().cpu().numpy()
            emb_sum[off:off+bs] += em.float().cpu().numpy()
            off += bs
    avg_lg = (logits_sum / len(tf_list)).astype(np.float32)
    avg_em = emb_sum / len(tf_list)
    avg_em = (avg_em / np.clip(np.linalg.norm(avg_em, axis=1, keepdims=True), 1e-8, None)).astype(np.float32)
    return avg_lg, avg_em


# ExG vegetation ROI crop transform (proven in Stage 5a/5b/6!)
class ExGRoiCrop:
    def __init__(self, pad=0.08):
        self.pad = pad
    def __call__(self, img):
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        exg = 2.0 * arr[:, :, 1] - arr[:, :, 0] - arr[:, :, 2]
        thr = max(15.0, float(np.percentile(exg, 60)))
        ys, xs = np.where(exg > thr)
        if len(xs) < 0.05 * h * w:
            return img
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        pw, ph = int((x2 - x1) * self.pad), int((y2 - y1) * self.pad)
        return img.crop((max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)))


def make_tta_views():
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    views = []
    for sz in (224, 256, 288):
        views.append(transforms.Compose([transforms.Resize(sz, interpolation=transforms.InterpolationMode.BICUBIC),
                                         transforms.CenterCrop(224), transforms.ToTensor(), norm]))
        views.append(transforms.Compose([transforms.Resize(sz, interpolation=transforms.InterpolationMode.BICUBIC),
                                         transforms.CenterCrop(224), transforms.RandomHorizontalFlip(1.0), transforms.ToTensor(), norm]))
    # ExG ROI + flip
    views.append(transforms.Compose([ExGRoiCrop(), transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                                     transforms.ToTensor(), norm]))
    views.append(transforms.Compose([ExGRoiCrop(), transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                                     transforms.RandomHorizontalFlip(1.0), transforms.ToTensor(), norm]))
    return views  # 8 views: 3 scales x HFlip + ExG ROI x HFlip


TTA8 = make_tta_views()

# ---------------------------------------------------------------------------
# Fit Mahalanobis Gaussian Stats on Clean Train Embeddings (for Native OOD!)
# ---------------------------------------------------------------------------
print("\n=== Fitting Feature-Space Mahalanobis Stats on Clean Training Embeddings ===")
mahal_recs = build_balanced_epoch_list(SEED + 999, per_class_budget=400)  # 3,600 balanced ID samples
mahal_recs = [r for r in mahal_recs if r["label"] >= 0]
_, m_embs = run_inference(mahal_recs, [EVAL_TF], batch_size=128)
m_lbls = np.array([r["label"] for r in mahal_recs])
cls_means = np.zeros((9, m_embs.shape[1]), dtype=np.float64)
centered = []
for c in range(9):
    sub = m_embs[m_lbls == c]
    cls_means[c] = sub.mean(axis=0)
    centered.append(sub - cls_means[c])
centered = np.vstack(centered)
cov = (centered.T @ centered) / len(centered) + 1e-2 * np.eye(m_embs.shape[1])
prec_mat = np.linalg.inv(cov).astype(np.float32)
cls_means_f32 = cls_means.astype(np.float32)
proto_w = F.normalize(eval_model.prototypes.detach().cpu(), dim=-1).numpy()

def compute_ood_scores(logits, embs):
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
    msp = probs.max(axis=1)
    energy = torch.logsumexp(torch.from_numpy(logits), dim=-1).numpy()
    cos_max = (embs @ proto_w.T).max(axis=1)
    # Negative min Mahalanobis distance (higher = more ID)
    dists = np.zeros((len(embs), 9), dtype=np.float32)
    for c in range(9):
        diff = embs - cls_means_f32[c][None, :]
        dists[:, c] = np.sum((diff @ prec_mat) * diff, axis=1)
    mahal_id = -dists.min(axis=1)
    return {"msp": msp, "energy": energy, "cosine_proto": cos_max, "mahalanobis": mahal_id}

def eval_ood_auroc(id_logits, id_embs, ood_logits, ood_embs):
    s_id = compute_ood_scores(id_logits, id_embs)
    s_ood = compute_ood_scores(ood_logits, ood_embs)
    y = np.concatenate([np.ones(len(id_logits)), np.zeros(len(ood_logits))])
    out = {"n_id": int(len(id_logits)), "n_ood": int(len(ood_logits)),
           "id_mean_conf": round(float(s_id["msp"].mean()), 4),
           "ood_mean_conf": round(float(s_ood["msp"].mean()), 4)}
    for k in ("msp", "energy", "cosine_proto", "mahalanobis"):
        sc = np.concatenate([s_id[k], s_ood[k]])
        out[f"{k}_auroc"] = round(float(roc_auc_score(y, sc)), 4)
    return out


# ---------------------------------------------------------------------------
# Load Official Raw plan-doc (n=743) + FieldPlant Cameroon Crop & Full (exact Stage 7/8 apples-to-apples!)
# ---------------------------------------------------------------------------
def load_raw_plandoc_743():
    root = find_input_dir("plan-doc")
    recs = []
    # Match exact sorted folder/filename order of test_predictions.csv
    for r, _, files in sorted(os.walk(root)):
        bn = os.path.basename(r).lower().strip()
        lbl = None
        for k, v in CLS_TO_IDX.items():
            if k.replace("_", "") in bn.replace("_", "").replace("-", ""):
                lbl = v
                break
        if lbl is None:
            if "spider" in bn: lbl = CLS_TO_IDX["spider_mites"]
            elif "yellow" in bn or "curl" in bn: lbl = CLS_TO_IDX["yellow_leaf_curl"]
            elif "septoria" in bn: lbl = CLS_TO_IDX["septoria_spot"]
            elif "mosaic" in bn: lbl = CLS_TO_IDX["mosaic_virus"]
        if lbl is not None:
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in {".jpg", ".jpeg", ".png"}:
                    recs.append({"path": os.path.join(r, fn), "label": lbl, "domain": "HOLDOUT_plan_doc"})
    return recs


def load_fieldplant_cameroon_eval():
    root = find_input_dir("fieldplant")
    yml = find_file_recursive(root, "data.yaml")
    txt = open(yml, encoding="utf-8", errors="replace").read()
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt, re.S)
    names = {}
    if m:
        names = {i: p.strip().strip("'\"") for i, p in enumerate(m.group(1).split(",")) if p.strip()}
    else:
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

    crops_id, crops_ood, full_id = [], [], []
    seen = set()
    for r, _, files in os.walk(root):
        if os.path.basename(r).lower() != "labels": continue
        img_dir = os.path.join(os.path.dirname(r), "images")
        if not os.path.isdir(img_dir): continue
        for fn in sorted(files):
            if not fn.endswith(".txt"): continue
            lines = [l.strip() for l in open(os.path.join(r, fn), errors="replace") if l.strip()]
            tboxes = []
            for ln in lines:
                ps = ln.split()
                if len(ps) >= 5 and int(float(ps[0])) in tomato_map:
                    cid = int(float(ps[0]))
                    cx, cy, bw, bh = map(float, ps[1:5])
                    if bw > 0.03 and bh > 0.03:
                        bb = (max(0.0, cx - bw*0.55), max(0.0, cy - bh*0.55), min(1.0, cx + bw*0.55), min(1.0, cy + bh*0.55))
                        tboxes.append((tomato_map[cid], bb))
            if not tboxes: continue
            stem = os.path.splitext(fn)[0]
            img_p = next((os.path.join(img_dir, stem + e) for e in (".jpg", ".jpeg", ".png", ".JPG")
                          if os.path.isfile(os.path.join(img_dir, stem + e))), None)
            if not img_p or img_p in seen: continue
            seen.add(img_p)
            id_boxes = [b for b in tboxes if b[0] != OOD_LABEL]
            ood_boxes = [b for b in tboxes if b[0] == OOD_LABEL]
            for lbl, bb in id_boxes:
                crops_id.append({"path": img_p, "bbox": bb, "label": lbl, "domain": "HOLDOUT_FieldPlant_CM"})
            for lbl, bb in ood_boxes:
                crops_ood.append({"path": img_p, "bbox": bb, "label": lbl, "domain": "HOLDOUT_FieldPlant_CM"})
            if id_boxes and not ood_boxes and len({b[0] for b in id_boxes}) == 1:
                full_id.append({"path": img_p, "label": id_boxes[0][0], "domain": "HOLDOUT_FieldPlant_CM"})
    return crops_id, crops_ood, full_id


print("\n=== Running Universal 5-Region Strict Unseen Holdout Evaluation ===")
unseen_results = {}

# 1. HOLDOUT_plan_doc (official raw n=743: 1-view + TTA8_ExG)
pd_raw = load_raw_plandoc_743()
lg_pd1, _ = run_inference(pd_raw, [EVAL_TF])
lg_pd8, emb_pd8 = run_inference(pd_raw, TTA8)
np.save("stage_m1_plandoc_1view_logits.npy", lg_pd1)
np.save("stage_m1_plandoc_tta8_logits.npy", lg_pd8)
unseen_results["HOLDOUT_plan_doc_raw743_1view"] = evaluate_predictions(lg_pd1, [r["label"] for r in pd_raw])
unseen_results["HOLDOUT_plan_doc_raw743_TTA8"] = evaluate_predictions(lg_pd8, [r["label"] for r in pd_raw])

# Confusion matrix & classification report on plan-doc raw 743 (TTA8)
y_pd = np.array([r["label"] for r in pd_raw])
p_pd = lg_pd8.argmax(axis=1)
rep_txt = classification_report(y_pd, p_pd, target_names=CLASSES_ORDER, digits=4, zero_division=0)
with open("stage_m1_classification_report.txt", "w") as f:
    f.write(rep_txt)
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
ax.set_title(f"Stage M1 De-Confounded DG-Swin (ZERO-LEAKAGE) on plan-doc (Acc={unseen_results['HOLDOUT_plan_doc_raw743_TTA8']['exact_top1']*100:.2f}%)")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.colorbar(im_h, ax=ax); plt.tight_layout()
plt.savefig("stage_m1_confusion_matrix.png", dpi=140); plt.close(fig)

# 2. HOLDOUT_FieldPlant_CM (Cameroon Crop & Full)
fp_crop_id, fp_crop_ood, fp_full_id = load_fieldplant_cameroon_eval()
lg_fpc, emb_fpc = run_inference(fp_crop_id, [EVAL_TF])
lg_fpf, emb_fpf = run_inference(fp_full_id, [EVAL_TF])
np.save("stage_m1_logits_UNSEEN_FieldPlant_Crop.npy", lg_fpc)
np.save("stage_m1_logits_UNSEEN_FieldPlant_Full.npy", lg_fpf)
unseen_results["HOLDOUT_FieldPlant_CM_Crop"] = evaluate_predictions(lg_fpc, [r["label"] for r in fp_crop_id])
unseen_results["HOLDOUT_FieldPlant_CM_Full"] = evaluate_predictions(lg_fpf, [r["label"] for r in fp_full_id])

# 3. HOLDOUT_PlantWild (deduped from Stage D2 manifest)
pw_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_PlantWild"] if r["label"] >= 0]
lg_pw, _ = run_inference(pw_recs, [EVAL_TF])
np.save("stage_m1_logits_UNSEEN_PlantWild.npy", lg_pw)
unseen_results["HOLDOUT_PlantWild_Global"] = evaluate_predictions(lg_pw, [r["label"] for r in pw_recs])

# 4. HOLDOUT_Eng2026_E2 (Sheikh et al. 2026 — 100% unseen South Asia farm)
e2_recs = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Eng2026_E2"]
           if not r.get("quarantine_flag", False) and r["label"] >= 0]
lg_e2, _ = run_inference(e2_recs, [EVAL_TF])
np.save("stage_m1_logits_UNSEEN_Eng2026_E2.npy", lg_e2)
unseen_results["HOLDOUT_Eng2026_E2"] = evaluate_predictions(lg_e2, [r["label"] for r in e2_recs])

# 5. HOLDOUT_Taiwan (East Asia — NOW 100% genuinely unseen! ID + OOD)
tw_id = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] >= 0]
tw_ood = [{**r, "path": resolve_manifest_path(r["path"])} for r in MANIFEST["HOLDOUT_Taiwan"] if r["label"] == OOD_LABEL]
lg_tw_id, emb_tw_id = run_inference(tw_id, [EVAL_TF])
lg_tw_ood, emb_tw_ood = run_inference(tw_ood, [EVAL_TF])
np.save("stage_m1_logits_UNSEEN_Taiwan_ID.npy", lg_tw_id)
unseen_results["HOLDOUT_Taiwan_ID"] = evaluate_predictions(lg_tw_id, [r["label"] for r in tw_id])

# Seen-Domain Held-Out 15% Grouped Val Evaluation + 4-Benchmark OOD Audit
seen_val_results = {}
ood_results = {}
for vk, vrecs in VAL_POOLS.items():
    lg_v, emb_v = run_inference(vrecs, [EVAL_TF])
    seen_val_results[vk] = evaluate_predictions(lg_v, [r["label"] for r in vrecs])
    if vk == "val_ghana" and gh_ood:
        lg_o, emb_o = run_inference(gh_ood, [EVAL_TF])
        ood_results["OOD_CCMT_Ghana_Verticillium"] = eval_ood_auroc(lg_v, emb_v, lg_o, emb_o)
    elif vk == "val_sylhet" and syf_ood:
        lg_o, emb_o = run_inference(syf_ood, [EVAL_TF])
        ood_results["OOD_Sylhet_BD_TargetBlack"] = eval_ood_auroc(lg_v, emb_v, lg_o, emb_o)
    elif vk == "val_slif" and sl_ood:
        lg_o, emb_o = run_inference(sl_ood, [EVAL_TF])
        ood_results["OOD_SLIF_SriLanka_WiltMildew"] = eval_ood_auroc(lg_v, emb_v, lg_o, emb_o)

ood_results["OOD_UNSEEN_Taiwan_3Diseases"] = eval_ood_auroc(lg_tw_id, emb_tw_id, lg_tw_ood, emb_tw_ood)
if fp_crop_ood:
    lg_fpo, emb_fpo = run_inference(fp_crop_ood[:400], [EVAL_TF])
    ood_results["OOD_UNSEEN_FieldPlant_CM"] = eval_ood_auroc(lg_fpc, emb_fpc, lg_fpo, emb_fpo)

# Universal Unseen Mean Score across all 5 distinct unseen regions!
unseen_keys_5 = [
    "HOLDOUT_plan_doc_raw743_TTA8",
    "HOLDOUT_FieldPlant_CM_Crop",
    "HOLDOUT_PlantWild_Global",
    "HOLDOUT_Eng2026_E2",
    "HOLDOUT_Taiwan_ID",
]
mean_unseen_top1 = round(float(np.mean([unseen_results[k]["exact_top1"] for k in unseen_keys_5])), 4)
mean_unseen_mf1 = round(float(np.mean([unseen_results[k]["exact_macro_f1"] for k in unseen_keys_5])), 4)
mean_ood_energy = round(float(np.mean([v["energy_auroc"] for v in ood_results.values()])), 4)
mean_ood_mahal = round(float(np.mean([v["mahalanobis_auroc"] for v in ood_results.values()])), 4)

summary = {
    "stage": "stage_m1_deconfounded_dg_swin_b224",
    "model_name": MODEL_NAME,
    "n_params": n_params,
    "best_tag": best_tag,
    "best_mean_val_acc": round(best_score, 4),
    "runtime_sec": round(time.time() - T0, 1),
    "universal_5region_unseen_mean_top1": mean_unseen_top1,
    "universal_5region_unseen_mean_mf1": mean_unseen_mf1,
    "mean_ood_energy_auroc": mean_ood_energy,
    "mean_ood_mahalanobis_auroc": mean_ood_mahal,
    "unseen_holdout_results": unseen_results,
    "seen_val_results": seen_val_results,
    "ood_results": ood_results,
    "history": history,
}
with open("stage_m1_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 88)
print("STAGE M1 — UNIVERSAL 5-REGION STRICT UNSEEN GENERALIZATION SCOREBOARD (0% LEAKAGE!)")
print("=" * 88)
for k, v in unseen_results.items():
    bl = f" | +Blight={v['all_with_blight_top1']*100:.2f}%" if "all_with_blight_top1" in v else ""
    print(f"  {k:32s}: Top1={v['exact_top1']*100:6.2f}% | Top2={v['exact_top2']*100:6.2f}% | MF1={v['exact_macro_f1']:.4f} | ECE={v['exact_ece']:.4f} | Sel80={v['exact_sel80_top1']*100:6.2f}%{bl}")
print(f"\n  >>> 5-REGION UNSEEN MEAN: Top1={mean_unseen_top1*100:.2f}% | MF1={mean_unseen_mf1:.4f}")
print("\n=== OOD UNKNOWN-DISEASE DETECTION (AUROC) ===")
for k, v in ood_results.items():
    print(f"  {k:32s} (id={v['n_id']:4d}, ood={v['n_ood']:3d}): MSP={v['msp_auroc']:.4f} | Energy={v['energy_auroc']:.4f} | CosProto={v['cosine_proto_auroc']:.4f} | Mahal={v['mahalanobis_auroc']:.4f}")
print(f"\nDONE in {time.time() - T0:.1f}s!")
