import os, re, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image

ALL_CLASSES = ["bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_mold",
               "mosaic_virus", "septoria_spot", "spider_mites", "yellow_leaf_curl"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- data
def canon(name):
    n = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    if n in ("tomato leaf", "tomato healthy") or "healthy" in n: return "healthy"
    if "bacterial" in n: return "bacterial_spot"
    if "early" in n: return "early_blight"
    if "late" in n and "blight" in n: return "late_blight"
    if "mold" in n or "mould" in n: return "leaf_mold"
    if "mosaic" in n: return "mosaic_virus"
    if "septoria" in n: return "septoria_spot"
    if "spider" in n or "mite" in n: return "spider_mites"
    if "yellow" in n or "curl" in n: return "yellow_leaf_curl"
    return None


def scan(root, classes):
    paths, labels = [], []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        cls = canon(os.path.basename(dp))
        if cls not in classes:
            continue
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() in EXT:
                paths.append(os.path.join(dp, f))
                labels.append(classes.index(cls))
    return paths, labels


def split_train_val(labels, n_classes):
    """Same 97/3 per-class split as the teacher notebook (the teacher never trained on the 3%)."""
    rs = np.random.RandomState(0)
    train, val = [], []
    for c in range(n_classes):
        ids = np.where(np.array(labels) == c)[0]
        rs.shuffle(ids)
        k = max(1, int(0.03 * len(ids)))
        val += ids[:k].tolist()
        train += ids[k:].tolist()
    return train, val


def load256(path):
    im = Image.open(path)
    im.draft("RGB", (512, 512))
    im = im.convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.BICUBIC)
    return np.asarray(im)


def cache_array(cache_dir, split, n):
    return np.memmap(os.path.join(cache_dir, split + ".u8"), dtype=np.uint8, mode="r", shape=(n, 256, 256, 3))


def prep_eval(x_u8, img):
    x = x_u8.permute(0, 3, 1, 2).float().div(255)
    if x.shape[-1] != img:
        x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict(model, array, img, device, batch=96):
    """Logits for every image of a cached uint8 array."""
    model.eval()
    out = []
    for i in range(0, len(array), batch):
        x = torch.from_numpy(np.array(array[i:i + batch])).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(prep_eval(x, img)).float().cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- models
class MixStyle(nn.Module):
    """Mixes channel mean/std between images of a batch (training only, no parameters)."""
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p:
            return x
        B, dt = x.size(0), x.dtype
        x = x.float()
        mu = x.mean((2, 3), keepdim=True)
        sig = (x.var((2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        xn = (x - mu) / sig
        lam = self.beta.sample((B, 1, 1, 1)).to(x.device)
        perm = torch.randperm(B, device=x.device)
        return (xn * (sig * lam + sig[perm] * (1 - lam)) + mu * lam + mu[perm] * (1 - lam)).to(dt)


class TeacherNet(nn.Module):
    """FusionNet of the teacher notebook, inference path only."""
    def __init__(self, num_classes, img, vit_name, proj=512, head_drop=0.2):
        super().__init__()
        self.cnn = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=0, global_pool="")
        self.vit = timm.create_model(vit_name, pretrained=False, num_classes=0, img_size=img)
        fc, fv = self.cnn.num_features, 2 * self.vit.embed_dim
        self.ln_c, self.ln_v = nn.LayerNorm(fc), nn.LayerNorm(fv)
        self.aux_c, self.aux_v = nn.Linear(fc, num_classes), nn.Linear(fv, num_classes)
        self.pc = nn.Sequential(nn.Linear(fc, proj), nn.GELU())
        self.pv = nn.Sequential(nn.Linear(fv, proj), nn.GELU())
        self.fuse = nn.Sequential(nn.Dropout(head_drop), nn.Linear(2 * proj, proj), nn.GELU(),
                                  nn.Dropout(head_drop), nn.Linear(proj, num_classes))

    def forward(self, x, features=False):
        m = self.cnn
        c = m.bn1(m.conv_stem(x))
        for blk in m.blocks:
            c = blk(c)
        c = m.bn2(m.conv_head(c)).mean((2, 3))
        t = self.vit.forward_features(x)
        v = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        v = self.ln_v(v)                              # DINOv2 features (CLS + mean patch token)
        logits = self.fuse(torch.cat([self.pc(self.ln_c(c)), self.pv(v)], 1))
        return (logits, v) if features else logits


def load_teacher(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg, classes = ck["cfg"], ck["class_names"]
    teacher = TeacherNet(len(classes), cfg["IMG"], cfg["VIT"])
    teacher.load_state_dict(ck["model_state_dict"])   # strict: fails loudly if anything differs
    teacher.to(device).eval().requires_grad_(False)
    return teacher, classes


class Student(nn.Module):
    """A timm TinyViT with MixStyle after its first two stages during training."""
    def __init__(self, name, num_classes, pretrained, drop_path=0.0, mix_p=0.5, mix_alpha=0.1):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_path_rate=drop_path)
        self.mixstyle = MixStyle(mix_p, mix_alpha)

    def forward(self, x, features=False):
        m = self.net
        x = m.patch_embed(x)
        for i, stage in enumerate(m.stages):
            x = stage(x)
            if i < 2 and x.dim() == 4:
                x = self.mixstyle(x)
        logits = m.forward_head(x)
        if not features:
            return logits
        return logits, m.forward_head(x, pre_logits=True)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
