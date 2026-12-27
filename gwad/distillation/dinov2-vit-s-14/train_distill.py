import argparse, copy, json, math, os, time
import numpy as np
import torch, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from timm.data import Mixup

import common

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
args = ap.parse_args()

CFG = json.load(open(os.environ["DISTILL_CFG"]))
ALPHA, BETA = CFG["RUNS"][args.name]
META = json.load(open(os.path.join(CFG["CACHE_DIR"], "index.json")))
CLASSES, SPLITS = META["classes"], META["splits"]
NC = len(CLASSES)

rank = int(os.environ.get("RANK", 0))
world = int(os.environ.get("WORLD_SIZE", 1))
local = int(os.environ.get("LOCAL_RANK", 0))
if torch.cuda.is_available():
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device("cpu")
cuda = device.type == "cuda"
if world > 1:
    dist.init_process_group("nccl" if cuda else "gloo")


def log(*a):
    if rank == 0:
        print(*a, flush=True)


class CacheDS(Dataset):
    def __init__(self, split):
        self.n, self.labels = SPLITS[split]["n"], SPLITS[split]["labels"]
        self.split, self.arr = split, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = common.cache_array(CFG["CACHE_DIR"], self.split, self.n)
        return torch.from_numpy(np.array(self.arr[i])), self.labels[i]


class BalancedSampler(Sampler):
    """A new class-balanced random subset every epoch, divided between the GPUs.
    Labeled field images (if any) follow the lab images in the dataset and fill FIELD_FRAC of each class."""
    def __init__(self, lab, field):
        lab, field, n_lab = np.array(lab), np.array(field, dtype=int), len(lab)
        self.lab = [np.where(lab == c)[0] for c in range(NC)]
        self.field = [n_lab + np.where(field == c)[0] for c in range(NC)]
        per = CFG["PER_CLASS_PER_EPOCH"]
        self.k_field = [min(int(per * CFG["FIELD_FRAC"]), 3 * len(f)) for f in self.field]   # each photo at most 3 times
        self.k_lab = [min(per - k, len(x)) for k, x in zip(self.k_field, self.lab)]
        bs = CFG["BATCH_PER_GPU"]
        self.n_rank = (sum(self.k_lab) + sum(self.k_field)) // (world * bs) * bs
        self.epoch = 0

    def __len__(self):
        return self.n_rank

    def __iter__(self):
        rs = np.random.RandomState(CFG["SEED"] + self.epoch)
        parts = []
        for x, f, kl, kf in zip(self.lab, self.field, self.k_lab, self.k_field):
            parts.append(rs.choice(x, kl, replace=False))
            if kf:
                parts.append(rs.choice(f, kf, replace=kf > len(f)))
        idx = np.concatenate(parts)
        rs.shuffle(idx)
        return iter(idx[:self.n_rank * world][rank::world].tolist())


class Projected(torch.nn.Module):
    """Student plus a small layer that maps its features to the teacher's feature size (training only)."""
    def __init__(self, student, t_dim):
        super().__init__()
        self.student = student
        self.proj = torch.nn.Linear(student.feat_dim, t_dim) if t_dim else None

    def forward(self, x):
        if self.proj is None:
            return self.student(x), None
        logits, f = self.student(x, features=True)
        return logits, self.proj(f)


MEAN = torch.tensor(common.MEAN, device=device).view(1, 3, 1, 1)
STD = torch.tensor(common.STD, device=device).view(1, 3, 1, 1)


def augment(x_u8):
    """Same GPU augmentation as the teacher notebook."""
    x = x_u8.permute(0, 3, 1, 2).float().div_(255)
    B, img = x.size(0), CFG["IMG"]
    rand = lambda lo, hi, *shape: torch.empty(*(shape or (B,)), device=device).uniform_(lo, hi)
    area = rand(0.35, 1.0)
    ar = torch.exp(rand(math.log(3 / 4), math.log(4 / 3)))
    sx, sy = torch.sqrt(area * ar).clamp(max=1.0), torch.sqrt(area / ar).clamp(max=1.0)
    ang = rand(-25, 25) * math.pi / 180 * (torch.rand(B, device=device) < 0.7)
    flip = (torch.rand(B, device=device) < 0.5).float() * 2 - 1
    tx, ty = rand(-1, 1) * (1 - sx), rand(-1, 1) * (1 - sy)
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([c * sx * flip, -s * sy, tx], 1),
                         torch.stack([s * sx * flip, c * sy, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, img, img), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = x * rand(0.7, 1.3, B, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * rand(0.7, 1.3, B, 1, 1, 1) + m
    g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - g) * rand(0.6, 1.4, B, 1, 1, 1) + g
    x = x * rand(0.92, 1.08, B, 3, 1, 1)
    x = x + torch.randn_like(x) * 0.02 * (torch.rand(B, 1, 1, 1, device=device) < 0.25)
    return (x.clamp_(0, 1) - MEAN) / STD


torch.manual_seed(CFG["SEED"])                       # both students start from the same weights


def build():
    return common.Student(CFG["STUDENT"], NC, CFG["IMG"], CFG["PRETRAINED"], CFG["DROP_PATH"])


if rank == 0:
    student = build()                                # rank 0 downloads the weights first
if world > 1:
    dist.barrier()
if rank != 0:
    student = build()
student.to(device)
ema = copy.deepcopy(student).eval().requires_grad_(False)

teacher, t_dim = None, 0
if ALPHA > 0 or BETA > 0:
    teacher, t_classes = common.load_teacher(CFG["TEACHER_CKPT"], device)
    assert t_classes == CLASSES, "Teacher class order differs from the cached labels."
    if BETA > 0:
        t_dim = 2 * teacher.vit.embed_dim

wrapped = Projected(student, t_dim).to(device)
torch.manual_seed(CFG["SEED"] + 1000 * rank)
model = DDP(wrapped, device_ids=[local] if cuda else None) if world > 1 else wrapped

# Layer-wise learning rates: the head gets the most, early ViT blocks the least.
depth = len(student.net.blocks)


def peak_lr(name):
    if not name.startswith("student.net."):
        return CFG["HEAD_LR"]                                   # classifier and feature projector
    name = name[len("student.net."):]
    if name.startswith(("cls_token", "pos_embed", "reg_token", "patch_embed")):
        layer = 0
    elif name.startswith("blocks."):
        layer = int(name.split(".")[1]) + 1
    else:
        layer = depth + 1                                       # final norm
    return CFG["LR"] * CFG["LAYER_DECAY"] ** (depth + 1 - layer)


groups = {}
for n, p in wrapped.named_parameters():
    wd = 0.0 if p.ndim <= 1 or n.endswith(("cls_token", "pos_embed", "reg_token")) else CFG["WD"]
    groups.setdefault((peak_lr(n), wd), []).append(p)
opt = torch.optim.AdamW([dict(params=ps, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), ps in groups.items()])
scaler = torch.amp.GradScaler("cuda", enabled=cuda)
mixup = Mixup(mixup_alpha=CFG["MIXUP"], cutmix_alpha=CFG["CUTMIX"], prob=CFG["MIX_PROB"], switch_prob=0.5,
              mode="batch", label_smoothing=CFG["LABEL_SMOOTH"], num_classes=NC)

field_labels = SPLITS["field"]["labels"] if "field" in SPLITS else []
train_set = CacheDS("train")
if field_labels:
    train_set = torch.utils.data.ConcatDataset([train_set, CacheDS("field")])
sampler = BalancedSampler(SPLITS["train"]["labels"], field_labels)
loader = DataLoader(train_set, batch_size=CFG["BATCH_PER_GPU"], sampler=sampler, num_workers=CFG["WORKERS"],
                    pin_memory=cuda, drop_last=True, persistent_workers=CFG["WORKERS"] > 0)
steps = len(loader)
assert steps > 0, "Not enough images for one batch."
total, warm = CFG["EPOCHS"] * steps, int(CFG["WARMUP_EPOCHS"] * steps)

# Unlabeled field photos: only useful when there is a teacher to copy.
extra = None
if "unlabeled" in SPLITS and teacher is not None:
    unlab_set = CacheDS("unlabeled")
    k = CFG["UNLABELED_PER_BATCH"]
    draw = torch.utils.data.RandomSampler(unlab_set, replacement=True, num_samples=steps * k,
                                          generator=torch.Generator().manual_seed(CFG["SEED"] + rank))
    extra = DataLoader(unlab_set, batch_size=k, sampler=draw, num_workers=CFG["WORKERS"], pin_memory=cuda)

# Small subsets used only to watch progress. No model or epoch is selected with them.
val_y = np.array(SPLITS["val"]["labels"])
rs = np.random.RandomState(1)
val_ids = np.sort(np.concatenate([rs.choice(np.where(val_y == c)[0],
                  min(CFG["MONITOR_VAL_PER_CLASS"], int((val_y == c).sum())), replace=False) for c in range(NC)]))
if rank == 0:
    x_val = common.cache_array(CFG["CACHE_DIR"], "val", SPLITS["val"]["n"])[val_ids]
    x_test = common.cache_array(CFG["CACHE_DIR"], "test", SPLITS["test"]["n"])
    test_y = np.array(SPLITS["test"]["labels"])

out_dir = os.path.join(CFG["WORK_DIR"], args.name)
if rank == 0:
    os.makedirs(out_dir, exist_ok=True)
history, step, t_start = [], 0, time.time()
log(f"[{args.name}] {CFG['STUDENT']} | {common.count_params(student) / 1e6:.2f}M params | alpha={ALPHA} beta={BETA} "
    f"T={CFG['TEMPERATURE']} | {steps} steps/epoch | {world} process(es) x {CFG['BATCH_PER_GPU']} images")

for epoch in range(1, CFG["EPOCHS"] + 1):
    sampler.epoch = epoch
    model.train()
    t0 = time.time()
    sums = torch.zeros(3, device=device)
    extra_iter = iter(extra) if extra is not None else None
    for x, y in loader:
        for g in opt.param_groups:
            g["lr"] = (g["peak"] * (step + 1) / max(1, warm) if step < warm else
                       CFG["MIN_LR"] + 0.5 * (g["peak"] - CFG["MIN_LR"]) *
                       (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
        x, y = augment(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)
        x, soft_y = mixup(x, y)
        n_lab = x.size(0)
        if extra_iter is not None:
            x = torch.cat([x, augment(next(extra_iter)[0].to(device, non_blocking=True))])
        with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
            logits, s_feat = model(x)
            if teacher is not None:
                with torch.no_grad():
                    t_logits, t_feat = teacher(x, features=True)
        logits = logits.float()
        label_loss = -(soft_y * F.log_softmax(logits[:n_lab], 1)).sum(1).mean()   # labeled images only
        kd_loss = logits.new_zeros(())
        feat_loss = logits.new_zeros(())
        if ALPHA > 0:
            T = CFG["TEMPERATURE"]
            kd_loss = F.kl_div(F.log_softmax(logits / T, 1), F.log_softmax(t_logits.float() / T, 1),
                               reduction="batchmean", log_target=True) * T * T
        if BETA > 0:
            feat_loss = 1 - F.cosine_similarity(s_feat.float(), t_feat.float(), dim=1).mean()
        loss = (1 - ALPHA) * label_loss + ALPHA * kd_loss + BETA * feat_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        with torch.no_grad():
            d = min(CFG["EMA_DECAY"], (1 + step) / (10 + step))
            for e, p in zip(ema.parameters(), student.parameters()):
                e.mul_(d).add_(p, alpha=1 - d)
            for e, b in zip(ema.buffers(), student.buffers()):
                e.copy_(b)
        sums += torch.stack([label_loss.detach(), kd_loss.detach(), feat_loss.detach()])

    if rank == 0:
        label_avg, kd_avg, feat_avg = (sums / steps).tolist()
        row = dict(epoch=epoch, label_loss=label_avg, kd_loss=kd_avg, feat_loss=feat_avg,
                   val_acc=float((common.predict(ema, x_val, CFG["IMG"], device).argmax(1) == val_y[val_ids]).mean()),
                   test_acc=float((common.predict(ema, x_test, CFG["IMG"], device).argmax(1) == test_y).mean()),
                   minutes=(time.time() - t0) / 60)
        history.append(row)
        log(f"epoch {epoch:2d}/{CFG['EPOCHS']} | label {label_avg:.3f} | kd {kd_avg:.3f} | feat {feat_avg:.3f} | val {row['val_acc']:.4f} | "
            f"PlantDoc {row['test_acc']:.4f} | {row['minutes']:.1f} min")
        json.dump(history, open(os.path.join(out_dir, "history.json"), "w"), indent=1)
        torch.save(dict(model_state_dict=ema.state_dict(), class_names=CLASSES, timm_name=CFG["STUDENT"],
                        img_size=CFG["IMG"], mean=common.MEAN, std=common.STD, epoch=epoch, alpha=ALPHA, beta=BETA, cfg=CFG),
                   os.path.join(out_dir, "student.pth"))
    if world > 1:
        dist.barrier()

log(f"[{args.name}] finished in {(time.time() - t_start) / 60:.1f} min -> {out_dir}/student.pth")
if world > 1:
    dist.destroy_process_group()
