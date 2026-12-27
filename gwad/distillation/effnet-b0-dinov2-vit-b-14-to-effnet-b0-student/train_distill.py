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
ap.add_argument("--alpha", type=float, required=True)     # 0 = no teacher
args = ap.parse_args()

CFG = json.load(open(os.environ["DISTILL_CFG"]))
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
    """A new class-balanced random subset every epoch, divided between the GPUs."""
    def __init__(self, labels):
        labels = np.array(labels)
        self.by_class = [np.where(labels == c)[0] for c in range(NC)]
        self.take = [min(CFG["PER_CLASS_PER_EPOCH"], len(x)) for x in self.by_class]
        bs = CFG["BATCH_PER_GPU"]
        self.n_rank = sum(self.take) // (world * bs) * bs
        self.epoch = 0

    def __len__(self):
        return self.n_rank

    def __iter__(self):
        rs = np.random.RandomState(CFG["SEED"] + self.epoch)
        idx = np.concatenate([rs.choice(x, k, replace=False) for x, k in zip(self.by_class, self.take)])
        rs.shuffle(idx)
        return iter(idx[:self.n_rank * world][rank::world].tolist())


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
    return common.Student(CFG["STUDENT"], NC, CFG["PRETRAINED"], CFG["DROP_RATE"], CFG["DROP_PATH"],
                          CFG["MIXSTYLE_P"], CFG["MIXSTYLE_ALPHA"])


if rank == 0:
    student = build()                                # rank 0 downloads the weights first
if world > 1:
    dist.barrier()
if rank != 0:
    student = build()
student.to(device)
ema = copy.deepcopy(student).eval().requires_grad_(False)

teacher = None
if args.alpha > 0:
    teacher, t_classes = common.load_teacher(CFG["TEACHER_CKPT"], device)
    assert t_classes == CLASSES, "Teacher class order differs from the cached labels."

torch.manual_seed(CFG["SEED"] + 1000 * rank)
model = DDP(student, device_ids=[local] if cuda else None) if world > 1 else student

decay = [p for p in student.parameters() if p.ndim > 1]
no_decay = [p for p in student.parameters() if p.ndim <= 1]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=CFG["WD"]),
                         dict(params=no_decay, weight_decay=0.0)], lr=CFG["LR"])
scaler = torch.amp.GradScaler("cuda", enabled=cuda)
mixup = Mixup(mixup_alpha=CFG["MIXUP"], cutmix_alpha=CFG["CUTMIX"], prob=CFG["MIX_PROB"], switch_prob=0.5,
              mode="batch", label_smoothing=CFG["LABEL_SMOOTH"], num_classes=NC)

sampler = BalancedSampler(SPLITS["train"]["labels"])
loader = DataLoader(CacheDS("train"), batch_size=CFG["BATCH_PER_GPU"], sampler=sampler, num_workers=CFG["WORKERS"],
                    pin_memory=cuda, drop_last=True, persistent_workers=CFG["WORKERS"] > 0)
steps = len(loader)
assert steps > 0, "Not enough images for one batch."
total, warm = CFG["EPOCHS"] * steps, int(CFG["WARMUP_EPOCHS"] * steps)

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
log(f"[{args.name}] {CFG['STUDENT']} | {common.count_params(student) / 1e6:.2f}M params | alpha={args.alpha} "
    f"T={CFG['TEMPERATURE']} | {steps} steps/epoch | {world} process(es) x {CFG['BATCH_PER_GPU']} images")

for epoch in range(1, CFG["EPOCHS"] + 1):
    sampler.epoch = epoch
    model.train()
    t0 = time.time()
    sums = torch.zeros(2, device=device)
    for x, y in loader:
        lr = (CFG["LR"] * (step + 1) / max(1, warm) if step < warm else
              CFG["MIN_LR"] + 0.5 * (CFG["LR"] - CFG["MIN_LR"]) * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = augment(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)
        x, soft_y = mixup(x, y)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
            logits = model(x)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(x)
        logits = logits.float()
        label_loss = -(soft_y * F.log_softmax(logits, 1)).sum(1).mean()
        kd_loss = logits.new_zeros(())
        if teacher is not None:
            T = CFG["TEMPERATURE"]
            kd_loss = F.kl_div(F.log_softmax(logits / T, 1), F.log_softmax(t_logits.float() / T, 1),
                               reduction="batchmean", log_target=True) * T * T
        loss = (1 - args.alpha) * label_loss + args.alpha * kd_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        with torch.no_grad():
            d = min(CFG["EMA_DECAY"], (1 + step) / (10 + step))
            for e, p in zip(ema.parameters(), student.parameters()):
                e.mul_(d).add_(p, alpha=1 - d)
            for e, b in zip(ema.buffers(), student.buffers()):
                e.copy_(b)
        sums += torch.stack([label_loss.detach(), kd_loss.detach()])

    if rank == 0:
        label_avg, kd_avg = (sums / steps).tolist()
        row = dict(epoch=epoch, label_loss=label_avg, kd_loss=kd_avg,
                   val_acc=float((common.predict(ema, x_val, CFG["IMG"], device).argmax(1) == val_y[val_ids]).mean()),
                   test_acc=float((common.predict(ema, x_test, CFG["IMG"], device).argmax(1) == test_y).mean()),
                   minutes=(time.time() - t0) / 60)
        history.append(row)
        log(f"epoch {epoch:2d}/{CFG['EPOCHS']} | label {label_avg:.3f} | kd {kd_avg:.3f} | val {row['val_acc']:.4f} | "
            f"PlantDoc {row['test_acc']:.4f} | {row['minutes']:.1f} min")
        json.dump(history, open(os.path.join(out_dir, "history.json"), "w"), indent=1)
        torch.save(dict(model_state_dict=ema.net.state_dict(), class_names=CLASSES, timm_name=CFG["STUDENT"],
                        img_size=CFG["IMG"], mean=common.MEAN, std=common.STD, epoch=epoch, alpha=args.alpha, cfg=CFG),
                   os.path.join(out_dir, "student.pth"))
    if world > 1:
        dist.barrier()

log(f"[{args.name}] finished in {(time.time() - t_start) / 60:.1f} min -> {out_dir}/student.pth")
if world > 1:
    dist.destroy_process_group()
