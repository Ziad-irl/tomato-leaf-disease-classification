#!/usr/bin/env python
"""
Paper-faithful ViT + Mixture-of-Experts for plant-disease classification
(Salman, Muhammad & Han, 2025, Front. Plant Sci. 16:1522985) -- DDP version for Kaggle 2x T4.

Launch:   torchrun --standalone --nproc_per_node=2 train_ddp.py --config config.json
The module is also importable (the notebook imports build_model / helpers for analysis).
"""
import os, sys, json, time, math, argparse, random, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
class Expert(nn.Module):
    """Paper 3.1.3.1: two fully-connected layers (W1, W2) with dropout in between; output = softmax."""

    def __init__(self, d_in, d_hidden, n_cls, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, n_cls)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))  # logits z_k


class Gate(nn.Module):
    """Paper 3.1.3.2: neural network g(.) over the normalised features -> one weight per expert."""

    def __init__(self, d_in, n_experts, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_in // 2)
        self.fc2 = nn.Linear(d_in // 2, n_experts)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class PaperViTMoE(nn.Module):
    """
    ViT encoder -> LayerNorm -> (train-time) Gaussian noise -> {gate, N experts}
    -> top-K experts, renormalised gate weights -> p_final = sum_k w_k * softmax(z_k)   (paper Eq. in 3.2.1)
    The head runs in fp32 even under AMP.
    """

    def __init__(self, backbone, n_cls, n_experts, top_k, expert_hidden, dropout, noise_std,
                 orth_normalize=True, compute_orth=True):
        super().__init__()
        self.vit = backbone
        d = backbone.config.hidden_size
        self.norm = nn.LayerNorm(d)
        self.gate = Gate(d, n_experts, dropout)
        self.experts = nn.ModuleList([Expert(d, expert_hidden, n_cls, dropout) for _ in range(n_experts)])
        self.n_cls, self.n_experts, self.top_k = n_cls, n_experts, top_k
        self.noise_std = noise_std
        self.orth_normalize = orth_normalize
        self.compute_orth = compute_orth

    def orthogonal_loss(self):
        """Paper: L_orth = sum_{i<j} || W_i W_j^T ||_F  (W = first-layer weight of each expert).
        With orth_normalize=True rows are L2-normalised and the sum is divided by the hidden width
        (same scaling as the MambaVision spec) -- the literal un-normalised form is dominated by weight
        magnitude and simply shrinks the weights."""
        Ws = [e.fc1.weight.float() for e in self.experts]
        if self.orth_normalize:
            Ws = [F.normalize(w, dim=1) for w in Ws]
        total = Ws[0].new_zeros(())
        for i in range(len(Ws)):
            for j in range(i + 1, len(Ws)):
                total = total + torch.linalg.matrix_norm(Ws[i] @ Ws[j].t(), ord="fro")
        if self.orth_normalize:
            total = total / Ws[0].shape[0]
        return total

    def forward(self, x):
        feats = self.vit(pixel_values=x).last_hidden_state[:, 0]  # CLS token of the final layer
        dev_type = "cuda" if feats.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            h = self.norm(feats.float())
            if self.training and self.noise_std > 0:
                h = h + self.noise_std * torch.randn_like(h)
            gate_logits = self.gate(h)
            gate_probs = F.softmax(gate_logits, dim=-1)
            topv, topi = gate_probs.topk(self.top_k, dim=-1)
            w = topv / topv.sum(-1, keepdim=True)
            logits_e = torch.stack([e(h) for e in self.experts], dim=1)  # B,E,C
            probs_e = F.softmax(logits_e, dim=-1)
            sel = torch.gather(probs_e, 1, topi.unsqueeze(-1).expand(-1, -1, self.n_cls))  # B,K,C
            p_final = (w.unsqueeze(-1) * sel).sum(1)
            out = dict(p=p_final, gate_logits=gate_logits, gate_probs=gate_probs, topi=topi, probs_e=probs_e)
            if self.training and self.compute_orth:
                out["orth"] = self.orthogonal_loss()
        return out


def build_backbone(cfg, pretrained=True, attn="sdpa"):
    from transformers import ViTModel, ViTConfig
    if cfg.get("SMOKE"):
        conf = ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                         image_size=cfg["IMG_SIZE"], patch_size=32)
        return ViTModel(conf, add_pooling_layer=False)
    if pretrained:
        try:
            return ViTModel.from_pretrained(cfg["BACKBONE"], add_pooling_layer=False, attn_implementation=attn)
        except Exception as e:  # older transformers / unsupported kwarg
            print(f"[warn] from_pretrained with attn_implementation={attn} failed ({e}); retrying default", flush=True)
            return ViTModel.from_pretrained(cfg["BACKBONE"], add_pooling_layer=False)
    conf = ViTConfig.from_json_file(os.path.join(cfg["OUT_DIR"], "vit_config.json"))
    try:
        conf._attn_implementation = attn
    except Exception:
        pass
    return ViTModel(conf, add_pooling_layer=False)


def build_model(cfg, pretrained=True, attn="sdpa"):
    bb = build_backbone(cfg, pretrained=pretrained, attn=attn)
    return PaperViTMoE(
        bb, n_cls=len(cfg["CLASSES"]), n_experts=cfg["NUM_EXPERTS"], top_k=cfg["TOP_K"],
        expert_hidden=cfg["EXPERT_HIDDEN"], dropout=cfg["DROPOUT"], noise_std=cfg["NOISE_STD"],
        orth_normalize=cfg["ORTH_NORMALIZE"], compute_orth=cfg["LAMBDA_ORTH"] > 0)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    per_expert = sum(p.numel() for p in model.experts[0].parameters())
    active = total - per_expert * (model.n_experts - model.top_k)
    return dict(total=total, trainable=trainable, active=active, per_expert=per_expert)


# ----------------------------------------------------------------------------------------
# Loss (paper 3.2):  L = L_class + L_gating + l_ent*L_entropy + l_orth*L_orthogonal + l_use*L_usage
# ----------------------------------------------------------------------------------------
def compute_loss(out, y, cfg):
    E = out["gate_probs"].shape[1]
    p = out["p"].clamp_min(1e-8)
    l_cls = F.nll_loss(p.log(), y)  # cross-entropy on the aggregated probability

    with torch.no_grad():  # "true gate target": the expert that is currently best on the true class
        pe_true = out["probs_e"][torch.arange(len(y), device=y.device), :, y]
        tgt = pe_true.argmax(1)
    l_gate = F.cross_entropy(out["gate_logits"], tgt)

    g = out["gate_probs"]
    H = -(g * (g + 1e-8).log()).sum(1).mean()
    if cfg["ENTROPY_MODE"] == "maximize":      # stated intent: penalise LOW entropy (KL to uniform)
        l_ent = math.log(E) - H
    else:                                      # literal formula printed in the paper (minimises entropy!)
        l_ent = H
    l_use = ((g.mean(0) - 1.0 / E) ** 2).sum()
    l_orth = out.get("orth", torch.zeros((), device=p.device))

    total = (l_cls + cfg["GATE_LOSS_WEIGHT"] * l_gate + cfg["LAMBDA_ENT"] * l_ent
             + cfg["LAMBDA_ORTH"] * l_orth + cfg["LAMBDA_USE"] * l_use)
    parts = torch.stack([total.detach(), l_cls.detach(), l_gate.detach(), l_ent.detach(),
                         l_use.detach(), l_orth.detach()])
    return total, parts


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
class ImgDS(Dataset):
    def __init__(self, paths, labels, tfm, size):
        self.paths, self.labels, self.tfm, self.size = list(paths), np.asarray(labels), tfm, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i])
            img.draft("RGB", (self.size * 2, self.size * 2))  # faster JPEG decode when much larger
            img = img.convert("RGB")
        except Exception as e:
            print(f"[warn] unreadable image {self.paths[i]}: {e}", flush=True)
            img = Image.new("RGB", (self.size, self.size))
        return self.tfm(img), int(self.labels[i]), i


def make_transforms(cfg, mean, std):
    from torchvision import transforms as T
    s = cfg["IMG_SIZE"]
    train = [T.Resize((s, s))]
    if cfg.get("AUG_HFLIP", True):
        train.append(T.RandomHorizontalFlip())
    if cfg.get("AUG_VFLIP", False):
        train.append(T.RandomVerticalFlip())
    train += [T.ToTensor(), T.Normalize(mean, std)]
    test = [T.Resize((s, s)), T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(train), T.Compose(test)


def get_mean_std(cfg):
    if cfg.get("SMOKE"):
        return [0.5] * 3, [0.5] * 3
    try:
        from transformers import AutoImageProcessor
        pr = AutoImageProcessor.from_pretrained(cfg["BACKBONE"])
        return list(pr.image_mean), list(pr.image_std)
    except Exception as e:
        print(f"[warn] could not read image processor ({e}); using 0.5/0.5", flush=True)
        return [0.5] * 3, [0.5] * 3


# ----------------------------------------------------------------------------------------
# Distributed helpers
# ----------------------------------------------------------------------------------------
def setup_dist(cfg):
    smoke = cfg.get("SMOKE", False)
    if "RANK" in os.environ:
        backend = "gloo" if (smoke or not torch.cuda.is_available()) else "nccl"
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=90))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    if torch.cuda.is_available() and not smoke:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    return rank, world, local, device


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def gather_objects(obj, world):
    if world == 1:
        return [obj]
    res = [None] * world
    dist.all_gather_object(res, obj)
    return res


@torch.no_grad()
def predict(raw_model, ds, cfg, device, rank, world, amp):
    """Each rank scores a contiguous shard (no padding); shards are concatenated in rank order,
    which reproduces the original dataset order."""
    idx = np.array_split(np.arange(len(ds)), world)[rank].tolist()
    dl = DataLoader(Subset(ds, idx), batch_size=cfg["EVAL_BATCH"], shuffle=False,
                    num_workers=cfg["NUM_WORKERS"], pin_memory=device.type == "cuda")
    was_training = raw_model.training
    raw_model.eval()
    logp, labs, gp, ti = [], [], [], []
    for x, y, _ in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = raw_model(x.to(device, non_blocking=True))
        logp.append(out["p"].clamp_min(1e-8).log().float().cpu().numpy())
        gp.append(out["gate_probs"].float().cpu().numpy())
        ti.append(out["topi"].cpu().numpy())
        labs.append(y.numpy())
    raw_model.train(was_training)
    local = dict(logp=np.concatenate(logp), labels=np.concatenate(labs),
                 gate_probs=np.concatenate(gp), topk_idx=np.concatenate(ti))
    parts = gather_objects(local, world)
    return {k: np.concatenate([p[k] for p in parts]) for k in local}


def quick_metrics(res):
    from sklearn.metrics import f1_score
    pred = res["logp"].argmax(1)
    y = res["labels"]
    p = np.exp(res["logp"])
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y] / p.sum(1), 1e-8, 1)).mean())
    return dict(acc=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                nll=nll)


def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    rank, world, local, device = setup_dist(cfg)
    smoke = cfg.get("SMOKE", False)
    amp = bool(cfg["AMP"]) and device.type == "cuda"

    seed = cfg["SEED"]
    random.seed(seed + rank); np.random.seed(seed + rank)
    torch.manual_seed(seed + rank); torch.cuda.manual_seed_all(seed + rank)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(cfg["OUT_DIR"]); out_dir.mkdir(parents=True, exist_ok=True)
    classes = cfg["CLASSES"]; cidx = {c: i for i, c in enumerate(classes)}
    E, K = cfg["NUM_EXPERTS"], cfg["TOP_K"]

    man = pd.read_csv(cfg["MANIFEST"])
    pdoc = pd.read_csv(cfg["PLANTDOC_CSV"])
    mean, std = get_mean_std(cfg)
    tf_train, tf_test = make_transforms(cfg, mean, std)

    def mk(df, tf):
        return ImgDS(df["path"].tolist(), df["label"].map(cidx).values, tf, cfg["IMG_SIZE"])

    ds_train = mk(man[man.split == "train"], tf_train)
    ds_val = mk(man[man.split == "val"], tf_test)
    ds_test = mk(man[man.split == "test"], tf_test)
    ds_pdoc = mk(pdoc, tf_test)
    log(rank, f"world={world} device={device} | train={len(ds_train)} val={len(ds_val)} "
              f"test={len(ds_test)} plantdoc={len(ds_pdoc)}")

    # ---- model (rank 0 first so the HF download/cache happens once)
    if rank != 0:
        barrier()
    model = build_model(cfg, pretrained=True)
    if rank == 0:
        model.vit.config.to_json_file(str(out_dir / "vit_config.json"))
        barrier() if world > 1 else None
    if cfg["FREEZE_EMBEDDINGS"]:
        for p_ in model.vit.embeddings.parameters():
            p_.requires_grad = False
    model.to(device)
    pc = count_params(model)
    log(rank, f"params total={pc['total']:,} trainable={pc['trainable']:,} active/forward={pc['active']:,}")

    train_model = DDP(model, device_ids=[local] if device.type == "cuda" else None,
                      find_unused_parameters=cfg["FIND_UNUSED"], gradient_as_bucket_view=True) if world > 1 else model
    raw = model

    bb_params = [p_ for p_ in raw.vit.parameters() if p_.requires_grad] + list(raw.norm.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": cfg["LR_BACKBONE"]},
        {"params": list(raw.experts.parameters()), "lr": cfg["LR_EXPERT"]},
        {"params": list(raw.gate.parameters()), "lr": cfg["LR_GATE"]},
    ], weight_decay=cfg["WEIGHT_DECAY"])

    if world > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(ds_train, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=True)
    else:
        sampler = torch.utils.data.RandomSampler(ds_train)
    nw = cfg["NUM_WORKERS"]
    train_loader = DataLoader(ds_train, batch_size=cfg["BATCH_PER_GPU"], sampler=sampler, num_workers=nw,
                              pin_memory=device.type == "cuda", drop_last=True, persistent_workers=nw > 0,
                              prefetch_factor=4 if nw > 0 else None)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["EPOCHS"]
    warm = max(1, int(cfg["WARMUP_FRAC"] * total_steps))

    def lr_mult(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    history, best_acc, best_epoch, start_epoch, bad = [], -1.0, 0, 0, 0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if cfg["RESUME"] and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); history = ck["history"]; best_acc = ck["best_acc"]
        best_epoch = ck["best_epoch"]; start_epoch = ck["epoch"] + 1; bad = ck.get("bad", 0)
        log(rank, f"resumed from epoch {start_epoch}")

    log(rank, f"steps/epoch={steps_per_epoch} total_steps={total_steps} effective batch={cfg['BATCH_PER_GPU'] * world}")
    t_train0 = time.time()
    for epoch in range(start_epoch, cfg["EPOCHS"]):
        if world > 1:
            sampler.set_epoch(epoch)
        train_model.train()
        stat = torch.zeros(8, device=device)          # loss, cls, gate, ent, use, orth, correct, n
        gsum = torch.zeros(E, device=device)
        tkc = torch.zeros(E, device=device)
        t0 = time.time()
        for it, (x, y, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = train_model(x)
            loss, parts = compute_loss(out, y, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if cfg["GRAD_CLIP"] > 0:
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), cfg["GRAD_CLIP"])
            scaler.step(opt); scaler.update(); sched.step()

            bs = y.numel()
            stat[:6] += parts * bs
            stat[6] += (out["p"].argmax(1) == y).sum()
            stat[7] += bs
            gsum += out["gate_probs"].detach().sum(0)
            tkc += torch.bincount(out["topi"].reshape(-1), minlength=E).float()
            if rank == 0 and it % cfg["LOG_EVERY"] == 0:
                el = time.time() - t0
                ips = (it + 1) * bs * world / max(el, 1e-6)
                eta = (steps_per_epoch - it - 1) * el / (it + 1)
                print(f"  ep {epoch + 1}/{cfg['EPOCHS']} it {it}/{steps_per_epoch} loss {parts[0].item():.4f} "
                      f"{ips:.0f} img/s (all GPUs) eta {eta / 60:.1f} min", flush=True)

        if world > 1:
            for t_ in (stat, gsum, tkc):
                dist.all_reduce(t_)
        n = stat[7].item()
        tr = dict(loss=stat[0].item() / n, cls=stat[1].item() / n, gate=stat[2].item() / n,
                  ent=stat[3].item() / n, use=stat[4].item() / n, orth=stat[5].item() / n,
                  acc=stat[6].item() / n)
        gate_mean = (gsum / n).cpu().numpy().tolist()
        topk_share = (tkc / tkc.sum()).cpu().numpy().tolist()
        train_time = time.time() - t0

        t1 = time.time()
        val_res = predict(raw, ds_val, cfg, device, rank, world, amp)
        vm = quick_metrics(val_res)
        rec = dict(epoch=epoch + 1, train=tr, val=vm, gate_mean_train=gate_mean, topk_share_train=topk_share,
                   gate_mean_val=val_res["gate_probs"].mean(0).tolist(),
                   lr=[g["lr"] for g in opt.param_groups], train_sec=train_time, val_sec=time.time() - t1)
        history.append(rec)
        improved = vm["acc"] > best_acc
        flag = [improved]
        if world > 1:
            dist.broadcast_object_list(flag, src=0)
        improved = flag[0]
        if improved:
            best_acc, best_epoch, bad = vm["acc"], epoch + 1, 0
        else:
            bad += 1
        if rank == 0:
            print(f"[epoch {epoch + 1}] train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | val acc {vm['acc']:.4f} "
                  f"F1 {vm['macro_f1']:.4f} nll {vm['nll']:.4f} | gate(train) {np.round(gate_mean, 3).tolist()} "
                  f"| {train_time / 60:.1f}+{rec['val_sec'] / 60:.1f} min" + ("  *best*" if improved else ""), flush=True)
            if improved:
                torch.save(raw.state_dict(), best_path)
            torch.save(dict(model=raw.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), history=history, best_acc=best_acc,
                            best_epoch=best_epoch, epoch=epoch, bad=bad), last_path)
            json.dump(history, open(out_dir / "history.json", "w"))
        stop = [cfg["PATIENCE"] > 0 and bad >= cfg["PATIENCE"]]
        if world > 1:
            dist.broadcast_object_list(stop, src=0)
        if stop[0]:
            log(rank, f"early stopping (no val-acc improvement for {cfg['PATIENCE']} epochs)")
            break
        barrier()

    total_train_time = time.time() - t_train0
    barrier()

    # ---- final evaluation with the best checkpoint
    raw.load_state_dict(torch.load(best_path, map_location=device))
    log(rank, f"loaded best checkpoint (epoch {best_epoch}, val acc {best_acc:.4f}); evaluating ...")
    results = {}
    for name, ds in [("val", ds_val), ("test", ds_test), ("plantdoc", ds_pdoc)]:
        res = predict(raw, ds, cfg, device, rank, world, amp)
        results[name] = quick_metrics(res)
        if rank == 0:
            paths = {"val": man[man.split == "val"].path, "test": man[man.split == "test"].path,
                     "plantdoc": pdoc.path}[name].values
            np.savez_compressed(out_dir / f"preds_{name}.npz", paths=np.asarray(paths, dtype=object), **res)
            print(f"  {name}: acc {results[name]['acc']:.4f}  macroF1 {results[name]['macro_f1']:.4f}", flush=True)

    if rank == 0:
        torch.save({k: v.cpu() for k, v in raw.state_dict().items()}, out_dir / "final_weights.pth")
        meta = dict(config=cfg, params=pc, best_epoch=best_epoch, best_val_acc=best_acc, results=results,
                    train_minutes=total_train_time / 60, world_size=world, epochs_run=len(history),
                    mean=mean, std=std, torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        json.dump(meta, open(out_dir / "meta.json", "w"), indent=2)
        print(f"done. total training time {total_train_time / 60:.1f} min. outputs in {out_dir}", flush=True)
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
