"""Local Zero-GPU, Pure-Stdlib Evaluation of ALL 4 Zero-Leakage Models (3 Foundation Paradigms):
  - M1_Swin       (Supervised IN22k Swin-Base-224, Partial Mask + Copy-Paste)
  - M2_Swin       (Supervised IN22k Swin-Base-224, MixStyle + SupCon + SWAD)
  - M3_DINOv2     (Self-Supervised LVD-142M DINOv2-B/14-reg4, Partial-Freeze + Soft-Viral)
  - M3b_BioCLIP   (Biological Vision-Language TreeOfLife-10M BioCLIP ViT-B/16, Text-Proto + Partial-Freeze + Soft-Viral)

Evaluates equal-weight (zero holdout tuning!) 2-Paradigm & 3-Paradigm ensembles across:
  - HOLDOUT_plan_doc_raw743 (TTA8, 0% leak)
  - HOLDOUT_PlantWild_Global (n=1,881)
  - HOLDOUT_Eng2026_E2 (n=1,324)
  - HOLDOUT_Taiwan_ID (n=314, 0% leak)
Plus OOF 5-fold Split Conformal Prediction (90% target coverage) & pairwise agreement on Cameroon.
"""
import ast
import gzip
import json
import math
import os
import random
import struct


def load_npy_2d_f32(path):
    with open(path, "rb") as f:
        magic = f.read(6)
        assert magic == b"\x93NUMPY", f"Not an npy file: {path}"
        major, minor = struct.unpack("BB", f.read(2))
        hdr_len = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
        hdr = ast.literal_eval(f.read(hdr_len).decode("latin1").strip())
        shape = hdr["shape"]
        descr = hdr["descr"]
        fmt_ch = "f" if descr == "<f4" else "d"
        n = shape[0] * shape[1]
        vals = struct.unpack(f"<{n}{fmt_ch}", f.read())
    rows, cols = shape
    return [list(vals[i * cols:(i + 1) * cols]) for i in range(rows)]


def softmax_mat(logits):
    out = []
    for row in logits:
        m = max(row)
        ex = [math.exp(v - m) for v in row]
        s = sum(ex)
        out.append([v / s for v in ex])
    return out


def avg_mats(mats):
    n = len(mats[0])
    c = len(mats[0][0])
    k = float(len(mats))
    return [[sum(m[i][j] for m in mats) / k for j in range(c)] for i in range(n)]


def argmax_row(row):
    return max(range(len(row)), key=lambda i: row[i])


def compute_ece(probs, gts, n_bins=15):
    n = len(gts)
    confs = [max(p) for p in probs]
    preds = [argmax_row(p) for p in probs]
    accs = [1.0 if preds[i] == gts[i] else 0.0 for i in range(n)]
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i in range(n) if ((confs[i] > lo and confs[i] <= hi) if b > 0 else (confs[i] >= lo and confs[i] <= hi))]
        if idxs:
            acc_b = sum(accs[i] for i in idxs) / len(idxs)
            conf_b = sum(confs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(acc_b - conf_b)
    return ece


def oof_conformal_90(probs, y, n_folds=5, alpha=0.10):
    n = len(y)
    idxs = list(range(n))
    rng = random.Random(42)
    rng.shuffle(idxs)
    folds = [idxs[i::n_folds] for i in range(n_folds)]
    covs, sizes, singletons = [], [], []
    for k in range(n_folds):
        te = folds[k]
        ca = [idx for j in range(n_folds) if j != k for idx in folds[j]]
        scores = sorted(1.0 - probs[i][y[i]] for i in ca)
        q_idx = min(len(scores) - 1, math.ceil((len(scores) + 1) * (1.0 - alpha)) - 1)
        q_hat = scores[q_idx]
        for i in te:
            cset = [c for c in range(len(probs[i])) if (1.0 - probs[i][c]) <= q_hat]
            if not cset:
                cset = [argmax_row(probs[i])]
            covs.append(1.0 if y[i] in cset else 0.0)
            sizes.append(len(cset))
            singletons.append(1.0 if len(cset) == 1 else 0.0)
    return {
        "cov90": round(sum(covs) / len(covs), 4),
        "avg_size": round(sum(sizes) / len(sizes), 3),
        "singleton": round(sum(singletons) / len(singletons), 4),
    }


def evaluate_probs(probs, y):
    n = len(y)
    orders = [sorted(range(len(p)), key=lambda j: -p[j]) for p in probs]
    pred1 = [o[0] for o in orders]
    top1 = sum(1 for i in range(n) if pred1[i] == y[i]) / n
    top2 = sum(1 for i in range(n) if y[i] in orders[i][:2]) / n
    ece = compute_ece(probs, y)
    nll = sum(-math.log(max(min(probs[i][y[i]], 1.0), 1e-12)) for i in range(n)) / n
    confs = [max(p) for p in probs]
    idx_s = sorted(range(n), key=lambda i: -confs[i])
    k80 = max(1, int(0.8 * n))
    sel80 = sum(1 for i in idx_s[:k80] if pred1[i] == y[i]) / k80
    wrong = [i for i in range(n) if pred1[i] != y[i]]
    err80 = (sum(1 for i in wrong if confs[i] >= 0.80) / len(wrong)) if wrong else 0.0
    f1s = []
    for c in sorted(set(y)):
        tp = sum(1 for i in range(n) if pred1[i] == c and y[i] == c)
        fp = sum(1 for i in range(n) if pred1[i] == c and y[i] != c)
        fn = sum(1 for i in range(n) if pred1[i] != c and y[i] == c)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
    cf = oof_conformal_90(probs, y)
    return {
        "top1": round(top1, 4),
        "top2": round(top2, 4),
        "mf1": round(sum(f1s) / len(f1s), 4),
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "sel80": round(sel80, 4),
        "err80": round(err80, 4),
        "cf90_cov": cf["cov90"],
        "cf90_size": cf["avg_size"],
        "cf90_sing": cf["singleton"],
    }


def main():
    with gzip.open("results/stage_d2_d3/clean_multidomain_manifest_v1.json.gz", "rt", encoding="utf-8") as f:
        manifest = json.load(f)

    pd_order = [(0, 110), (1, 88), (2, 63), (3, 111), (4, 91), (6, 149), (7, 2), (5, 54), (8, 75)]
    y_pd = [cls_i for cls_i, cnt in pd_order for _ in range(cnt)]
    y_pw = [r["label"] for r in manifest["HOLDOUT_PlantWild"] if r["label"] >= 0]
    y_e2 = [r["label"] for r in manifest["HOLDOUT_Eng2026_E2"] if not r.get("quarantine_flag", False) and r["label"] >= 0]
    y_tw = [r["label"] for r in manifest["HOLDOUT_Taiwan"] if r["label"] >= 0]

    datasets = [
        ("HOLDOUT_plan_doc_TTA8", y_pd, "plandoc_tta8_logits.npy"),
        ("HOLDOUT_PlantWild_Global", y_pw, "logits_UNSEEN_PlantWild.npy"),
        ("HOLDOUT_Eng2026_E2", y_e2, "logits_UNSEEN_Eng2026_E2.npy"),
        ("HOLDOUT_Taiwan_ID", y_tw, "logits_UNSEEN_Taiwan_ID.npy"),
    ]

    summary = {}
    for name, y, suffix in datasets:
        lg1 = load_npy_2d_f32(f"results/stage_m1/stage_m1_{suffix}")
        lg2 = load_npy_2d_f32(f"results/stage_m2/stage_m2_{suffix}")
        lg3 = load_npy_2d_f32(f"results/stage_m3/stage_m3_{suffix}")
        lgb = load_npy_2d_f32(f"results/stage_m3b/stage_m3b_{suffix}")
        assert len(lg1) == len(lg2) == len(lg3) == len(lgb) == len(y), f"Shape mismatch on {name}"

        p1, p2, p3, pb = softmax_mat(lg1), softmax_mat(lg2), softmax_mat(lg3), softmax_mat(lgb)
        models = {
            "M1_Swin": p1,
            "M2_Swin": p2,
            "M3_DINOv2": p3,
            "M3b_BioCLIP": pb,
            "Ens2_DINOv2_BioCLIP": avg_mats([p3, pb]),
            "Ens2_SwinM2_BioCLIP": avg_mats([p2, pb]),
            "Ens3_3P_M1_DINO_Bio": avg_mats([p1, p3, pb]),
            "Ens3_3P_M2_DINO_Bio": avg_mats([p2, p3, pb]),
            "Ens3_3P_M1_DINO_Bio_Lg": softmax_mat(avg_mats([lg1, lg3, lgb])),
            "Ens4_AllZeroLeak": avg_mats([p1, p2, p3, pb]),
        }
        pr1, pr3, prb = [argmax_row(r) for r in p1], [argmax_row(r) for r in p3], [argmax_row(r) for r in pb]
        oracle_3p = sum(1 for a, b, c, g in zip(pr1, pr3, prb, y) if g in (a, b, c)) / len(y)
        summary[name] = {k: evaluate_probs(v, y) for k, v in models.items()}
        summary[name]["3P_oracle"] = round(oracle_3p, 4)

        print(f"\n=== {name} (n={len(y)}) | 3-Paradigm Oracle={oracle_3p*100:.2f}% ===")
        print(f"{'Model':24s} | {'Top-1':>7s} | {'Top-2':>7s} | {'MF1':>6s} | {'ECE':>6s} | {'NLL':>6s} | {'Sel80':>7s} | {'CF90 Sz':>7s}")
        for mk, mv in summary[name].items():
            if isinstance(mv, dict):
                print(f"{mk:24s} | {mv['top1']*100:6.2f}% | {mv['top2']*100:6.2f}% | {mv['mf1']:.4f} | {mv['ece']:.4f} | {mv['nll']:.4f} | {mv['sel80']*100:6.2f}% | {mv['cf90_size']:7.3f}")

    print("\n=== 4-REGION ZERO-LEAKAGE UNSEEN MEAN (plan-doc, PlantWild, Eng-E2, Taiwan) ===")
    for mk in ["M1_Swin", "M2_Swin", "M3_DINOv2", "M3b_BioCLIP",
               "Ens2_DINOv2_BioCLIP", "Ens2_SwinM2_BioCLIP",
               "Ens3_3P_M1_DINO_Bio", "Ens3_3P_M2_DINO_Bio", "Ens3_3P_M1_DINO_Bio_Lg", "Ens4_AllZeroLeak"]:
        m_top1 = sum(summary[d[0]][mk]["top1"] for d in datasets) / 4
        m_top2 = sum(summary[d[0]][mk]["top2"] for d in datasets) / 4
        m_mf1 = sum(summary[d[0]][mk]["mf1"] for d in datasets) / 4
        m_ece = sum(summary[d[0]][mk]["ece"] for d in datasets) / 4
        m_nll = sum(summary[d[0]][mk]["nll"] for d in datasets) / 4
        m_sel = sum(summary[d[0]][mk]["sel80"] for d in datasets) / 4
        m_cfs = sum(summary[d[0]][mk]["cf90_size"] for d in datasets) / 4
        print(f"{mk:24s} | Top1={m_top1*100:6.2f}% | Top2={m_top2*100:6.2f}% | MF1={m_mf1:.4f} | ECE={m_ece:.4f} | NLL={m_nll:.4f} | Sel80={m_sel*100:6.2f}% | CF90Sz={m_cfs:.3f}")

    os.makedirs("results/stage_m3b", exist_ok=True)
    with open("results/stage_m3b/3paradigm_local_ensemble_4region.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
