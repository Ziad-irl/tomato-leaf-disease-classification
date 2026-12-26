"""Zero-dependency pure-Python evaluator for saved plan-doc logit matrices (.npy).

Supports single-model verification and leak-free equal-weight logit / probability
ensembles across multiple architectures (ViT, ConvNeXt, Swin/EVA-02, etc.).
Computes:
  - Top-1, Top-2 accuracy
  - Weighted F1, 9-class Macro F1, 8-class Macro F1 (excl. spider_mites n=2)
  - Per-class precision, recall, F1, support
  - Raw ECE (15 bins), NLL, high-confidence error rate (conf >= 0.80)
  - 5-fold stratified OOF Temperature Scaling (ECE, NLL) & Split Conformal Prediction (90% target)
  - Pairwise disagreement & oracle upper-bound analysis between models
"""

import argparse
import ast
import csv
import json
import math
import os
import struct
import sys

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


def load_npy_2d_float(path):
    """Parse a standard NumPy .npy v1/v2 C-order float32/float64 2D array."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not a .npy file: {path}")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            hdr_len = struct.unpack("<H", f.read(2))[0]
        else:
            hdr_len = struct.unpack("<I", f.read(4))[0]
        hdr = ast.literal_eval(f.read(hdr_len).decode("latin1").strip())
        descr = hdr["descr"]
        shape = hdr["shape"]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D array in {path}, got {shape}")
        n_rows, n_cols = shape
        n_vals = n_rows * n_cols
        if descr in ("<f4", "f4"):
            fmt = f"<{n_vals}f"
        elif descr in ("<f8", "f8"):
            fmt = f"<{n_vals}d"
        else:
            raise ValueError(f"Unsupported dtype {descr} in {path}")
        vals = struct.unpack(fmt, f.read(struct.calcsize(fmt)))
    return [list(vals[i * n_cols : (i + 1) * n_cols]) for i in range(n_rows)]


def load_ground_truth(csv_path):
    cls_to_idx = {c: i for i, c in enumerate(CLASSES_ORDER)}
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["filename"], r["folder"], cls_to_idx[r["true"]]))
    return rows


def softmax_row(row, temp=1.0):
    scaled = [v / temp for v in row]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def probs_to_logits(probs, eps=1e-12):
    return [[math.log(max(p, eps)) for p in row] for row in probs]


def compute_ece(probs, gts, n_bins=15):
    n = len(gts)
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(probs, gts):
        pred = max(range(len(p)), key=lambda i: p[i])
        conf = p[pred]
        acc = 1.0 if pred == y else 0.0
        b = min(int(conf * n_bins), n_bins - 1)
        bins[b].append((conf, acc))
    ece = 0.0
    for b in bins:
        if b:
            avg_conf = sum(c for c, _ in b) / len(b)
            avg_acc = sum(a for _, a in b) / len(b)
            ece += (len(b) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_nll(probs, gts, eps=1e-12):
    return sum(-math.log(max(p[y], eps)) for p, y in zip(probs, gts)) / len(gts)


def fit_temperature(logits, gts):
    """Golden-section search for NLL-minimizing temperature T in [0.25, 5.0]."""
    def loss_fn(t):
        ps = [softmax_row(row, t) for row in logits]
        return compute_nll(ps, gts)

    lo, hi = 0.25, 5.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = loss_fn(c), loss_fn(d)
    for _ in range(35):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = loss_fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = loss_fn(d)
    return 0.5 * (lo + hi)


def stratified_k_folds(gts, n_splits=5):
    by_cls = {}
    for idx, y in enumerate(gts):
        by_cls.setdefault(y, []).append(idx)
    folds = [[] for _ in range(n_splits)]
    for y in sorted(by_cls):
        for k, idx in enumerate(by_cls[y]):
            folds[k % n_splits].append(idx)
    return folds


def oof_calibration_and_conformal(logits, gts, alpha=0.10, n_splits=5):
    folds = stratified_k_folds(gts, n_splits=n_splits)
    n = len(gts)
    oof_probs = [None] * n
    temps = []
    covered = 0
    total_set_size = 0
    singletons = 0

    for f_idx in range(n_splits):
        val_ids = folds[f_idx]
        cal_ids = [i for k, fl in enumerate(folds) if k != f_idx for i in fl]
        cal_logits = [logits[i] for i in cal_ids]
        cal_gts = [gts[i] for i in cal_ids]

        t = fit_temperature(cal_logits, cal_gts)
        temps.append(t)

        cal_scores = sorted(1.0 - softmax_row(logits[i], t)[gts[i]] for i in cal_ids)
        m = len(cal_scores)
        q_idx = min(math.ceil((m + 1) * (1.0 - alpha)) - 1, m - 1)
        q_hat = cal_scores[q_idx]

        for i in val_ids:
            p = softmax_row(logits[i], t)
            oof_probs[i] = p
            pset = [c for c, pc in enumerate(p) if (1.0 - pc) <= q_hat]
            if not pset:
                pset = [max(range(len(p)), key=lambda c: p[c])]
            if gts[i] in pset:
                covered += 1
            total_set_size += len(pset)
            if len(pset) == 1:
                singletons += 1

    return {
        "mean_temp": round(sum(temps) / len(temps), 4),
        "oof_ece": round(compute_ece(oof_probs, gts), 4),
        "oof_nll": round(compute_nll(oof_probs, gts), 4),
        "conformal_90_coverage": round(covered / n, 4),
        "conformal_90_avg_set_size": round(total_set_size / n, 3),
        "conformal_90_singleton_rate": round(singletons / n, 4),
    }


def evaluate_predictions(name, probs, gts, raw_logits=None):
    n = len(gts)
    k = len(CLASSES_ORDER)
    preds = []
    top2_hits = 0
    wrong_total = 0
    wrong_ge80 = 0

    tp = [0] * k
    fp = [0] * k
    fn = [0] * k
    sup = [0] * k

    for p, y in zip(probs, gts):
        order = sorted(range(k), key=lambda i: p[i], reverse=True)
        pred = order[0]
        preds.append(pred)
        sup[y] += 1
        if pred == y:
            tp[y] += 1
        else:
            fp[pred] += 1
            fn[y] += 1
            wrong_total += 1
            if p[pred] >= 0.80:
                wrong_ge80 += 1
        if y in order[:2]:
            top2_hits += 1

    top1 = sum(tp) / n
    top2 = top2_hits / n

    per_class = {}
    f1s = []
    f1s_8 = []
    weighted_f1 = 0.0
    for c_idx, cname in enumerate(CLASSES_ORDER):
        prec = tp[c_idx] / (tp[c_idx] + fp[c_idx]) if (tp[c_idx] + fp[c_idx]) else 0.0
        rec = tp[c_idx] / sup[c_idx] if sup[c_idx] else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup[c_idx],
        }
        f1s.append(f1)
        if cname != "spider_mites":
            f1s_8.append(f1)
        weighted_f1 += f1 * sup[c_idx] / n

    logits_for_cal = raw_logits if raw_logits is not None else probs_to_logits(probs)
    oof = oof_calibration_and_conformal(logits_for_cal, gts)

    return {
        "name": name,
        "top1": round(top1, 4),
        "top2": round(top2, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1_9": round(sum(f1s) / len(f1s), 4),
        "macro_f1_8": round(sum(f1s_8) / len(f1s_8), 4),
        "bact_spot_rec": per_class["bacterial_spot"]["recall"],
        "ylcv_rec": per_class["yellow_leaf_curl"]["recall"],
        "ece_raw": round(compute_ece(probs, gts), 4),
        "nll_raw": round(compute_nll(probs, gts), 4),
        "err_conf_ge_80": round(wrong_ge80 / wrong_total, 4) if wrong_total else 0.0,
        "n_errors": wrong_total,
        "oof_calibration": oof,
        "per_class": per_class,
        "preds": preds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-csv", default="results/test_predictions.csv")
    ap.add_argument("--models", nargs="+", required=True, help="name=path.npy entries")
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args()

    gt_rows = load_ground_truth(args.gt_csv)
    gts = [r[2] for r in gt_rows]
    n = len(gts)

    loaded = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        logits = load_npy_2d_float(path)
        if len(logits) != n or len(logits[0]) != len(CLASSES_ORDER):
            raise ValueError(f"Shape mismatch for {name}: {len(logits)}x{len(logits[0])} vs {n}x{len(CLASSES_ORDER)}")
        probs = [softmax_row(row, 1.0) for row in logits]
        loaded.append((name, logits, probs))

    results = []
    for name, logits, probs in loaded:
        results.append(evaluate_predictions(name, probs, gts, raw_logits=logits))

    if len(loaded) >= 2:
        m = len(loaded)
        # 1. Equal-weight logit average (zero test-set tuning)
        ens_logits = [
            [sum(loaded[j][1][i][c] for j in range(m)) / m for c in range(len(CLASSES_ORDER))]
            for i in range(n)
        ]
        ens_logit_probs = [softmax_row(row, 1.0) for row in ens_logits]
        results.append(evaluate_predictions(f"Ensemble_{m}M_EqualLogit", ens_logit_probs, gts, raw_logits=ens_logits))

        # 2. Equal-weight probability average (zero test-set tuning)
        ens_probs = [
            [sum(loaded[j][2][i][c] for j in range(m)) / m for c in range(len(CLASSES_ORDER))]
            for i in range(n)
        ]
        results.append(evaluate_predictions(f"Ensemble_{m}M_EqualProb", ens_probs, gts))

        # 3. Temperature-normalized (per-model OOF T) equal-weight probability average (strictly OOF, zero leakage)
        folds = stratified_k_folds(gts, n_splits=5)
        oof_ens_probs = [None] * n
        for f_idx in range(n_splits := 5):
            val_ids = folds[f_idx]
            cal_ids = [i for k, fl in enumerate(folds) if k != f_idx for i in fl]
            cal_gts = [gts[i] for i in cal_ids]
            ts = [fit_temperature([loaded[j][1][i] for i in cal_ids], cal_gts) for j in range(m)]
            for i in val_ids:
                ps = [softmax_row(loaded[j][1][i], ts[j]) for j in range(m)]
                oof_ens_probs[i] = [sum(ps[j][c] for j in range(m)) / m for c in range(len(CLASSES_ORDER))]
        results.append(evaluate_predictions(f"Ensemble_{m}M_OOFTempProb", oof_ens_probs, gts))

        # Oracle & complementarity
        oracle_hits = sum(
            1 for i in range(n) if any(results[j]["preds"][i] == gts[i] for j in range(m))
        )
        both_agree = sum(
            1 for i in range(n) if len({results[j]["preds"][i] for j in range(m)}) == 1
        )
        comp = {
            "oracle_upper_bound": round(oracle_hits / n, 4),
            "all_models_agree_rate": round(both_agree / n, 4),
        }
    else:
        comp = None

    print(f"{'Model / Ensemble':<28} {'Top1':>7} {'Top2':>7} {'W-F1':>7} {'M-F1(8)':>8} {'BactR':>7} {'YLCVR':>7} {'ECE':>7} {'NLL':>7} {'Err>=.8':>8}")
    print("-" * 105)
    for r in results:
        print(
            f"{r['name']:<28} {r['top1']*100:6.2f}% {r['top2']*100:6.2f}% "
            f"{r['weighted_f1']:7.4f} {r['macro_f1_8']:8.4f} "
            f"{r['bact_spot_rec']*100:6.2f}% {r['ylcv_rec']*100:6.2f}% "
            f"{r['ece_raw']:7.4f} {r['nll_raw']:7.4f} {r['err_conf_ge_80']*100:7.2f}%"
        )
    if comp:
        print(f"\nComplementarity: All-agree={comp['all_models_agree_rate']*100:.2f}%, Oracle-union={comp['oracle_upper_bound']*100:.2f}%")

    if args.save_json:
        clean = [{k: v for k, v in r.items() if k != "preds"} for r in results]
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump({"results": clean, "complementarity": comp}, f, indent=2)


if __name__ == "__main__":
    main()
