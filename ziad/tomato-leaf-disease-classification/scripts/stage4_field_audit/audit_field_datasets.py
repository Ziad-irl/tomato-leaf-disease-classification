"""Stage 4 Pre-Flight Audit: Inspect PlantWild & Tomato-Village tomato classes
and run strict MD5 + dHash + aHash (original & HFlip) deduplication against
ALL 743 held-out plan-doc test images to guarantee ZERO test leakage.
"""

import collections
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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

PLANTWILD_TOMATO_MAP = {
    "tomato bacterial leaf spot": "bacterial_spot",
    "tomato early blight": "early_blight",
    "tomato late blight": "late_blight",
    "tomato leaf": "healthy",
    "tomato leaf mold": "leaf_mold",
    "tomato mosaic virus": "mosaic_virus",
    "tomato septoria leaf spot": "septoria_spot",
    "tomato yellow leaf curl virus": "yellow_leaf_curl",
}

TOMATOVILLAGE_MAP = {
    "early_blight": "early_blight",
    "late_blight": "late_blight",
    "healthy": "healthy",
}


def compute_hashes(path):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    img = Image.open(path).convert("L")
    # 64-bit dHash (9x8) + 64-bit aHash (8x8), both original & horizontally flipped
    def _dhash(im):
        a = np.asarray(im.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        return val

    def _ahash(im):
        a = np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float32)
        bits = (a >= a.mean()).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        return val

    im_f = img.transpose(Image.FLIP_LEFT_RIGHT)
    return md5, _dhash(img), _dhash(im_f), _ahash(img), _ahash(im_f)


def min_hamming(h, ref_arr):
    # ref_arr is uint64 numpy array; vectorized XOR + popcount via lookup table
    x = np.bitwise_xor(ref_arr, np.uint64(h))
    # byte-wise popcount
    b = x.view(np.uint8).reshape(-1, 8)
    return int(POPCNT[b].sum(axis=1).min())


POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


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
    return best_dp, best_hits


def main():
    t0 = time.time()
    print("Input directories:", os.listdir("/kaggle/input"))

    # 1. Index plan-doc (743 held-out test images)
    plandoc_root, hits = find_dir_bounded("/kaggle/input", PLANDOC_FOLDER_TO_CLASS.keys(), max_depth=5)
    print(f"Located plan-doc ({hits} hits): {plandoc_root}")
    pd_md5s = set()
    pd_dhashes = []
    pd_ahashes = []
    pd_counts = collections.Counter()

    for folder in sorted(os.listdir(plandoc_root)):
        fdir = os.path.join(plandoc_root, folder)
        if not os.path.isdir(fdir):
            continue
        cls = PLANDOC_FOLDER_TO_CLASS.get(folder.strip().lower())
        if cls is None:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            p = os.path.join(fdir, fn)
            md5, dh, dhf, ah, ahf = compute_hashes(p)
            pd_md5s.add(md5)
            pd_dhashes.extend([dh, dhf])
            pd_ahashes.extend([ah, ahf])
            pd_counts[cls] += 1

    pd_dh_arr = np.array(pd_dhashes, dtype=np.uint64)
    pd_ah_arr = np.array(pd_ahashes, dtype=np.uint64)
    print(f"Indexed plan-doc: {sum(pd_counts.values())} images in {time.time()-t0:.1f}s")

    report = {
        "plan_doc_total": sum(pd_counts.values()),
        "plan_doc_counts": dict(pd_counts),
        "plantwild": {},
        "tomato_village": {},
    }

    # 2. Audit PlantWild tomato classes
    pw_root, pw_hits = find_dir_bounded("/kaggle/input", PLANTWILD_TOMATO_MAP.keys(), max_depth=5)
    print(f"Located PlantWild ({pw_hits} hits): {pw_root}")
    pw_all_folders = sorted([d for d in os.listdir(pw_root) if os.path.isdir(os.path.join(pw_root, d))])
    pw_tomato_like = [d for d in pw_all_folders if "tomato" in d.lower() or "mite" in d.lower()]
    print("PlantWild tomato/mite folders:", pw_tomato_like)

    pw_stats = {}
    pw_clean_counts = collections.Counter()
    for folder in sorted(os.listdir(pw_root)):
        cls = PLANTWILD_TOMATO_MAP.get(folder.strip().lower())
        if cls is None:
            continue
        fdir = os.path.join(pw_root, folder)
        files = sorted([f for f in os.listdir(fdir) if os.path.splitext(f)[1].lower() in IMG_EXT])
        st = {
            "total": len(files),
            "corrupt": 0,
            "md5_match": 0,
            "dhash_0": 0,
            "dhash_le6": 0,
            "dhash_le10": 0,
            "dhash_le12": 0,
            "ahash_le6": 0,
            "clean_strict_gt12": 0,
            "clean_strict_gt10": 0,
            "resolutions_sample": [],
        }
        for i, fn in enumerate(files):
            p = os.path.join(fdir, fn)
            try:
                if i < 5:
                    with Image.open(p) as im:
                        st["resolutions_sample"].append(list(im.size))
                md5, dh, dhf, ah, ahf = compute_hashes(p)
            except Exception:
                st["corrupt"] += 1
                continue
            is_md5 = md5 in pd_md5s
            d_min = min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr))
            a_min = min(min_hamming(ah, pd_ah_arr), min_hamming(ahf, pd_ah_arr))
            if is_md5:
                st["md5_match"] += 1
            if d_min == 0:
                st["dhash_0"] += 1
            if d_min <= 6:
                st["dhash_le6"] += 1
            if d_min <= 10:
                st["dhash_le10"] += 1
            if d_min <= 12:
                st["dhash_le12"] += 1
            if a_min <= 6:
                st["ahash_le6"] += 1
            if (not is_md5) and d_min > 12 and a_min > 10:
                st["clean_strict_gt12"] += 1
                pw_clean_counts[cls] += 1
            if (not is_md5) and d_min > 10 and a_min > 8:
                st["clean_strict_gt10"] += 1
        pw_stats[cls] = st
        print(
            f"  PW [{cls:18s}]: total={st['total']:4d} | md5={st['md5_match']:3d} | "
            f"dh<=6:{st['dhash_le6']:3d} dh<=10:{st['dhash_le10']:3d} dh<=12:{st['dhash_le12']:3d} | "
            f"CLEAN(>12)={st['clean_strict_gt12']:4d}"
        )
    report["plantwild"] = {"root": pw_root, "tomato_like_folders": pw_tomato_like, "per_class": pw_stats}

    # 3. Audit Tomato-Village
    tv_root = "/kaggle/input/tomato-village"
    if not os.path.isdir(tv_root):
        for d in os.listdir("/kaggle/input"):
            if "tomato" in d.lower():
                tv_root = os.path.join("/kaggle/input", d)
                break
    tv_variants = []
    tv_summary = {}
    if os.path.isdir(tv_root):
        for dirpath, dirnames, filenames in os.walk(tv_root):
            imgs = [f for f in filenames if os.path.splitext(f)[1].lower() in IMG_EXT]
            if imgs:
                rel = os.path.relpath(dirpath, tv_root)
                # Check overlap on Variant-a train/val/test
                md5_m, dh_le12, clean = 0, 0, 0
                if "variant-a" in rel.lower():
                    for fn in imgs:
                        p = os.path.join(dirpath, fn)
                        try:
                            md5, dh, dhf, ah, ahf = compute_hashes(p)
                        except Exception:
                            continue
                        is_md5 = md5 in pd_md5s
                        d_min = min(min_hamming(dh, pd_dh_arr), min_hamming(dhf, pd_dh_arr))
                        a_min = min(min_hamming(ah, pd_ah_arr), min_hamming(ahf, pd_ah_arr))
                        if is_md5:
                            md5_m += 1
                        if d_min <= 12:
                            dh_le12 += 1
                        if (not is_md5) and d_min > 12 and a_min > 10:
                            clean += 1
                tv_summary[rel] = {
                    "count": len(imgs),
                    "md5_match": md5_m,
                    "dhash_le12": dh_le12,
                    "clean_strict_gt12": clean,
                }
                print(f"  TV [{rel}]: n={len(imgs)}, md5={md5_m}, dh<=12={dh_le12}, clean={clean}")
    report["tomato_village"] = tv_summary

    report["runtime_sec"] = round(time.time() - t0, 1)
    with open("/kaggle/working/field_audit_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nAudit complete in {report['runtime_sec']}s!")


if __name__ == "__main__":
    main()
