"""Fast 60-second CPU forensics on balanced-classifier-plantdoc filename structure & overlap."""

import collections
import hashlib
import json
import os
import re
import time

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria_spot", "spider_mites", "yellow_leaf_curl",
]
FOLDER_TO_CLASS = {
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


def find_dir_bounded(root, expected, max_depth=4):
    expected = set(expected)
    best_dp, best_hits = None, 0

    def _walk(cur, depth):
        nonlocal best_dp, best_hits
        if depth > max_depth:
            return
        try:
            entries = [e for e in os.scandir(cur) if e.is_dir()]
        except Exception:
            return
        names = [e.name.strip().lower().replace(" ", "_").replace("-", "_") for e in entries]
        hits = sum(1 for n in names if n in expected)
        if hits > best_hits:
            best_dp, best_hits = cur, hits
        if hits >= 2:
            return
        for e in entries:
            _walk(e.path, depth + 1)

    _walk(root, 0)
    return best_dp


def dhash(path, hash_size=8):
    with Image.open(path) as im:
        g = im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
        arr = np.asarray(g, dtype=np.int16)
        bits = (arr[:, 1:] > arr[:, :-1]).flatten()
        v = 0
        for b in bits:
            v = (v << 1) | int(b)
        return v


def main():
    t0 = time.time()
    train_root = find_dir_bounded("/kaggle/input", CLASSES)
    test_root = find_dir_bounded("/kaggle/input", FOLDER_TO_CLASS.keys())
    print("TRAIN:", train_root)
    print("TEST :", test_root)

    # Also check top-level contents of balanced-classifier-plantdoc
    parent = os.path.dirname(train_root)
    print("Sibling dirs in balanced-classifier-plantdoc:", os.listdir(parent))

    # Hash all 743 plan-doc test images
    test_dhashes = {}
    for folder in sorted(os.listdir(test_root)):
        fdir = os.path.join(test_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = FOLDER_TO_CLASS.get(folder.strip().lower())
        if not mapped:
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                p = os.path.join(fdir, fn)
                test_dhashes[dhash(p)] = (mapped, fn)
    print(f"Hashed {len(test_dhashes)} plan-doc test images in {time.time()-t0:.1f}s.")

    report = {"train_root": train_root, "siblings": os.listdir(parent), "classes": {}}
    for c in sorted(os.listdir(train_root)):
        cdir = os.path.join(train_root, c)
        if not os.path.isdir(cdir):
            continue
        files = sorted(e.name for e in os.scandir(cdir) if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXT)
        # Categorize filename prefixes (strip trailing digits)
        pats = collections.Counter(re.sub(r"\d+", "N", os.path.splitext(f)[0]) for f in files)
        # Check where in sorted order each pattern sits!
        n = len(files)
        first85 = collections.Counter(re.sub(r"\d+", "N", os.path.splitext(f)[0]) for f in files[: int(0.85 * n)])
        last15 = collections.Counter(re.sub(r"\d+", "N", os.path.splitext(f)[0]) for f in files[int(0.85 * n) :])

        # Sample 150 from tail15% and 150 from head85% to check dHash match against plan-doc + pixel stats
        def sample_stats(fnames):
            step = max(1, len(fnames) // 150)
            sub = fnames[::step][:150]
            hits = 0
            means, stds = [], []
            for fn in sub:
                p = os.path.join(cdir, fn)
                if dhash(p) in test_dhashes:
                    hits += 1
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    means.append(arr.mean(axis=(0, 1)).tolist())
                    stds.append(arr.std(axis=(0, 1)).tolist())
            return {
                "n_sampled": len(sub),
                "plan_doc_dhash_hits": hits,
                "rgb_mean": np.round(np.mean(means, axis=0), 3).tolist(),
                "rgb_std": np.round(np.mean(stds, axis=0), 3).tolist(),
            }

        head_stats = sample_stats(files[: int(0.85 * n)])
        tail_stats = sample_stats(files[int(0.85 * n) :])

        report["classes"][c] = {
            "total": n,
            "first_5": files[:5],
            "mid_5": files[n // 2 : n // 2 + 5],
            "last_10": files[-10:],
            "patterns_all": pats.most_common(10),
            "patterns_first85": first85.most_common(10),
            "patterns_last15": last15.most_common(10),
            "head85_stats": head_stats,
            "tail15_stats": tail_stats,
        }
        print(f"\n[{c}] total={n}")
        print("  first_3 :", files[:3])
        print("  last_5  :", files[-5:])
        print("  first85 patterns:", first85.most_common(5))
        print("  last15  patterns:", last15.most_common(5))
        print("  head85 stats:", head_stats)
        print("  tail15 stats:", tail_stats)

    with open("/kaggle/working/train_tail_audit.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nAudit complete in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
