import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")

try:
    import timm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2
OUT_DIR = "/kaggle/working"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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


def find_checkpoint(input_root="/kaggle/input"):
    for dp, _, fns in os.walk(input_root):
        if "best_vit_s16.pth" in fns:
            return os.path.join(dp, "best_vit_s16.pth")
    raise FileNotFoundError(f"best_vit_s16.pth not found under {input_root}")


def find_plantdoc_root(input_root="/kaggle/input"):
    expected = set(FOLDER_TO_CLASS.keys())
    best_dp, best_hits = None, 0
    for dp, dns, _ in os.walk(input_root):
        hits = sum(1 for d in dns if d.strip().lower() in expected)
        if hits > best_hits:
            best_dp, best_hits = dp, hits
    if best_dp is None or best_hits < 2:
        raise FileNotFoundError(f"plan-doc class folder root not found under {input_root}")
    return best_dp


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch:", torch.__version__, "| timm:", timm.__version__, "| device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    ckpt_path = find_checkpoint()
    test_root = find_plantdoc_root()
    print("Checkpoint:", ckpt_path)
    print("PlantDoc root:", test_root)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    model_name = ckpt.get("model_name", "vit_small_patch16_224.augreg_in21k_ft_in1k")
    cls2idx = {c: i for i, c in enumerate(classes)}
    print(f"Loaded checkpoint metadata: model={model_name}, num_classes={len(classes)}")
    print("Classes:", classes)

    rows = []
    unmatched_folders = []
    corrupt_files = []
    for folder in sorted(os.listdir(test_root)):
        fdir = os.path.join(test_root, folder)
        if not os.path.isdir(fdir):
            continue
        mapped = FOLDER_TO_CLASS.get(folder.strip().lower())
        if mapped is None or mapped not in cls2idx:
            unmatched_folders.append(folder)
            continue
        for fn in sorted(os.listdir(fdir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            fpath = os.path.join(fdir, fn)
            try:
                with Image.open(fpath) as im:
                    im.verify()
                rows.append((fpath, folder, mapped))
            except Exception as e:
                corrupt_files.append((fpath, str(e)))

    test_df = pd.DataFrame(rows, columns=["path", "folder", "label"])
    print(f"\nFound {len(test_df)} valid test images across {test_df['label'].nunique()} classes.")
    if unmatched_folders:
        print("Unmatched folders (ignored):", unmatched_folders)
    if corrupt_files:
        print(f"Skipped {len(corrupt_files)} unreadable images:", corrupt_files[:10])
    print("\nPer-class image counts:")
    print(test_df["label"].value_counts().sort_index().to_string())

    model = timm.create_model(model_name, pretrained=False, num_classes=len(classes))
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    print(f"\nEval normalization: mean={mean}, std={std}, resize={int(IMG_SIZE * 1.14)}, crop={IMG_SIZE}")

    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    eval_tf = T.Compose([
        T.Resize(int(IMG_SIZE * 1.14)),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    class EvalDataset(Dataset):
        def __init__(self, df, tf):
            self.df = df
            self.tf = tf

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            p = self.df.path.iloc[idx]
            y = cls2idx[self.df.label.iloc[idx]]
            img = Image.open(p).convert("RGB")
            return self.tf(img), y

    dl = DataLoader(
        EvalDataset(test_df, eval_tf),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    preds, gts, confs, top2_preds, top2_confs = [], [], [], [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
            else:
                logits = model(x)
            probs = F.softmax(logits.float(), dim=1)
            top2_p, top2_i = probs.topk(2, dim=1)
            preds.extend(top2_i[:, 0].cpu().tolist())
            confs.extend(top2_p[:, 0].cpu().tolist())
            top2_preds.extend(top2_i[:, 1].cpu().tolist())
            top2_confs.extend(top2_p[:, 1].cpu().tolist())
            gts.extend(y.tolist())

    preds = np.array(preds)
    gts = np.array(gts)
    acc = float(accuracy_score(gts, preds))
    macro_f1 = float(f1_score(gts, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(gts, preds, average="weighted", zero_division=0))

    all_idx = list(range(len(classes)))
    report_str = classification_report(
        gts, preds, labels=all_idx, target_names=classes, digits=4, zero_division=0
    )
    report_dict = classification_report(
        gts, preds, labels=all_idx, target_names=classes, output_dict=True, zero_division=0
    )

    print("\n================ PLAN-DOC TEST RESULTS ================")
    print(f"Total images    : {len(gts)}")
    print(f"TEST accuracy   : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"TEST macro-F1   : {macro_f1:.4f}")
    print(f"TEST weighted-F1: {weighted_f1:.4f}\n")
    print(report_str)

    # Save classification report
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Total images    : {len(gts)}\n")
        f.write(f"TEST accuracy   : {acc:.4f} ({acc * 100:.2f}%)\n")
        f.write(f"TEST macro-F1   : {macro_f1:.4f}\n")
        f.write(f"TEST weighted-F1: {weighted_f1:.4f}\n\n")
        f.write(report_str)

    # Save confusion matrix (normalized with raw counts annotated)
    cm = confusion_matrix(gts, preds, labels=all_idx)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cmn[i, j]
            cnt = cm[i, j]
            if cnt > 0:
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, f"{cnt}\n({val * 100:.0f}%)", ha="center", va="center", color=color, fontsize=7.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ViT-S/16 on plan-doc (n={len(gts)}, Acc={acc * 100:.2f}%, Macro-F1={macro_f1:.4f})")
    plt.colorbar(im, fraction=0.04, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # Save per-image predictions
    pred_df = pd.DataFrame({
        "filename": [os.path.basename(p) for p in test_df.path],
        "folder": test_df.folder,
        "true": [classes[i] for i in gts],
        "pred": [classes[i] for i in preds],
        "correct": gts == preds,
        "confidence": np.round(confs, 4),
        "top2_pred": [classes[i] for i in top2_preds],
        "top2_conf": np.round(top2_confs, 4),
    })
    pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    # Save JSON metrics
    metrics = {
        "model_name": model_name,
        "dataset": "mohamedgwad/plan-doc",
        "num_images": int(len(gts)),
        "corrupt_images_skipped": len(corrupt_files),
        "test_acc": acc,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "classes": classes,
        "folder_to_class": FOLDER_TO_CLASS,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    with open(os.path.join(OUT_DIR, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
