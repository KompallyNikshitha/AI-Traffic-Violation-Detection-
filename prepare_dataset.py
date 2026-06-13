"""
prepare_dataset.py  —  STEP 1  (CORRECTED)
===========================================
Kaggle dataset: aneesarom/rider-with-helmet-without-helmet-number-plate

Original dataset classes:
  0 = Rider
  1 = With_Helmet
  2 = Without_Helmet  (violation)
  3 = Number_Plate

Our trained classes (3 classes):
  0 = No_Helmet    ← from original class 2  (violation)
  1 = With_Helmet  ← from original class 1  (KEPT — model needs contrast)
  2 = Rider        ← from original class 0  (used for triple-riding count)

WHY With_Helmet IS KEPT:
  If the model only sees No_Helmet examples and never sees With_Helmet,
  it cannot learn the visual difference.  It will fire on ANY rider head.
  Keeping With_Helmet gives the model the negative class it needs so it
  correctly distinguishes helmeted vs un-helmeted riders.

Number_Plate (class 3) is dropped — not used in violation logic.

RUN THIS FIRST:
    python prepare_dataset.py
"""

import os, sys, shutil, random, json, subprocess
from pathlib import Path
from typing import Optional

BASE = Path(os.getcwd())
RAW  = BASE / "raw_datasets" / "helmet_dataset"
OUT  = BASE / "yolo_dataset"

# ── install kaggle if missing ──────────────────────────────────
try:
    import kaggle  # noqa
except ImportError:
    print("  Installing kaggle…")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])

KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
if not KAGGLE_JSON.exists():
    print("\n❌  kaggle.json not found!")
    print("  1. Go to  https://www.kaggle.com/settings")
    print("  2. Click  API → Create New Token")
    print(f"  3. Save the downloaded file to:  {KAGGLE_JSON}")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════
#  STEP 1 — DOWNLOAD
# ══════════════════════════════════════════════════════════════
print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  Downloading Kaggle dataset")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

RAW.mkdir(parents=True, exist_ok=True)

already_has_images = any(RAW.rglob("*.jpg")) or any(RAW.rglob("*.png"))

if already_has_images:
    print(f"  Already downloaded: {RAW}")
else:
    print("  Downloading from Kaggle…")
    subprocess.run(
        ["kaggle", "datasets", "download",
         "-d", "aneesarom/rider-with-helmet-without-helmet-number-plate",
         "-p", str(RAW), "--unzip"],
        check=True
    )
    print(f"  Saved to: {RAW}")

# ══════════════════════════════════════════════════════════════
#  STEP 2 — SCAN
# ══════════════════════════════════════════════════════════════
print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  Scanning dataset structure")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp"}
all_images = [p for p in RAW.rglob("*") if p.suffix.lower() in IMG_EXTS]
print(f"  Found {len(all_images)} images")

for root, dirs, files in os.walk(str(RAW)):
    depth = root.replace(str(RAW), "").count(os.sep)
    if depth > 3:
        continue
    indent = "    " * depth
    folder = os.path.basename(root) or str(RAW)
    n_img  = sum(1 for f in files if Path(f).suffix.lower() in IMG_EXTS)
    n_txt  = sum(1 for f in files if f.endswith(".txt"))
    print(f"  {indent}{folder}/  ({n_img} images, {n_txt} labels)")


def find_label(img_path: Path) -> Optional[Path]:
    candidates = [
        img_path.with_suffix(".txt"),
        img_path.parent.parent / "labels" / (img_path.stem + ".txt"),
        img_path.parent / "labels"         / (img_path.stem + ".txt"),
        img_path.parent.parent.parent / "labels" / (img_path.stem + ".txt"),
        img_path.parent / "obj_train_data" / (img_path.stem + ".txt"),
        img_path.parent.parent / "obj_train_data" / (img_path.stem + ".txt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


pairs = [(img, lbl) for img in all_images if (lbl := find_label(img)) is not None]
print(f"\n  Found {len(pairs)} image+label pairs")

if not pairs:
    print("  No .txt labels found — check folder structure above.")
    sys.exit(1)

# ── Scan class distribution ────────────────────────────────────
print("  Scanning class distribution…")
class_counts: dict = {}
for _, lbl in pairs:
    try:
        for line in lbl.read_text(errors="ignore").splitlines():
            parts = line.split()
            if parts:
                try:
                    cid = int(parts[0])
                    class_counts[cid] = class_counts.get(cid, 0) + 1
                except ValueError:
                    pass
    except Exception:
        pass

print(f"  Class IDs in dataset: {dict(sorted(class_counts.items()))}")
print("  Original mapping:")
print("    0 = Rider")
print("    1 = With_Helmet")
print("    2 = Without_Helmet  ← violation")
print("    3 = Number_Plate    ← dropped")
print()
print("  Our trained mapping:")
print("    0 = No_Helmet    (from original 2)  ← violation class")
print("    1 = With_Helmet  (from original 1)  ← contrast class (KEPT)")
print("    2 = Rider        (from original 0)  ← for triple-riding count")

# ══════════════════════════════════════════════════════════════
#  STEP 3 — CLASS REMAP
# ══════════════════════════════════════════════════════════════
#  original_id → our_id
REMAP = {
    2: 0,   # Without_Helmet → No_Helmet      (violation)
    1: 1,   # With_Helmet    → With_Helmet     (contrast — model needs this!)
    0: 2,   # Rider          → Rider           (triple-riding count)
    # 3 (Number_Plate) intentionally not in REMAP → dropped
}

# ══════════════════════════════════════════════════════════════
#  STEP 4 — BUILD YOLO DATASET
# ══════════════════════════════════════════════════════════════
print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("  Building YOLOv8 dataset (3-class)")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

for split in ["train", "val"]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

random.seed(42)
random.shuffle(pairs)
split_idx  = int(len(pairs) * 0.85)
split_data = {
    "train": pairs[:split_idx],
    "val":   pairs[split_idx:]
}

stats = {
    "train": {"copied": 0, "skipped": 0, "classes": {}},
    "val":   {"copied": 0, "skipped": 0, "classes": {}},
}

for split_name, split_pairs in split_data.items():
    img_out = OUT / "images" / split_name
    lbl_out = OUT / "labels" / split_name

    for img_src, lbl_src in split_pairs:
        lines_out = []
        try:
            content = lbl_src.read_text(errors="ignore").strip()
        except Exception:
            stats[split_name]["skipped"] += 1
            continue

        for line in content.splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                orig_cls = int(parts[0])
            except ValueError:
                continue
            if orig_cls in REMAP:
                new_cls = REMAP[orig_cls]
                lines_out.append(f"{new_cls} " + " ".join(parts[1:]))
                stats[split_name]["classes"][new_cls] = \
                    stats[split_name]["classes"].get(new_cls, 0) + 1

        if not lines_out:
            stats[split_name]["skipped"] += 1
            continue

        # Handle duplicate filenames
        dst_name = img_src.name
        dst_img  = img_out / dst_name
        if dst_img.exists():
            dst_name = f"{img_src.parent.name}_{img_src.name}"
            dst_img  = img_out / dst_name

        shutil.copy2(str(img_src), str(dst_img))
        stem    = Path(dst_name).stem
        dst_lbl = lbl_out / (stem + ".txt")
        dst_lbl.write_text("\n".join(lines_out) + "\n")
        stats[split_name]["copied"] += 1

# ── Print results ──────────────────────────────────────────────
print(f"\n  Train : {stats['train']['copied']} images  "
      f"({stats['train']['skipped']} skipped)")
print(f"  Val   : {stats['val']['copied']} images  "
      f"({stats['val']['skipped']} skipped)")
print(f"  Train class dist : {stats['train']['classes']}")
print(f"  Val   class dist : {stats['val']['classes']}")

total = stats["train"]["copied"] + stats["val"]["copied"]
if total == 0:
    print("\n  ERROR: 0 images prepared!")
    print("  Check the class IDs printed above and update REMAP if needed.")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════
#  STEP 5 — WRITE data.yaml  (3 classes)
# ══════════════════════════════════════════════════════════════
yaml_content = (
    "path: " + OUT.as_posix() + "\n"
    "train: images/train\n"
    "val:   images/val\n"
    "\n"
    "nc: 3\n"
    "names:\n"
    "  0: No_Helmet\n"
    "  1: With_Helmet\n"
    "  2: Rider\n"
)
yaml_path = OUT / "data.yaml"
yaml_path.write_text(yaml_content)
print(f"\n  data.yaml written → {yaml_path}")
print("  Classes: 0=No_Helmet  1=With_Helmet  2=Rider")

# ── Save summary ───────────────────────────────────────────────
summary = {
    "yolo_dataset":  str(OUT),
    "yaml":          str(yaml_path),
    "train_images":  stats["train"]["copied"],
    "val_images":    stats["val"]["copied"],
    "classes":       {"0": "No_Helmet", "1": "With_Helmet", "2": "Rider"},
    "nc":            3,
}
summary_path = BASE / "dataset_summary.json"
summary_path.write_text(json.dumps(summary, indent=4))
print(f"  dataset_summary.json → {summary_path}")

print(f"\n  ✅  {total} images ready for training.")
print("  Next step:  python train_model.py")