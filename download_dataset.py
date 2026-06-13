# FIXED VERSION OF download_dataset.py

import os, sys, json, shutil, argparse, subprocess, textwrap
from pathlib import Path

# ── pip-guard ────────────────────────────────────────────────
def pip(pkg):
    try:
        __import__(pkg.split("[")[0].replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

pip("requests")
pip("tqdm")
pip("ultralytics")
pip("roboflow")
pip("pyyaml")
pip("kaggle")

import yaml
from ultralytics import YOLO

BASE = Path(os.getcwd())
DATA = BASE / "datasets"
DATA.mkdir(exist_ok=True)

# ════════════════════════════════════════════════════════════
# DOWNLOAD FUNCTIONS
# ════════════════════════════════════════════════════════════

def download_roboflow(ds, api_key, dest):
    from roboflow import Roboflow
    print(f"\n📥 Roboflow: {ds['rf_workspace']}/{ds['rf_project']} v{ds['rf_version']}")
    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(ds["rf_workspace"]).project(ds["rf_project"])
        version = project.version(ds["rf_version"])
        version.download("yolov8", location=str(dest))
        print(f"✔ Downloaded → {dest}")
        return True
    except Exception as e:
        print(f"⚠ Roboflow failed: {e}")
        return False


def download_kaggle(ds, dest):
    print(f"\n📥 Kaggle: {ds['kaggle_owner']}/{ds['kaggle_dataset']}")
    try:
        dest.mkdir(parents=True, exist_ok=True)

        # FIX: use kaggle command directly (NOT python -m kaggle)
        subprocess.check_call([
            "kaggle", "datasets", "download",
            "-d", f"{ds['kaggle_owner']}/{ds['kaggle_dataset']}",
            "-p", str(dest),
            "--unzip"
        ])
        print(f"✔ Downloaded → {dest}")
        return True
    except Exception as e:
        print(f"⚠ Kaggle failed: {e}")
        return False


# ════════════════════════════════════════════════════════════
# YAML BUILDER (FIXED)
# ════════════════════════════════════════════════════════════

def discover_yaml(folder):
    for p in folder.rglob("data.yaml"):
        return p
    return None


def build_merged_yaml(downloaded, role, out_path):
    merged_train, merged_val = [], []
    all_classes, class_set = [], set()

    for folder in downloaded:
        yaml_path = discover_yaml(folder)

        if yaml_path is None:
            print(f"⚠ No data.yaml in {folder}")
            continue

        with open(yaml_path) as f:
            y = yaml.safe_load(f)

        base = yaml_path.parent

        for split, lst in [("train", merged_train), ("val", merged_val)]:
            raw = y.get(split, "")
            if isinstance(raw, str):
                p = (base / raw).resolve()
                if p.exists():
                    lst.append(str(p))

        names = y.get("names", [])
        if isinstance(names, dict):
            names = list(names.values())

        for n in names:
            if n not in class_set:
                class_set.add(n)
                all_classes.append(n)

    if not all_classes:
        print(f"❌ No valid classes found for {role}")
        return None, {}

    # 🔥 FIX: create directory before writing
    os.makedirs(out_path.parent, exist_ok=True)

    content = {
        "path": str(out_path.parent),
        "train": merged_train,
        "val": merged_val,
        "nc": len(all_classes),
        "names": all_classes,
    }

    with open(out_path, "w") as f:
        yaml.dump(content, f)

    print(f"📄 YAML created → {out_path}")
    return out_path, {c: i for i, c in enumerate(all_classes)}


# ════════════════════════════════════════════════════════════
# TRAIN
# ════════════════════════════════════════════════════════════

def train_model(yaml_path, name):
    print(f"\n🏋 Training → {name}")

    model = YOLO("yolov8n.pt")
    model.train(data=str(yaml_path), epochs=20, imgsz=640)

    best = Path(f"runs/detect/{name}/weights/best.pt")

    if best.exists():
        dest = BASE / f"{name}.pt"
        shutil.copy(best, dest)
        return dest

    return None


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rf-key", default="")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    DATASETS = [
        {
            "name": "helmet-violation-fyp",
            "role": "tvd",
            "rf_workspace": "final-year-project-cstuw",
            "rf_project": "helmet-violation",
            "rf_version": 2,
        },
        {
            "name": "rider-helmet-kaggle",
            "role": "helmet",
            "kaggle_owner": "aneesarom",
            "kaggle_dataset": "rider-with-helmet-without-helmet-number-plate",
        }
    ]

    tvd_folders, helmet_folders = [], []

    for ds in DATASETS:
        dest = DATA / ds["name"]

        if dest.exists():
            print(f"♻ Already exists: {ds['name']}")
        else:
            ok = False

            if "rf_workspace" in ds and args.rf_key:
                ok = download_roboflow(ds, args.rf_key, dest)

            if not ok and "kaggle_owner" in ds:
                ok = download_kaggle(ds, dest)

            if not ok:
                continue

        if ds["role"] == "tvd":
            tvd_folders.append(dest)
        else:
            helmet_folders.append(dest)

    tvd_yaml, _ = build_merged_yaml(
        tvd_folders, "tvd", DATA / "merged_tvd/data.yaml"
    )

    helmet_yaml, _ = build_merged_yaml(
        helmet_folders, "helmet", DATA / "merged_helmet/data.yaml"
    )

    if not args.skip_train:
        if tvd_yaml:
            train_model(tvd_yaml, "tvd_model_best")

        if helmet_yaml:
            train_model(helmet_yaml, "helmet_best")

    print("\n✅ DONE")


if __name__ == "__main__":
    main()