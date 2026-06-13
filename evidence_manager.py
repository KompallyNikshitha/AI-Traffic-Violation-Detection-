import os, json, base64
from pathlib import Path
from datetime import datetime
from collections import Counter
from typing import Optional   # ✅ FIX

BASE = Path(__file__).resolve().parent
EVIDENCE_ROOT = BASE / "evidence"
IMAGES_DIR = EVIDENCE_ROOT / "images"
JSON_PATH = BASE / "violations" / "violations.json"
DASHBOARD_HTML = BASE / "dashboard.html"

# ✅ FIXED FUNCTION
def find_image(img_name: str) -> Optional[Path]:
    if not img_name:
        return None

    p = IMAGES_DIR / img_name
    if p.exists():
        return p

    for f in EVIDENCE_ROOT.rglob(img_name):
        if f.is_file():
            return f
    return None

def img_to_b64(img_name: str):
    p = find_image(img_name)
    if not p:
        return ""
    return base64.b64encode(open(p,"rb").read()).decode()

def load():
    if not JSON_PATH.exists():
        return []
    return json.load(open(JSON_PATH))

def build_dashboard(data):
    html = "<h1>Traffic Violations</h1><hr>"

    for r in data:
        img = img_to_b64(r["image"])
        html += f"<div style='margin-bottom:20px'>"
        if img:
            html += f"<img width=300 src='data:image/jpeg;base64,{img}'><br>"
        html += f"{r['type']} | ID:{r['track_id']} | {r['time']}"
        html += "</div>"

    open(DASHBOARD_HTML,"w").write(html)
    print("Dashboard created")

def main():
    data = load()
    print(f"{len(data)} records loaded")
    build_dashboard(data)

if __name__ == "__main__":
    main()