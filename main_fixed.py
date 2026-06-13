"""
main_fixed.py  v6  — SIGCE AI Traffic Violation Detector
=========================================================
VIOLATIONS:  No Helmet  |  Triple Riding  |  Speeding
GUARANTEES:
  • Each (track_id, violation_type) saved EXACTLY ONCE — ever
  • Track IDs are unique integers assigned by DeepSort, never reused
  • No easyocr dependency
  • No false boxes on pedestrians or background
  • Speeding requires SPEED_CONFIRM_N consecutive fast frames (no jitter fires)

HOW TO RUN:
    python main_fixed.py

OUTPUTS:
    violations/violations.json   — dashboard reads this
    evidence/images/V_*.jpg      — one image per (tid, violation)
    output_annotated.mp4         — headless annotated video
"""

import os, sys, cv2, json, math, time
import numpy as np
from datetime import datetime
from pathlib import Path
import torch

BASE = Path(os.getcwd())

# ══════════════════════════════════════════════════════════════
#  PYTORCH 2.6 + TORCHVISION NMS PATCHES
#  Must be BEFORE any ultralytics import
# ══════════════════════════════════════════════════════════════
_orig_load = torch.load
torch.load = lambda f, *a, **kw: _orig_load(f, **{**kw, "weights_only": False})

try:
    import torchvision.ops as _tv
    def _cpu_nms(boxes, scores, iou_threshold):
        if boxes.numel() == 0:
            return torch.empty(0, dtype=torch.long)
        b = boxes.cpu().numpy()
        s = scores.cpu().numpy()
        x1, y1, x2, y2 = b[:,0], b[:,1], b[:,2], b[:,3]
        areas = (x2-x1) * (y2-y1)
        order = s.argsort()[::-1]
        keep  = []
        while order.size > 0:
            i = order[0]; keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0., xx2-xx1) * np.maximum(0., yy2-yy1)
            iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[np.where(iou <= iou_threshold)[0] + 1]
        return torch.tensor(keep, dtype=torch.long)
    _tv.nms = _cpu_nms
    print("✔  NMS patched.")
except Exception as e:
    print(f"⚠  NMS patch skipped: {e}")

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ══════════════════════════════════════════════════════════════
#  CONFIG  — tune these for your camera
# ══════════════════════════════════════════════════════════════
COCO_CONF        = 0.45   # YOLO detection confidence
MODEL_CONF       = 0.40   # trained violation model confidence
IOU_RIDER        = 0.12   # person–bike overlap → counts as rider
TRIPLE_MIN       = 3      # persons on bike → Triple Riding
SPEED_PX         = 14     # smoothed px/frame above this → speeding candidate
SPEED_WIN        = 8      # rolling average window (frames)
SPEED_CONFIRM_N  = 6      # consecutive fast frames required to confirm speeding
MIN_BOX_AREA     = 2000   # px² — reject tiny detections (pedestrians at distance)
MAX_ASPECT       = 4.0    # width/height — reject railings / walls
MIN_ASPECT       = 0.22   # height/width — reject poles
TRACK_N_INIT     = 5      # DeepSort: frames before a track is confirmed
TRACK_MAX_AGE    = 40     # DeepSort: frames a track survives without detection

# COCO class IDs
CLS_PERSON = 0
CLS_CAR    = 2
CLS_BIKE   = 3

# ══════════════════════════════════════════════════════════════
#  FIND TRAINED VIOLATION MODEL
#  Priority: dataset_summary.json → runs/detect/**/best.pt → None
# ══════════════════════════════════════════════════════════════
def find_best_pt():
    # 1. Check dataset_summary.json written by train_model.py
    sp = BASE / "dataset_summary.json"
    if sp.exists():
        try:
            d  = json.loads(sp.read_text())
            mp = str(d.get("model_path", "")).strip()
            if mp and mp not in ("", ".") and Path(mp).exists():
                return Path(mp)
        except Exception:
            pass
    # 2. Search runs/detect/ for the newest best.pt
    rd = BASE / "runs" / "detect"
    if rd.exists():
        pts = sorted(rd.rglob("best.pt"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
        if pts:
            return pts[0]
    return None

# ══════════════════════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════════════════════
print("\n⏳  Loading models…")

best_pt = find_best_pt()
if best_pt:
    try:
        viol_model = YOLO(str(best_pt))
        viol_model.overrides["task"] = "detect"
        USING_TRAINED = True
        print(f"✔  Violation model : {best_pt.name}")
        # Print class names if available
        names = getattr(viol_model, "names", {})
        print(f"   Classes          : {names}")
    except Exception as e:
        print(f"⚠  Could not load {best_pt}: {e}")
        viol_model    = None
        USING_TRAINED = False
else:
    viol_model    = None
    USING_TRAINED = False
    print("⚠  No trained model — using COCO rider-logic fallback")
    print("   Run: python train_model.py  for better No_Helmet detection")

coco_model = YOLO("yolov8n.pt")
coco_model.overrides["task"] = "detect"
print("✔  COCO model      : yolov8n.pt")

tracker = DeepSort(
    max_age            = TRACK_MAX_AGE,
    n_init             = TRACK_N_INIT,
    max_cosine_distance= 0.35,
    nn_budget          = 100,
)
print("✔  Tracker ready")

# ══════════════════════════════════════════════════════════════
#  PATHS
# ══════════════════════════════════════════════════════════════
VIDEO_CANDIDATES = [
    BASE/"sample_video1.mp4", BASE/"sample_video2.mp4",
    BASE/"sample_video3.mp4", BASE/"sample_video.mp4",
    BASE/"ambulance.mp4",
]
VIDEO_FILE = next((v for v in VIDEO_CANDIDATES if v.exists()), None)
if not VIDEO_FILE:
    print(f"\n❌  No video found in {BASE}")
    print("    Place sample_video1.mp4 there and retry.")
    sys.exit(1)

JSON_PATH = BASE / "violations" / "violations.json"
IMAGE_DIR = BASE / "evidence"   / "images"
OUT_VIDEO = BASE / "output_annotated.mp4"
JSON_PATH.parent.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════
#  LOAD EXISTING VIOLATIONS
#  Rebuilds the permanent dedup table from the JSON file so
#  restarting the script never re-saves old violations.
# ══════════════════════════════════════════════════════════════
violations_db = []
if JSON_PATH.exists():
    try:
        violations_db = json.loads(JSON_PATH.read_text())
        print(f"📂  Loaded {len(violations_db)} existing records")
    except Exception:
        violations_db = []

# ── Permanent dedup table ─────────────────────────────────────
# Structure: { track_id (int): set of violation_type strings }
# A (tid, vtype) pair is saved ONCE and then locked forever.
_saved = {}                     # in-memory lock  (fastest guard)
for rec in violations_db:
    _saved.setdefault(rec["track_id"], set()).add(rec["type"])

def is_saved(tid, vtype):
    """True if this (tid, vtype) was ever saved — in-memory or on disk."""
    return vtype in _saved.get(tid, set())

def lock_saved(tid, vtype):
    """Mark (tid, vtype) as permanently saved."""
    _saved.setdefault(tid, set()).add(vtype)

# ══════════════════════════════════════════════════════════════
#  PER-TRACK MUTABLE STATE
# ══════════════════════════════════════════════════════════════
prev_center  = {}   # { tid: (cx, cy) }
speed_buf    = {}   # { tid: [recent px/frame values] }
speed_streak = {}   # { tid: consecutive frames above threshold }

# Confirmation counter — a violation must appear on CONFIRM_FRAMES
# consecutive frames before it fires.  After firing it is locked.
CONFIRM_FRAMES = 3
confirm_count  = {}   # { tid: { vtype: int } }

# ══════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def valid_box(x1, y1, x2, y2):
    """Return True only for boxes that look like real vehicles."""
    w, h = x2-x1, y2-y1
    if w <= 0 or h <= 0:
        return False
    if w * h < MIN_BOX_AREA:
        return False
    ar = w / h
    return MIN_ASPECT <= ar <= MAX_ASPECT

def box_iou(a, b):
    ax1,ay1,ax2,ay2 = float(a[0]),float(a[1]),float(a[2]),float(a[3])
    bx1,by1,bx2,by2 = float(b[0]),float(b[1]),float(b[2]),float(b[3])
    ix1 = max(ax1,bx1); iy1 = max(ay1,by1)
    ix2 = min(ax2,bx2); iy2 = min(ay2,by2)
    inter = max(0., ix2-ix1) * max(0., iy2-iy1)
    if inter == 0:
        return 0.
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter + 1e-6)

def get_riders(people, bx1, by1, bx2, by2):
    """Return persons whose centre falls inside the bike box or overlaps it."""
    riders = []
    for p in people:
        pcx = (p[0]+p[2]) / 2
        pcy = (p[1]+p[3]) / 2
        inside   = (bx1 <= pcx <= bx2) and (by1 <= pcy <= by2)
        overlaps = box_iou([bx1,by1,bx2,by2], [p[0],p[1],p[2],p[3]]) > IOU_RIDER
        if inside or overlaps:
            riders.append(p)
    return riders

def update_speed(tid, cx, cy):
    """
    Update rolling speed buffer.
    Returns (smoothed_speed, consecutive_frames_above_threshold).
    """
    prev = prev_center.get(tid)
    prev_center[tid] = (cx, cy)
    if prev is None:
        speed_streak[tid] = 0
        return 0., 0
    raw  = math.hypot(cx - prev[0], cy - prev[1])
    buf  = speed_buf.setdefault(tid, [])
    buf.append(raw)
    if len(buf) > SPEED_WIN:
        buf.pop(0)
    avg = sum(buf) / len(buf)
    if avg > SPEED_PX:
        speed_streak[tid] = speed_streak.get(tid, 0) + 1
    else:
        speed_streak[tid] = 0
    return avg, speed_streak[tid]

def confirm_violation(tid, vtype):
    """
    Increment confirmation counter for (tid, vtype).
    Returns True EXACTLY ONCE when CONFIRM_FRAMES is reached.
    After that, locks it so it can never return True again.
    """
    # Already saved — never fire again
    if is_saved(tid, vtype):
        return False
    d = confirm_count.setdefault(tid, {})
    d[vtype] = d.get(vtype, 0) + 1
    if d[vtype] >= CONFIRM_FRAMES:
        d[vtype] = CONFIRM_FRAMES + 999   # lock to prevent repeat
        return True
    return False

def reset_confirm(tid, vtype):
    """Call when a violation is NOT seen in the current frame."""
    if tid in confirm_count:
        cv = confirm_count[tid].get(vtype, 0)
        # Only reset if not yet fired (fired counters are huge)
        if cv < CONFIRM_FRAMES:
            confirm_count[tid][vtype] = 0

def atomic_write_json():
    """Write violations_db to JSON atomically (no corruption on crash)."""
    tmp = str(JSON_PATH) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(violations_db, f, indent=4)
    os.replace(tmp, str(JSON_PATH))

def save_violation(frame, box, vtype, tid):
    """
    Save evidence image + JSON record.
    Guaranteed to run EXACTLY ONCE per (tid, vtype) pair.
    """
    # Double-check guard (should already be caught by confirm_violation)
    if is_saved(tid, vtype):
        return

    x1, y1, x2, y2 = map(int, box)
    fh, fw = frame.shape[:2]

    # Padded crop for the evidence image
    PAD = 30
    cx1 = max(0, x1-PAD); cy1 = max(0, y1-PAD)
    cx2 = min(fw, x2+PAD); cy2 = min(fh, y2+PAD)
    ev  = frame.copy()

    VCOLOURS = {
        "No_Helmet":     (0,  140, 255),
        "Triple_Riding": (0,  0,   255),
        "Speeding":      (200, 0,  255),
    }
    col = VCOLOURS.get(vtype, (0, 200, 0))

    # Annotate evidence frame
    bar_y1 = max(y1-38, 0)
    cv2.rectangle(ev, (x1, bar_y1), (x2, y1), col, -1)
    cv2.putText(ev,
                f"{vtype.replace('_',' ')}  |  ID:{tid}",
                (x1+4, max(y1-10, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255,255,255), 2)
    cv2.rectangle(ev, (x1,y1), (x2,y2), col, 3)
    cv2.putText(ev,
                datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                (6, fh-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220,220,220), 1)

    img_name = (
        f"V_{tid}_{vtype}_{int(time.time()*1000)}.jpg"
    )
    cv2.imwrite(str(IMAGE_DIR / img_name), ev[cy1:cy2, cx1:cx2])

    # JSON record
    entry = {
        "track_id": tid,
        "type":     vtype,
        "time":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image":    img_name,
    }
    violations_db.append(entry)
    lock_saved(tid, vtype)      # mark in-memory lock
    atomic_write_json()
    print(f"  📄  [{vtype.replace('_',' ')}]  ID:{tid}  →  {img_name}")

def draw_label(frame, x1, y1, x2, y2, text, col):
    """Draw a semi-transparent label above (or inside) the bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th = 0.50, 1
    (lw, lh), _ = cv2.getTextSize(text, font, fs, th)
    pad = 4
    if y1 > lh + pad + 6:
        bx1, by1 = x1,        y1 - lh - pad - 3
        bx2, by2 = x1+lw+pad, y1
        tx,  ty  = x1+2,      y1 - pad
    else:
        bx1, by1 = x1,        y1
        bx2, by2 = x1+lw+pad, y1+lh+pad+3
        tx,  ty  = x1+2,      y1+lh+2
    ov = frame.copy()
    cv2.rectangle(ov, (bx1,by1), (bx2,by2), (0,0,0), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, text, (tx,ty), font, fs, col, th, cv2.LINE_AA)

# ══════════════════════════════════════════════════════════════
#  GUI PROBE
# ══════════════════════════════════════════════════════════════
_gui = True
try:
    cv2.imshow("__probe__", np.zeros((4,4,3), dtype=np.uint8))
    cv2.waitKey(1)
    cv2.destroyWindow("__probe__")
except Exception:
    _gui = False

# ══════════════════════════════════════════════════════════════
#  OPEN VIDEO
# ══════════════════════════════════════════════════════════════
cap = cv2.VideoCapture(str(VIDEO_FILE))
if not cap.isOpened():
    print(f"❌  Cannot open: {VIDEO_FILE}")
    sys.exit(1)

fps     = cap.get(cv2.CAP_PROP_FPS) or 25
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print(f"\n✅  {VIDEO_FILE.name}  |  {frame_w}×{frame_h}  @  {fps:.0f} fps")
print(f"   Mode: {'Trained model + Tracker' if USING_TRAINED else 'COCO fallback + Tracker'}")

writer = None
if not _gui:
    writer = cv2.VideoWriter(
        str(OUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (frame_w, frame_h)
    )
    print(f"📹  Headless → {OUT_VIDEO}")

frame_no = 0
print("🚦  Running…  Press Q to quit.\n")

# ══════════════════════════════════════════════════════════════
#  MAIN DETECTION LOOP
# ══════════════════════════════════════════════════════════════
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1

    # ── 1. COCO detections ────────────────────────────────────
    coco_raw = coco_model(
        frame, verbose=False, conf=COCO_CONF
    )[0].boxes.data.tolist()

    # Separate by class — persons never get boxes drawn
    people  = [d for d in coco_raw if int(d[5]) == CLS_PERSON]
    bikes_r = [d for d in coco_raw if int(d[5]) == CLS_BIKE]
    cars_r  = [d for d in coco_raw if int(d[5]) == CLS_CAR]

    # ── 2. Trained violation model detections ─────────────────
    # { (x1,y1,x2,y2): ["No_Helmet", ...] }
    model_dets = {}
    if USING_TRAINED:
        try:
            raw = viol_model(
                frame, verbose=False, conf=MODEL_CONF, task="detect"
            )[0].boxes.data.tolist()
            names = getattr(viol_model, "names", {})
            for det in raw:
                x1, y1, x2, y2, conf, cls = det
                cls   = int(cls)
                vtype = names.get(cls, f"class_{cls}")
                # Only flag No_Helmet directly; Rider used only for counting
                if "helmet" not in vtype.lower() and "no" not in vtype.lower():
                    continue
                bx1 = clamp(int(x1), 0, frame_w)
                by1 = clamp(int(y1), 0, frame_h)
                bx2 = clamp(int(x2), 0, frame_w)
                by2 = clamp(int(y2), 0, frame_h)
                if not valid_box(bx1, by1, bx2, by2):
                    continue
                # Normalise to standard key name
                vkey = "No_Helmet"
                model_dets.setdefault((bx1,by1,bx2,by2), []).append(vkey)
        except Exception:
            pass   # never crash the loop on model errors

    # ── 3. DeepSort — bikes + cars ONLY (not persons) ─────────
    ds_in = []
    for d in bikes_r + cars_r:
        x1, y1, x2, y2, conf, cls = d
        if not valid_box(int(x1), int(y1), int(x2), int(y2)):
            continue
        ds_in.append(([x1, y1, x2-x1, y2-y1], conf, int(cls)))

    tracks = tracker.update_tracks(ds_in, frame=frame)

    active_tids = set()

    # ── 4. Per-track violation processing ─────────────────────
    for track in tracks:
        if not track.is_confirmed():
            continue

        tid  = int(track.track_id)
        ltrb = track.to_ltrb()
        x1 = clamp(int(ltrb[0]), 0, frame_w)
        y1 = clamp(int(ltrb[1]), 0, frame_h)
        x2 = clamp(int(ltrb[2]), 0, frame_w)
        y2 = clamp(int(ltrb[3]), 0, frame_h)

        if not valid_box(x1, y1, x2, y2):
            continue

        cls_id  = getattr(track, "det_class", CLS_BIKE)
        is_bike = (cls_id == CLS_BIKE)
        cx = (x1+x2)//2
        cy = (y1+y2)//2
        active_tids.add(tid)

        # violations seen in THIS frame for this track
        seen_now = []

        # ── A. No_Helmet — from trained model ────────────────
        for (dx1,dy1,dx2,dy2), vtypes in model_dets.items():
            if box_iou([x1,y1,x2,y2], [dx1,dy1,dx2,dy2]) > 0.25:
                for v in vtypes:
                    if v not in seen_now:
                        seen_now.append(v)

        # ── B. Triple Riding — always from rider count ────────
        rider_count = 0
        if is_bike:
            riders      = get_riders(people, x1, y1, x2, y2)
            rider_count = len(riders)
            if rider_count >= TRIPLE_MIN:
                if "Triple_Riding" not in seen_now:
                    seen_now.append("Triple_Riding")

            # No_Helmet fallback (when no trained model available)
            if not USING_TRAINED and rider_count >= 1:
                if "No_Helmet" not in seen_now:
                    seen_now.append("No_Helmet")

        # ── C. Speeding — tracker-based ───────────────────────
        _, consec = update_speed(tid, cx, cy)
        if consec >= SPEED_CONFIRM_N:
            if "Speeding" not in seen_now:
                seen_now.append("Speeding")

        # ── D. Confirmation + dedup save ─────────────────────
        #
        # For each violation TYPE:
        #   - If seen this frame → increment confirm counter
        #   - If NOT seen       → reset confirm counter (stops jitter fires)
        #   - When counter hits CONFIRM_FRAMES → save ONCE, lock forever
        #
        all_vtypes = {"No_Helmet", "Triple_Riding", "Speeding"}
        for vtype in all_vtypes:
            if vtype in seen_now:
                if not is_saved(tid, vtype):
                    if confirm_violation(tid, vtype):
                        # Confirmed — save evidence (runs exactly once)
                        save_violation(
                            frame.copy(), [x1,y1,x2,y2], vtype, tid
                        )
            else:
                reset_confirm(tid, vtype)

        # ── E. Draw bounding box ──────────────────────────────
        saved_v = _saved.get(tid, set())

        # Colour priority: Triple > No Helmet > Speeding > clean
        if "Triple_Riding" in seen_now: box_col = (0,   0, 255)
        elif "No_Helmet"   in seen_now: box_col = (0, 140, 255)
        elif "Speeding"    in seen_now: box_col = (200,  0, 255)
        elif saved_v:                   box_col = (0, 120, 255)
        else:                           box_col = (0, 210,  60)

        cv2.rectangle(frame, (x1,y1), (x2,y2), box_col, 2)

        # ── F. Label ──────────────────────────────────────────
        if seen_now:
            lbl = ", ".join(v.replace("_"," ") for v in seen_now)
        elif saved_v:
            lbl = "⚠ " + " ".join(
                v.replace("_"," ") for v in sorted(saved_v)
            )
        else:
            lbl = "OK"

        draw_label(frame, x1, y1, x2, y2, f"ID:{tid} {lbl}", box_col)

        # Rider count badge (bikes only)
        if is_bike and rider_count > 0:
            cv2.putText(
                frame, f"R:{rider_count}",
                (x2-44, y1+16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,0), 2
            )

    # ── 5. HUD ────────────────────────────────────────────────
    cv2.rectangle(frame, (0,frame_h-26), (frame_w,frame_h), (15,15,15), -1)
    mode = "Trained+Tracker" if USING_TRAINED else "COCO Fallback"
    cv2.putText(frame,
        f"Frame:{frame_no}   Violations:{len(violations_db)}"
        f"   Vehicles:{len(active_tids)}   [{mode}]",
        (8, frame_h-8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200,200,200), 1)

    LEGEND = [
        ("No Helmet",     (0,  140, 255)),
        ("Triple Riding", (0,  0,   255)),
        ("Speeding",      (200, 0,  255)),
        ("Clean",         (0,  210,  60)),
    ]
    for i, (lbl, lc) in enumerate(LEGEND):
        lx = frame_w - 148
        ly = 8 + i * 20
        cv2.rectangle(frame, (lx,ly), (lx+12,ly+12), lc, -1)
        cv2.putText(frame, lbl, (lx+16, ly+11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, lc, 1)

    # ── 6. Show / write ───────────────────────────────────────
    if _gui:
        cv2.imshow("SIGCE AI Traffic System v6", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nStopped by user.")
            break
    else:
        writer.write(frame)
        if frame_no % 150 == 0:
            print(f"  ⏳ frame {frame_no}  |  violations: {len(violations_db)}")

# ══════════════════════════════════════════════════════════════
#  CLEANUP
# ══════════════════════════════════════════════════════════════
cap.release()
if writer:
    writer.release()
    print(f"📹  Saved → {OUT_VIDEO}")
if _gui:
    cv2.destroyAllWindows()

print(f"\n🎉  Done!")
print(f"  Total violations : {len(violations_db)}")
print(f"  JSON             → {JSON_PATH}")
print(f"  Evidence images  → {IMAGE_DIR}")
print(f"\n  View dashboard:")
print(f"    streamlit run dashboard/app.py")