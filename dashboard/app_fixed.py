from flask import Flask, render_template, send_from_directory, jsonify, request
import json
import os
from datetime import datetime, timedelta
from collections import Counter, defaultdict

BASE_PATH = os.getcwd()
JSON_PATH = os.path.join(BASE_PATH, "violations", "violations.json")
IMAGE_DIR = os.path.join(BASE_PATH, "evidence", "images")

app = Flask(__name__)

# ── helpers ──────────────────────────────────────────────────────────────────

def load_violations():
    filtered_path = os.path.join("..", "violations", "filtered_violations.json")
    if os.path.exists(filtered_path):
        with open(filtered_path, "r") as f:
            try:
                return json.load(f)
            except Exception:
                pass
    # Fallback to raw
    json_path = os.path.join("..", "violations", "violations.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            try:
                return json.load(f)
            except Exception:
                return []
    return []

# ── static file routes ────────────────────────────────────────────────────────

@app.route("/images/<filename>")
def images(filename):
    image_dir = os.path.join("..", "evidence", "images")
    if os.path.exists(os.path.join(image_dir, filename)):
        return send_from_directory(image_dir, filename)
    return "Image not found", 404

@app.route("/video")
def video():
    video_path = os.path.join("..", "sample_video1.mp4")  # from dashboard to root
    return send_from_directory("..", "sample_video1.mp4")

# ── API endpoints (consumed by the dashboard JS) ─────────────────────────────

@app.route("/api/violations")
def api_violations():
    """Return filtered, paginated violation records."""
    data        = load_violations()
    v_type      = request.args.get("type", "")
    search      = request.args.get("search", "").lower()
    page        = int(request.args.get("page", 1))
    per_page    = int(request.args.get("per_page", 12))

    if v_type:
        data = [v for v in data if v.get("violation_type") == v_type]
    if search:
        data = [v for v in data
                if search in str(v.get("track_id", "")).lower()
                or search in v.get("violation_type", "").lower()
                or search in v.get("timestamp", "").lower()]

    data = data[::-1]  # newest first
    total = len(data)
    start = (page - 1) * per_page
    return jsonify({
        "total":      total,
        "page":       page,
        "per_page":   per_page,
        "violations": data[start: start + per_page],
    })

@app.route("/api/stats")
def api_stats():
    """Summary statistics for the overview cards and charts."""
    data = load_violations()
    now  = datetime.now()

    total        = len(data)
    today_count  = sum(1 for v in data
                       if v.get("timestamp", "").startswith(now.strftime("%Y-%m-%d")))
    type_counts  = Counter(v.get("violation_type", "Unknown") for v in data)
    track_counts = Counter(v.get("track_id") for v in data)
    top_offenders = [{"track_id": k, "count": c}
                     for k, c in track_counts.most_common(5)]

    # Hourly distribution for the last 24 h
    hourly = defaultdict(int)
    cutoff = now - timedelta(hours=24)
    for v in data:
        try:
            ts = datetime.strptime(v["timestamp"], "%Y-%m-%d %H:%M:%S")
            if ts >= cutoff:
                hourly[ts.strftime("%H:00")] += 1
        except Exception:
            pass

    # Daily trend for the last 7 days
    daily = defaultdict(int)
    for v in data:
        try:
            day = v["timestamp"][:10]
            daily[day] += 1
        except Exception:
            pass
    daily_trend = [{"date": d, "count": c}
                   for d, c in sorted(daily.items())[-7:]]

    return jsonify({
        "total":        total,
        "today":        today_count,
        "type_counts":  dict(type_counts),
        "top_offenders": top_offenders,
        "hourly":       dict(hourly),
        "daily_trend":  daily_trend,
    })

@app.route("/api/violation/<int:track_id>")
def api_violation_detail(track_id):
    """All violations for a specific track id."""
    data = load_violations()
    records = [v for v in data if v.get("track_id") == track_id]
    return jsonify(records[::-1])

# ── main page ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", violations=load_violations())

if __name__ == "__main__":
    app.run(debug=True, port=5000)
