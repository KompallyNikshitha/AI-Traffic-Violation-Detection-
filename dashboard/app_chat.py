from flask import Flask, render_template, send_from_directory, jsonify, request
import json
import os
import faiss
import torch
import open_clip
from PIL import Image
import numpy as np
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from utils.search_index import SearchIndex  # Reuse index logic

BASE_PATH = os.getcwd()
JSON_PATH = os.path.join(BASE_PATH, "violations", "violations.json")
IMAGE_DIR = os.path.join(BASE_PATH, "evidence", "images")
INDEX_PATH = os.path.join(BASE_PATH, "utils", "faiss_index.bin")
METADATA_PATH = os.path.join(BASE_PATH, "utils", "index_metadata.json")

app = Flask(__name__)

# Load or build index
index = None
metadata = []
def load_index():
    global index, metadata
    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
        print("Loaded FAISS index")
    else:
        si = SearchIndex()
        si.build()
        load_index()

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='laion2b_s34b_b88k')
model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

def load_violations():
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r") as f:
            try:
                data = json.load(f)
                seen = set()
                unique = []
                for v in data:
                    vid = v.get('violation_id')
                    if vid and vid not in seen:
                        seen.add(vid)
                        unique.append(v)
                    elif not vid:
                        unique.append(v)
                return unique
            except Exception:
                return []
    return []

def embed_query(query: str):
    text_token = open_clip.tokenize([query]).to(device)
    with torch.no_grad():
        text_embed = model.encode_text(text_token)
        text_embed /= text_embed.norm(dim=-1, keepdim=True)
    return text_embed.cpu().numpy().flatten().astype('float32')

@app.route("/images/<filename>")
def images(filename):
    return send_from_directory(IMAGE_DIR, filename)

@app.route("/video")
def video():
    return send_from_directory(BASE_PATH, "sample_video1.mp4")

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json
    query = data.get("query", "").lower()
    top_k = data.get("top_k", 5)
    
    if index is None or len(metadata) == 0:
        load_index()
    
    if index is None:
        return jsonify({"error": "No index available. Run utils/search_index.py first.", "results": []})
    
    query_embed = embed_query(query)
    scores, indices = index.search(np.array([query_embed]), top_k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata):
            viol = metadata[idx]['violation']
            results.append({
                "score": float(scores[0][i]),
                "violation": viol
            })
    
    return jsonify({"query": query, "top_k": top_k, "results": results})

@app.route("/api/violations")
def api_violations():
    data = load_violations()
    v_type = request.args.get("type", "")
    search = request.args.get("search", "").lower()
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 12))

    if v_type:
        data = [v for v in data if v.get("violation_type") == v_type]
    if search:
        data = [v for v in data
                if search in str(v.get("track_id", "")).lower()
                or search in v.get("violation_type", "").lower()
                or search in v.get("vehicle_desc", "").lower()  # New field
                or search in v.get("timestamp", "").lower()]

    data = data[::-1]  
    total = len(data)
    start = (page - 1) * per_page
    return jsonify({
        "total": total,
        "page": page,
        "per_page": per_page,
        "violations": data[start: start + per_page],
    })

@app.route("/api/stats")
def api_stats():
    data = load_violations()
    now = datetime.now()

    total = len(data)
    today_count = sum(1 for v in data
                      if v.get("timestamp", "").startswith(now.strftime("%Y-%m-%d")))
    type_counts = Counter(v.get("violation_type", "Unknown") for v in data)
    track_counts = Counter(v.get("track_id") for v in data)
    top_offenders = [{"track_id": k, "count": c}
                     for k, c in track_counts.most_common(5)]

    hourly = defaultdict(int)
    cutoff = now - timedelta(hours=24)
    for v in data:
        try:
            ts = datetime.strptime(v["timestamp"], "%Y-%m-%d %H:%M:%S")
            if ts >= cutoff:
                hourly[ts.strftime("%H:00")] += 1
        except:
            pass

    daily = defaultdict(int)
    for v in data:
        try:
            day = v["timestamp"][:10]
            daily[day] += 1
        except:
            pass
    daily_trend = [{"date": d, "count": c} for d, c in sorted(daily.items())[-7:]]

    return jsonify({
        "total": total,
        "today": today_count,
        "type_counts": dict(type_counts),
        "top_offenders": top_offenders,
        "hourly": dict(hourly),
        "daily_trend": daily_trend,
    })

@app.route("/api/violation/<int:track_id>")
def api_violation_detail(track_id):
    data = load_violations()
    records = [v for v in data if v.get("track_id") == track_id]
    return jsonify(records[::-1])

@app.route("/")
def index():
    return render_template("index.html")

if __name__ == "__main__":
    load_index()
    app.run(debug=True, port=5000)

