import json
import os
from datetime import datetime
from collections import Counter

BASE_PATH = os.getcwd()
JSON_PATH = os.path.join(BASE_PATH, "violations", "violations.json")
FILTERED_JSON = os.path.join(BASE_PATH, "violations", "filtered_violations.json")

def filter_violations():
    """Filter duplicates and false violations - handles new fields like vehicle_desc"""
    if not os.path.exists(JSON_PATH):
        return []
    
    with open(JSON_PATH, "r") as f:
        violations = json.load(f)
    
    filtered = []
    
    # Group by track_id + violation_type (vehicle_desc may vary but take latest)
    by_track_viol = {}
    for v in violations:
        key = (v.get("track_id"), v.get("violation_type", ""))
        v_desc = v.get("vehicle_desc", "unknown")  # Safe get
        if key not in by_track_viol:
            by_track_viol[key] = []
        by_track_viol[key].append(v)
    
    for key, events in by_track_viol.items():
        # Take latest per track+violation
        latest = max(events, key=lambda x: x.get("frame", 0))
        filtered.append(latest)
    
    # Sort by frame desc
    filtered.sort(key=lambda x: x.get("frame", 0), reverse=True)
    
    # Save filtered
    with open(FILTERED_JSON, "w") as f:
        json.dump(filtered, f, indent=4)
    
    print(f"✅ Filtered {len(violations)} → {len(filtered)} unique violations")
    return filtered

if __name__ == "__main__":
    filter_violations()

