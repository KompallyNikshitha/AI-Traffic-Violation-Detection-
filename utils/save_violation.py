import json
import os
from datetime import datetime
from utils.vehicle_classifier import get_vehicle_desc
import uuid

def save_violation(image_path, violation_type, track_id=0, vehicle_type='unknown', confidence=0.5):
    """
    Save violation with standardized schema
    """
    violations_path = "violations/violations.json"
    os.makedirs(os.path.dirname(violations_path), exist_ok=True)
    
    # Load existing
    data = []
    if os.path.exists(violations_path):
        try:
            with open(violations_path, 'r') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            data = []
    
    # Vehicle desc
    vehicle_desc = get_vehicle_desc(image_path)
    
    entry = {
        "violation_id": str(uuid.uuid4()),
        "track_id": track_id,
        "violation": violation_type,
        "timestamp": datetime.now().isoformat(),
        "confidence": confidence,
        "image_path": image_path,
        "vehicle_type": vehicle_type,
        "vehicle_desc": vehicle_desc
    }
    
    # Dedupe by violation_id
    if not any(v.get("violation_id") == entry["violation_id"] for v in data):
        data.append(entry)
        with open(violations_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        print(f"✅ Saved {violation_type} ID:{track_id} -> {os.path.basename(image_path)}")
    else:
        print(f"⚠ Duplicate {violation_type} skipped")
