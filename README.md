# AI Traffic Violation Detector + Chatbot

## Quick Start (PowerShell)

1. **Generate Data:**
```
python generate_violations_json.py
python main_fixed.py  # Press 'q' to stop
```

2. **Filter & Index:**
```
python utils/filter_violations.py
python utils/search_index.py
```

3. **Dashboard:**
```
cd dashboard
python app.py
```
Open **http://127.0.0.1:5000** - Violations visible!

## Features
- **Detection**: YOLOv8 + DeepSort, 5 violation types.
- **Vehicle Search**: CLIP semantic "red honda car".
- **Dashboard**: Charts, table, evidence images.
- **Accuracy**: Dedup, cooldowns, custom model ready.

## Accurate Results
Violations logged with timestamps/images/vehicle_desc. Dashboard shows real-time stats/table.

**Test Query**: "Wrong Lane red car" → Filtered results.

Done!
