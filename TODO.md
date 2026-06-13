# AI Traffic Violation Detector - Correction TODO
## Status: Approved Plan - Step-by-Step Implementation

### Step 1: Create this TODO.md [✅ DONE]

### Step 2: Fix main_fixed.py → working main.py [✅ DONE]

### Step 3: Fix monitor.py
- [ ] Add proper exception handling/logging
- [ ] Standardize JSON schema
- [ ] Fix cooldown/track keys
- [ ] Test: python monitor.py

### Step 4: Standardize utils/save_violation.py [✅ DONE]

### Step 5: Update dashboard/app.py
- [ ] Handle new schema (violation_id, vehicle_desc)
- [ ] Test: streamlit run dashboard/app.py

### Step 6: Update run_all.bat & utils
- [ ] Point to fixed main.py
- [ ] Fix utils/filter_violations.py, search_index.py if needed
- [ ] Full test: run_all.bat

### Step 7: Final Validation & attempt_completion
- [ ] Verify violations.json schema
- [ ] Check evidence images/dashboard
- [ ] All code runs without errors
