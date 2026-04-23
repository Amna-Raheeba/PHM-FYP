# ================================================================
# FILE    : notebooks/add_repair_actions.py
# PURPOSE : Phase 6 — Add Human Repair Actions
# INPUTS  : data/cf_raw.csv, data/cf_metrics.csv
# OUTPUT  : data/cf_with_repair.csv
# ================================================================

import os
import pandas as pd
import numpy as np

# ================================================================
# PATHS (same structure as your project)
# ================================================================
CF_RAW_FILE     = 'data/cf_raw.csv'
CF_METRICS_FILE = 'data/cf_metrics.csv'
OUTPUT_FILE     = 'data/cf_with_repair.csv'

print("\n[Phase 6] Loading data...")

cf_raw = pd.read_csv(CF_RAW_FILE)
metrics = pd.read_csv(CF_METRICS_FILE)

print(f"  CF raw rows     : {len(cf_raw)}")
print(f"  Metrics rows    : {len(metrics)}")

# ================================================================
# REPAIR ACTION DICTIONARY
# ================================================================
REPAIR_MAP = {
    'S_3'  : "Reduce engine load",
    'S_7'  : "Check cooling system",
    'S_11' : "Adjust fuel mixture",
}

def get_repair_action(sensor_name):
    clean_name = sensor_name.replace('_mean','').replace('_std','')
    return REPAIR_MAP.get(sensor_name, f"Inspect sensor {clean_name}")

# ================================================================
# DETECT FEATURE NAMES
# ================================================================
feature_names = [
    col.replace('orig_', '')
    for col in cf_raw.columns if col.startswith('orig_')
]

print(f"  Features detected: {len(feature_names)}")

# ================================================================
# MAIN LOGIC
# ================================================================
repair_actions_list = []

print("\nGenerating repair actions...")

for i, row in cf_raw.iterrows():

    changed_features = []

    for f in feature_names:
        orig_val = row[f'orig_{f}']
        cf_val   = row[f'cf_{f}']

        if abs(orig_val - cf_val) > 1e-6:
            changed_features.append(f)

    # Convert features → actions
    actions = [get_repair_action(f) for f in changed_features]

    # Remove duplicates
    actions = list(set(actions))

    # Combine into one string
    if len(actions) == 0:
        action_text = "No change needed"
    elif len(actions) == 1:
        action_text = actions[0]
    else:
        action_text = " and ".join(actions)

    repair_actions_list.append(action_text)

# ================================================================
# ADD TO METRICS
# ================================================================
metrics['repair_actions'] = repair_actions_list

# ================================================================
# SAVE
# ================================================================
metrics.to_csv(OUTPUT_FILE, index=False)

print(f"\n✅ Saved: {OUTPUT_FILE}")

# ================================================================
# SUMMARY
# ================================================================
print("\n================================================")
print("PHASE 6 SUMMARY")
print("================================================")
print(f"Total CFs processed : {len(metrics)}")

unique_actions = metrics['repair_actions'].nunique()
print(f"Unique actions      : {unique_actions}")

print("\nExample actions:")
print(metrics['repair_actions'].head(5).to_string(index=False))

print("================================================")
print("✅ PHASE 6 COMPLETE")
print("NEXT → Phase 8 (Visualization) or Phase 9 (Dashboard)")
print("================================================")