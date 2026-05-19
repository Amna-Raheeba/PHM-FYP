# ================================================================
# FILE    : notebooks/add_repair_actions.py
# COMMAND : python notebooks/add_repair_actions.py
# RUN FROM: D:\PHM-FYP\
# ================================================================
# PURPOSE:
# Add repair action recommendations to generated counterfactuals
#
# INPUT:
#   - data/cf_raw.csv
#
# OUTPUT:
#   - data/cf_with_repair.csv
#
# DESCRIPTION:
#   Detect changed sensors between original and CF
#   Map sensor changes to maintenance recommendations
#   Append repair_actions column
# ================================================================

import os
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

# ================================================================
# CONFIG
# ================================================================
CF_RAW_FILE = "data/cf_raw.csv"
OUTPUT_FILE = "data/cf_with_repair.csv"

CHANGE_THRESHOLD = 1e-6

# ================================================================
# REPAIR ACTION MAP
# ================================================================
REPAIR_ACTIONS = {
    "setting_1": "Adjust operational setting",
    "setting_2": "Optimize operating conditions",
    "s_2": "Inspect compressor efficiency",
    "s_3": "Reduce engine load",
    "s_4": "Inspect turbine performance",
    "s_7": "Check cooling system",
    "s_8": "Inspect pressure system",
    "s_9": "Check fuel delivery system",
    "s_11": "Adjust fuel mixture",
    "s_12": "Inspect airflow system",
    "s_13": "Check combustion stability",
    "s_14": "Inspect thermal conditions",
    "s_15": "Check lubrication system",
    "s_17": "Inspect exhaust system",
    "s_20": "Check vibration levels",
    "s_21": "Inspect overall engine health",
}

# ================================================================
# PHASE 1
# ================================================================
print("=" * 70)
print("PHASE 1 — ADD REPAIR ACTIONS TO COUNTERFACTUALS")
print("=" * 70)

# ================================================================
# LOAD FILE
# ================================================================
def load_data():
    print("\n[Phase 2] Loading files...")

    if not os.path.exists(CF_RAW_FILE):
        raise FileNotFoundError(f"Missing file: {CF_RAW_FILE}")

    cf_raw = pd.read_csv(CF_RAW_FILE)

    print(f"  CF Raw rows      : {len(cf_raw)}")
    print(f"  Columns detected : {len(cf_raw.columns)}")

    return cf_raw

# ================================================================
# DETECT CHANGED FEATURES
# ================================================================
def detect_changed_features(row):
    changed_features = []

    for col in row.index:
        if col.startswith("orig_"):
            feature = col.replace("orig_", "")
            cf_col = f"cf_{feature}"

            if cf_col in row.index:
                orig_val = row[col]
                cf_val = row[cf_col]

                if pd.notna(orig_val) and pd.notna(cf_val):
                    if abs(orig_val - cf_val) > CHANGE_THRESHOLD:
                        changed_features.append(feature)

    return changed_features

# ================================================================
# MAP FEATURES TO REPAIR ACTIONS
# ================================================================
def generate_repair_actions(changed_features):
    actions = []

    for feature in changed_features:
        action = REPAIR_ACTIONS.get(
            feature,
            f"Inspect {feature}"
        )

        if action not in actions:
            actions.append(action)

    if not actions:
        return "No repair action needed"

    return " and ".join(actions)

# ================================================================
# PROCESS ALL COUNTERFACTUALS
# ================================================================
def enrich_with_repairs(cf_raw):
    print("\n[Phase 3] Generating repair actions...")

    repair_actions_list = []
    changed_features_list = []

    for idx, row in cf_raw.iterrows():
        changed_features = detect_changed_features(row)
        repair_actions = generate_repair_actions(changed_features)

        repair_actions_list.append(repair_actions)
        changed_features_list.append(", ".join(changed_features))

        print(
            f"  CF #{idx + 1}: "
            f"{len(changed_features)} feature(s) changed -> "
            f"{repair_actions}"
        )

    enriched_df = cf_raw.copy()
    enriched_df["changed_features"] = changed_features_list
    enriched_df["repair_actions"] = repair_actions_list

    return enriched_df

# ================================================================
# SAVE OUTPUT
# ================================================================
def save_output(df):
    print("\n[Phase 4] Saving enriched file...")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"  ✅ Saved: {OUTPUT_FILE}")

# ================================================================
# SUMMARY
# ================================================================
def print_summary(df):
    print("\n" + "=" * 70)
    print("COUNTERFACTUAL REPAIR ACTION SUMMARY")
    print("=" * 70)

    print(f"Total counterfactuals : {len(df)}")

    unique_actions = df["repair_actions"].nunique()
    print(f"Unique repair plans   : {unique_actions}")

    avg_changes = df["changed_features"].apply(
        lambda x: len([f for f in str(x).split(",") if f.strip()]) if pd.notna(x) else 0
    ).mean()

    print(f"Avg changed features  : {round(avg_changes, 2)}")

    print(f"Saved output          : {OUTPUT_FILE}")

    print("=" * 70)
    print("✅ ADD_REPAIR_ACTIONS.PY COMPLETE")
    print("=" * 70)

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":

    # ------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------
    cf_raw = load_data()

    # ------------------------------------------------------------
    # Phase 3
    # ------------------------------------------------------------
    enriched_df = enrich_with_repairs(cf_raw)

    # ------------------------------------------------------------
    # Phase 4
    # ------------------------------------------------------------
    save_output(enriched_df)

    # ------------------------------------------------------------
    # Phase 5
    # ------------------------------------------------------------
    print_summary(enriched_df)