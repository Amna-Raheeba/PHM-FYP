# ================================================================
# FILE    : notebooks/visualize_cf.py
# COMMAND : python notebooks/visualize_cf.py
# RUN FROM: D:\PHM-FYP\
# ================================================================
# PURPOSE:
# Visualize counterfactual explanations from custom LSTM CF generator
#
# INPUT:
#   - data/cf_raw.csv
#
# OUTPUT:
#   - notebooks/before_after_1.png
#   - notebooks/before_after_2.png
#   - notebooks/before_after_3.png
#   - notebooks/before_after_4.png
#   - notebooks/feature_frequency.png
#
# VISUALS:
#   - Before vs After sensor changes
#   - Most frequently changed features
# ================================================================

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ================================================================
# CONFIG
# ================================================================
CF_FILE = "data/cf_raw.csv"

BEFORE_AFTER_FILES = [
    "notebooks/before_after_1.png",
    "notebooks/before_after_2.png",
    "notebooks/before_after_3.png",
    "notebooks/before_after_4.png",
]

FEATURE_FREQ_FILE = "notebooks/feature_frequency.png"

# ================================================================
# PHASE 1
# ================================================================
print("=" * 70)
print("PHASE 1 — COUNTERFACTUAL VISUALIZATION")
print("=" * 70)

# ================================================================
# LOAD DATA
# ================================================================
def load_cf_data():
    print("\n[Phase 2] Loading counterfactual data...")

    if not os.path.exists(CF_FILE):
        raise FileNotFoundError(f"Missing file: {CF_FILE}")

    df = pd.read_csv(CF_FILE)

    print(f"  Loaded rows      : {len(df)}")
    print(f"  Columns detected : {len(df.columns)}")

    return df

# ================================================================
# FEATURE PAIRS
# ================================================================
def get_feature_pairs(df):
    features = []

    for col in df.columns:
        if col.startswith("orig_"):
            base = col.replace("orig_", "")
            cf_col = f"cf_{base}"

            if cf_col in df.columns:
                features.append((base, col, cf_col))

    return features

# ================================================================
# BEFORE/AFTER VISUALIZATION
# ================================================================
def create_before_after_plots(df, feature_pairs):
    print("\n[Phase 3] Creating before/after plots...")

    top_features = feature_pairs[:4]

    for idx, (feature, orig_col, cf_col) in enumerate(top_features):
        plt.figure(figsize=(8, 5))

        sample = df.sample(min(20, len(df)), random_state=42)

        x = np.arange(len(sample))

        plt.plot(x, sample[orig_col], label="Original", marker="o")
        plt.plot(x, sample[cf_col], label="Counterfactual", marker="s")

        plt.title(f"{feature} — Original vs Counterfactual")
        plt.xlabel("Sample Index")
        plt.ylabel(feature)
        plt.legend()
        plt.tight_layout()

        output_path = BEFORE_AFTER_FILES[idx]
        plt.savefig(output_path)
        plt.close()

        print(f"  ✅ Saved: {output_path}")

# ================================================================
# FEATURE CHANGE FREQUENCY
# ================================================================
def create_feature_frequency_plot(df, feature_pairs):
    print("\n[Phase 4] Creating feature frequency plot...")

    change_counts = {}

    for feature, orig_col, cf_col in feature_pairs:
        changed = np.sum(np.abs(df[orig_col] - df[cf_col]) > 1e-6)
        change_counts[feature] = changed

    freq_df = pd.DataFrame({
        "feature": list(change_counts.keys()),
        "changes": list(change_counts.values())
    })

    freq_df = freq_df.sort_values("changes", ascending=False)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=freq_df,
        x="changes",
        y="feature",
        palette="viridis"
    )

    plt.title("Feature Change Frequency Across Counterfactuals")
    plt.xlabel("Number of Changes")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(FEATURE_FREQ_FILE)
    plt.close()

    print(f"  ✅ Saved: {FEATURE_FREQ_FILE}")

# ================================================================
# SUMMARY TABLE
# ================================================================
def print_summary(df):
    print("\n[Phase 5] Visualization Summary...")

    avg_proximity = round(df["proximity"].mean(), 6)
    avg_sparsity = round(df["sparsity"].mean(), 4)
    avg_validity = round(df["validity"].mean(), 4)

    print(f"  Total CFs        : {len(df)}")
    print(f"  Avg Validity     : {avg_validity}")
    print(f"  Avg Proximity    : {avg_proximity}")
    print(f"  Avg Sparsity     : {avg_sparsity}")

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":

    # ------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------
    df = load_cf_data()

    # ------------------------------------------------------------
    # Detect Features
    # ------------------------------------------------------------
    feature_pairs = get_feature_pairs(df)

    if len(feature_pairs) == 0:
        raise ValueError("No original/counterfactual feature pairs found.")

    print(f"  Features detected: {len(feature_pairs)}")

    # ------------------------------------------------------------
    # Phase 3
    # ------------------------------------------------------------
    create_before_after_plots(df, feature_pairs)

    # ------------------------------------------------------------
    # Phase 4
    # ------------------------------------------------------------
    create_feature_frequency_plot(df, feature_pairs)

    # ------------------------------------------------------------
    # Phase 5
    # ------------------------------------------------------------
    print_summary(df)

    # ------------------------------------------------------------
    # Final Summary
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("COUNTERFACTUAL VISUALIZATION SUMMARY")
    print("=" * 70)
    print(f"Total CFs visualized : {len(df)}")
    print("Generated files      :")

    for file in BEFORE_AFTER_FILES:
        print(f"   - {file}")

    print(f"   - {FEATURE_FREQ_FILE}")

    print("=" * 70)
    print("✅ VISUALIZE_CF.PY COMPLETE")
    print("PROJECT PIPELINE COMPLETE")
    print("=" * 70)