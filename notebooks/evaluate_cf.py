import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


CF_FILE = "data/cf_raw.csv"
OUTPUT_METRICS = "data/cf_metrics.csv"

VALIDITY_PLOT = "notebooks/validity.png"
PROXIMITY_PLOT = "notebooks/proximity.png"
SPARSITY_PLOT = "notebooks/sparsity.png"
QUALITY_PLOT = "notebooks/cf_quality.png"

print("=" * 70)
print("PHASE 1 — COUNTERFACTUAL EVALUATION")
print("=" * 70)


def load_cf_data():
    print("\n[Phase 2] Loading counterfactual file...")

    if not os.path.exists(CF_FILE):
        raise FileNotFoundError(f"Missing file: {CF_FILE}")

    df = pd.read_csv(CF_FILE)

    print(f"  Loaded rows      : {len(df)}")
    print(f"  Columns detected : {len(df.columns)}")

    return df



def compute_diversity(df):
    cf_cols = [c for c in df.columns if c.startswith("cf_")]

    if len(cf_cols) == 0:
        return 0.0

    samples = df[cf_cols].values

    if len(samples) < 2:
        return 0.0

    distances = []

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            dist = np.mean(np.abs(samples[i] - samples[j]))
            distances.append(dist)

    return float(np.mean(distances))


def evaluate_metrics(df):
    print("\n[Phase 3] Evaluating metrics...")

    validity = df["validity"].mean()
    proximity = df["proximity"].mean()
    sparsity = df["sparsity"].mean()
    diversity = compute_diversity(df)

    metrics = {
        "validity_mean": round(validity, 4),
        "proximity_mean": round(proximity, 6),
        "sparsity_mean": round(sparsity, 4),
        "diversity_mean": round(diversity, 6),
        "total_counterfactuals": len(df),
    }

    print(f"  Validity   : {metrics['validity_mean']}")
    print(f"  Proximity  : {metrics['proximity_mean']}")
    print(f"  Sparsity   : {metrics['sparsity_mean']}")
    print(f"  Diversity  : {metrics['diversity_mean']}")

    return metrics


def save_metrics(metrics):
    print("\n[Phase 4] Saving metrics...")

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(OUTPUT_METRICS, index=False)

    print(f"   Saved: {OUTPUT_METRICS}")


def create_visualizations(df):
    print("\n[Phase 5] Creating visualizations...")

    sns.set_style("whitegrid")

    plt.figure(figsize=(6, 4))
    sns.countplot(x="validity", data=df, palette="viridis")
    plt.title("Counterfactual Validity")
    plt.xlabel("Validity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(VALIDITY_PLOT)
    plt.close()

 
    plt.figure(figsize=(7, 4))
    sns.histplot(df["proximity"], bins=20, kde=True, color="blue")
    plt.title("Counterfactual Proximity Distribution")
    plt.xlabel("Proximity")
    plt.tight_layout()
    plt.savefig(PROXIMITY_PLOT)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["sparsity"], bins=10, kde=True, color="green")
    plt.title("Counterfactual Sparsity Distribution")
    plt.xlabel("Sparsity")
    plt.tight_layout()
    plt.savefig(SPARSITY_PLOT)
    plt.close()

   
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.boxplot(y=df["proximity"], ax=axes[0], color="skyblue")
    axes[0].set_title("Proximity")

    sns.boxplot(y=df["sparsity"], ax=axes[1], color="lightgreen")
    axes[1].set_title("Sparsity")

    sns.boxplot(y=df["cf_predicted_rul"], ax=axes[2], color="salmon")
    axes[2].set_title("Predicted RUL")

    plt.tight_layout()
    plt.savefig(QUALITY_PLOT)
    plt.close()

    print("   Plots saved successfully")


if __name__ == "__main__":

  
    df = load_cf_data()

    metrics = evaluate_metrics(df)

    save_metrics(metrics)
    create_visualizations(df)

    print("\n" + "=" * 70)
    print("COUNTERFACTUAL EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total CFs        : {metrics['total_counterfactuals']}")
    print(f"Validity Mean    : {metrics['validity_mean']}")
    print(f"Proximity Mean   : {metrics['proximity_mean']}")
    print(f"Sparsity Mean    : {metrics['sparsity_mean']}")
    print(f"Diversity Mean   : {metrics['diversity_mean']}")
    print(f"Saved Metrics    : {OUTPUT_METRICS}")
    print("Generated Plots  :")
    print(f"   - {VALIDITY_PLOT}")
    print(f"   - {PROXIMITY_PLOT}")
    print(f"   - {SPARSITY_PLOT}")
    print(f"   - {QUALITY_PLOT}")
    print("=" * 70)
    print(" EVALUATE_CF.PY COMPLETE")
    print("=" * 70)