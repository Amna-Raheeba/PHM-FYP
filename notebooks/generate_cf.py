# ================================================================
# FILE    : notebooks/generate_cf.py
# COMMAND : python notebooks/generate_cf.py
# RUN FROM: D:\PHM-FYP\
# ================================================================
# PURPOSE:
# Generate stable counterfactual explanations for failing engines
# using your trained lstm_augmented.keras model.
#
# INPUT:
#   - data/combined_with_failure.csv
#   - models/lstm_augmented.keras
#   - models/scaler.pkl
#
# OUTPUT:
#   - data/cf_raw.csv
#
# METHOD:
#   - Uses custom perturbation-based CF generation
#   - Fully compatible with your LSTM model
#   - No DiCE / No Alibi / No OmniXAI required
#   - Uses exact trained features
# ================================================================

import os
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from tensorflow.keras.models import load_model

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ================================================================
# CONFIGURATION
# ================================================================
DATA_FILE = "data/combined_with_failure.csv"
MODEL_FILE = "models/lstm_augmented.keras"
SCALER_FILE = "models/scaler.pkl"
OUTPUT_FILE = "data/cf_raw.csv"

SEQ_LEN = 30
FAILURE_THRESHOLD = 30
TOTAL_CFS = 3
MAX_ENGINES = 50
SEARCH_ITERATIONS = 300

np.random.seed(42)
tf.random.set_seed(42)

# ================================================================
# EXACT TRAINED FEATURES (FROM feature_cols.pkl)
# ================================================================
FEATURE_COLUMNS = [
    'setting_1',
    'setting_2',
    's_2',
    's_3',
    's_4',
    's_7',
    's_8',
    's_9',
    's_11',
    's_12',
    's_13',
    's_14',
    's_15',
    's_17',
    's_20',
    's_21'
]

# ================================================================
# PHASE 1
# ================================================================
print("=" * 70)
print("PHASE 1 — CUSTOM LSTM COUNTERFACTUAL GENERATOR")
print("=" * 70)


# ================================================================
# FUNCTION 1 — LOAD DATA + MODEL + SCALER
# ================================================================
def load_data_and_model():
    print("\n[Phase 2] Loading data, model, and scaler...")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Missing file: {DATA_FILE}")

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Missing model: {MODEL_FILE}")

    if not os.path.exists(SCALER_FILE):
        raise FileNotFoundError(f"Missing scaler: {SCALER_FILE}")

    df = pd.read_csv(DATA_FILE)

    missing_features = [f for f in FEATURE_COLUMNS if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    model = load_model(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    print(f"  Dataset shape     : {df.shape}")
    print(f"  Features used     : {len(FEATURE_COLUMNS)}")
    print(f"  Model loaded      : ✅")
    print(f"  Scaler loaded     : ✅")
    print(f"  Model input shape : {model.input_shape}")

    return df, model, scaler


# ================================================================
# FUNCTION 2 — FILTER FAILURE CASES
# ================================================================
def filter_failure_cases(df):
    print("\n[Phase 3] Filtering failure engines...")

    failing_df = df[df["failure"] == 1].copy()

    print(f"  Total samples     : {len(df)}")
    print(f"  Failure samples   : {len(failing_df)}")

    if len(failing_df) > MAX_ENGINES:
        failing_df = failing_df.head(MAX_ENGINES)

    failing_df.reset_index(drop=True, inplace=True)

    print(f"  Engines selected  : {len(failing_df)}")

    return failing_df


# ================================================================
# FUNCTION 3 — CREATE LSTM INPUT SEQUENCE
# ================================================================
def create_sequence(flat_sample):
    """
    Converts one flat sample into (1,30,16) shape
    by repeating current state over 30 timesteps.
    """
    seq = np.tile(flat_sample, (SEQ_LEN, 1))
    return seq.reshape(1, SEQ_LEN, len(FEATURE_COLUMNS)).astype(np.float32)


# ================================================================
# FUNCTION 4 — PREDICT RUL
# ================================================================
def predict_rul(model, flat_sample):
    seq = create_sequence(flat_sample)
    pred = model.predict(seq, verbose=0).flatten()[0]
    return float(pred)


# ================================================================
# FUNCTION 5 — GENERATE COUNTERFACTUALS
# ================================================================
def generate_counterfactuals(model, original_sample):
    cf_results = []

    original_pred = predict_rul(model, original_sample)

    for cf_num in range(TOTAL_CFS):

        best_candidate = original_sample.copy()
        best_pred = original_pred

        for _ in range(SEARCH_ITERATIONS):

            candidate = original_sample.copy()

            # Randomly change 1–3 features
            n_changes = np.random.randint(1, 4)

            changed_idx = np.random.choice(
                len(FEATURE_COLUMNS),
                size=n_changes,
                replace=False
            )

            for idx in changed_idx:

                perturbation = np.random.normal(
                    loc=0,
                    scale=0.10
                )

                candidate[idx] = np.clip(
                    candidate[idx] + perturbation,
                    0,
                    1
                )

            candidate_pred = predict_rul(model, candidate)

            # Keep healthier prediction
            if candidate_pred > best_pred:
                best_pred = candidate_pred
                best_candidate = candidate.copy()

        validity = 1 if best_pred > FAILURE_THRESHOLD else 0

        sparsity = int(
            np.sum(np.abs(best_candidate - original_sample) > 1e-6)
        )

        proximity = float(
            np.mean(np.abs(best_candidate - original_sample))
        )

        row = {
            "cf_number": cf_num + 1,
            "validity": validity,
            "proximity": round(proximity, 6),
            "sparsity": sparsity,
            "original_rul": round(original_pred, 4),
            "cf_predicted_rul": round(best_pred, 4)
        }

        # Save feature changes
        for feat, orig_val, cf_val in zip(
            FEATURE_COLUMNS,
            original_sample,
            best_candidate
        ):
            row[f"orig_{feat}"] = round(float(orig_val), 6)
            row[f"cf_{feat}"] = round(float(cf_val), 6)

        cf_results.append(row)

    return cf_results


# ================================================================
# FUNCTION 6 — SAVE RESULTS
# ================================================================
def save_results(results):
    print("\n[Phase 5] Saving results...")

    if len(results) == 0:
        print("⚠️ No counterfactuals generated.")
        return

    output_df = pd.DataFrame(results)
    output_df.to_csv(OUTPUT_FILE, index=False)

    print(f"  ✅ Saved: {OUTPUT_FILE}")


# ================================================================
# MAIN PIPELINE
# ================================================================
if __name__ == "__main__":

    # ------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------
    df, model, scaler = load_data_and_model()

    # ------------------------------------------------------------
    # Scale using original scaler
    # ------------------------------------------------------------
    scaled_features = scaler.transform(df[FEATURE_COLUMNS])

    scaled_df = df.copy()
    scaled_df[FEATURE_COLUMNS] = scaled_features

    # ------------------------------------------------------------
    # Phase 3
    # ------------------------------------------------------------
    failing_df = filter_failure_cases(scaled_df)

    # ------------------------------------------------------------
    # Phase 4
    # ------------------------------------------------------------
    print("\n[Phase 4] Generating counterfactuals...")

    all_results = []

    for idx in range(len(failing_df)):

        print(f"\n  Engine #{idx + 1}")

        original_sample = (
            failing_df.iloc[idx][FEATURE_COLUMNS]
            .values
            .astype(np.float32)
        )

        try:
            cf_results = generate_counterfactuals(
                model,
                original_sample
            )

            for row in cf_results:
                row["engine_position"] = idx + 1
                all_results.append(row)

                print(
                    f"    CF#{row['cf_number']} | "
                    f"RUL: {row['cf_predicted_rul']} | "
                    f"Proximity: {row['proximity']} | "
                    f"Sparsity: {row['sparsity']}"
                )

        except Exception as e:
            print(f"    ⚠️ Error: {str(e)}")

    # ------------------------------------------------------------
    # Phase 5
    # ------------------------------------------------------------
    save_results(all_results)

    # ------------------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("COUNTERFACTUAL GENERATION SUMMARY")
    print("=" * 70)
    print(f"Failure threshold   : RUL < {FAILURE_THRESHOLD}")
    print(f"CFs per engine      : {TOTAL_CFS}")
    print(f"Engines analyzed    : {len(failing_df)}")
    print(f"Total CFs generated : {len(all_results)}")
    print(f"Saved file          : {OUTPUT_FILE}")
    print("=" * 70)
    print("✅ GENERATE_CF.PY COMPLETE")
    print("NEXT → python notebooks/evaluate_cf.py")
    print("=" * 70)