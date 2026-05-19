# ============================================================
# FILE: 02_preprocessing.py
# FOLDER: PHM_FYP/notebooks/
# PURPOSE: Normalize sensor data, remove useless sensors,
#          and create sequence windows for the LSTM model.
# RUN IN: VS Code terminal
# COMMAND: python notebooks/02_preprocessing.py
# FIX APPLIED: Now also saves engine_ids.npy and
#              engine_ids_flat.npy alongside sequences.
#              Scripts 03, 04, 05 use these to split by
#              engine instead of by random window.
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

print("Loading processed data...")
train     = pd.read_csv('data/train_FD001_clean.csv')
test      = pd.read_csv('data/test_FD001_clean.csv')
rul_truth = pd.read_csv('data/rul_truth.csv')

# ============================================================
# STEP 1: DEFINE WHICH SENSORS TO KEEP
# WHY: Constant sensors (no variance) don't help the model learn.
#      These specific sensors are flat in FD-001 (verified by std < 0.01).
# ============================================================

SENSORS_TO_DROP  = ['s_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19']
SETTINGS_TO_DROP = ['setting_3']

FEATURE_COLS = (
    ['setting_1', 'setting_2']
    + [f's_{i}' for i in range(1, 22) if f's_{i}' not in SENSORS_TO_DROP]
)

print(f"Features to use ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# ============================================================
# STEP 2: NORMALIZE SENSOR VALUES (MinMax Scaling)
# IMPORTANT: Fit scaler ONLY on training data.
#            Then apply the SAME scaler to test data.
#            (Never fit on test data — that would be data leakage!)
# ============================================================

scaler = MinMaxScaler(feature_range=(0, 1))
train[FEATURE_COLS] = scaler.fit_transform(train[FEATURE_COLS])
test[FEATURE_COLS]  = scaler.transform(test[FEATURE_COLS])

print("✅ Data normalized to range [0, 1]")

os.makedirs('models', exist_ok=True)
joblib.dump(scaler,       'models/scaler.pkl')
joblib.dump(FEATURE_COLS, 'models/feature_cols.pkl')
print("✅ Scaler saved: models/scaler.pkl")

# ============================================================
# STEP 3: CREATE SEQUENCE WINDOWS FOR LSTM
#
# FIX APPLIED HERE:
#   create_sequences() now also returns engine_ids — which engine
#   each window belongs to. This lets Script 04 split by whole
#   engines for validation instead of splitting random windows.
#
#   WHY THIS MATTERS:
#   Consecutive windows share 29/30 cycles. Random split puts
#   Window 5 of Engine 1 in training and Window 6 of Engine 1
#   in validation — they are almost identical. Engine-based split
#   holds out 20 COMPLETE engines for validation — true separation.
# ============================================================

SEQUENCE_LENGTH = 30

def create_sequences(df, feature_cols, seq_len):
    """
    Creates sliding window sequences from time-series data.
    Also returns engine_ids — which engine each window came from.

    Returns:
        X          — shape (n_windows, seq_len, n_features)
        y          — shape (n_windows,)
        engine_ids — shape (n_windows,)   ← NEW
    """
    X_list   = []
    y_list   = []
    eng_list = []   # ← NEW

    for unit in sorted(df['unit_nr'].unique()):
        engine_data = df[df['unit_nr'] == unit].sort_values('time_cycles')
        features    = engine_data[feature_cols].values
        rul_vals    = engine_data['RUL'].values

        for i in range(len(features) - seq_len + 1):
            X_list.append(features[i : i + seq_len])
            y_list.append(rul_vals[i + seq_len - 1])
            eng_list.append(unit)   # ← NEW: record which engine

    return (np.array(X_list),
            np.array(y_list),
            np.array(eng_list))    # ← NEW

print(f"\nCreating training sequences (window size = {SEQUENCE_LENGTH})...")
X_train, y_train, engine_ids = create_sequences(train, FEATURE_COLS, SEQUENCE_LENGTH)

print(f"Training sequences shape : {X_train.shape}")
print(f"  → {X_train.shape[0]} windows")
print(f"  → {X_train.shape[1]} timesteps per window ({SEQUENCE_LENGTH} cycles)")
print(f"  → {X_train.shape[2]} features per timestep")
print(f"Training labels shape    : {y_train.shape}")
print(f"Engine IDs shape         : {engine_ids.shape}  ← NEW")
print(f"Unique engines           : {len(np.unique(engine_ids))}")

# ============================================================
# STEP 4: CREATE TEST SEQUENCES
# ============================================================

def create_test_sequences(df, feature_cols, seq_len):
    """
    For test data: returns only the LAST sequence per engine.
    We want to predict RUL at the END of each engine's recorded history.
    """
    X_test_list = []

    for unit in sorted(df['unit_nr'].unique()):
        engine_data = df[df['unit_nr'] == unit].sort_values('time_cycles')
        features    = engine_data[feature_cols].values

        if len(features) >= seq_len:
            X_test_list.append(features[-seq_len:])
        else:
            padded = np.zeros((seq_len, len(feature_cols)))
            padded[-len(features):] = features
            X_test_list.append(padded)

    return np.array(X_test_list)

X_test = create_test_sequences(test, FEATURE_COLS, SEQUENCE_LENGTH)
y_test = rul_truth['RUL'].values

print(f"\nTest sequences shape  : {X_test.shape}")
print(f"Test labels (true RUL): {y_test.shape}")

# ============================================================
# STEP 5: FLAT (2D) FEATURES FOR RANDOM FOREST & XGBOOST
#
# FIX APPLIED HERE:
#   Now also saves engine_ids_flat.npy so Script 03 can split
#   XGBoost validation by engine instead of random windows.
#
#   NOTE: Flat features use last 30 cycles per engine (100 rows).
#   Each row = one engine, so engine_ids_flat = engine numbers.
# ============================================================

def create_flat_features(df, feature_cols):
    """
    For each engine, compute mean+std from last 30 cycles.
    Returns 2D array for tree-based models.
    """
    records = []
    for unit in sorted(df['unit_nr'].unique()):
        engine_data = df[df['unit_nr'] == unit].sort_values('time_cycles').tail(30)
        features    = engine_data[feature_cols]
        row = pd.concat([
            features.mean().add_suffix('_mean'),
            features.std().add_suffix('_std'),
        ])
        records.append(row)
    return pd.DataFrame(records).fillna(0)

# Training flat features — sliding windows (same as LSTM)
# Gives ~17000 samples with RUL range 0-125
# instead of 100 samples all with RUL=0
X_train_flat_list = []
y_train_flat_list = []
eng_flat_list     = []

for unit in sorted(train['unit_nr'].unique()):
    engine_data = train[train['unit_nr'] == unit].sort_values('time_cycles')
    features    = engine_data[FEATURE_COLS].values
    rul_vals    = engine_data['RUL'].values

    for i in range(len(features) - SEQUENCE_LENGTH + 1):
        window = features[i : i + SEQUENCE_LENGTH]
        row    = np.concatenate([window.mean(axis=0),
                                  window.std(axis=0)])
        X_train_flat_list.append(row)
        y_train_flat_list.append(rul_vals[i + SEQUENCE_LENGTH - 1])
        eng_flat_list.append(unit)

X_train_flat    = np.array(X_train_flat_list, dtype=np.float32)
y_train_flat    = np.array(y_train_flat_list, dtype=np.float32)
engine_ids_flat = np.array(eng_flat_list,     dtype=np.int32)  # ← NEW

X_test_flat = create_flat_features(test, FEATURE_COLS).values

print(f"\nFlat features for RF/XGBoost:")
print(f"  X_train_flat shape    : {X_train_flat.shape}")
print(f"  y_train_flat range    : {y_train_flat.min():.0f} – {y_train_flat.max():.0f}")
print(f"  engine_ids_flat shape : {engine_ids_flat.shape}  ← NEW")
print(f"  X_test_flat shape     : {X_test_flat.shape}")

# ============================================================
# STEP 6: SAVE ALL PROCESSED ARRAYS
# ============================================================

os.makedirs('data', exist_ok=True)

# LSTM arrays
np.save('data/X_train.npy',        X_train)
np.save('data/X_train_seq.npy',    X_train)        # alias for Scripts 04, 05
np.save('data/y_train.npy',        y_train)
np.save('data/X_test.npy',         X_test)
np.save('data/X_test_seq.npy',     X_test)          # alias for Scripts 04, 05
np.save('data/y_test.npy',         y_test)
np.save('data/engine_ids.npy',     engine_ids)      # ← NEW

# Flat arrays (RF/XGBoost)
np.save('data/X_train_flat.npy',    X_train_flat)
np.save('data/y_train_flat.npy',    y_train_flat)
np.save('data/X_test_flat.npy',     X_test_flat)
np.save('data/engine_ids_flat.npy', engine_ids_flat)  # ← NEW

print("\n✅ All arrays saved in data/ folder:")
print("   data/X_train.npy          → LSTM training inputs  (3D)")
print("   data/y_train.npy          → Training RUL labels")
print("   data/engine_ids.npy       → Engine ID per window  ← NEW")
print("   data/X_test.npy           → LSTM test inputs      (3D)")
print("   data/y_test.npy           → True RUL for evaluation")
print("   data/X_train_flat.npy     → RF/XGBoost training   (2D)")
print("   data/y_train_flat.npy     → RF/XGBoost labels")
print("   data/engine_ids_flat.npy  → Engine ID per sample  ← NEW")
print("   data/X_test_flat.npy      → RF/XGBoost test       (2D)")

print("\n" + "=" * 60)
print("✅ STEP 2 COMPLETE — PREPROCESSING DONE!")
print("=" * 60)
print("Next: Run notebooks/03_rf_xgb.py")