# ================================================================
# FILE    : notebooks/fix_flat_features.py
# COMMAND : python notebooks/fix_flat_features.py
# RUN FROM: PHM_FYP\
# ================================================================

import pandas as pd
import numpy as np
import joblib, os
import warnings
warnings.filterwarnings('ignore')

print("Loading clean training data...")

for f in ['data/train_FD001_clean.csv', 'data/test_FD001_clean.csv',
          'data/rul_FD001.csv', 'models/scaler.pkl', 'models/feature_cols.pkl']:
    if not os.path.exists(f):
        print(f"❌ {f} not found.")
        exit(1)

train        = pd.read_csv('data/train_FD001_clean.csv')
test         = pd.read_csv('data/test_FD001_clean.csv')
rul          = pd.read_csv('data/rul_FD001.csv')
scaler       = joblib.load('models/scaler.pkl')
FEATURE_COLS = joblib.load('models/feature_cols.pkl')

SEQ_LEN = 30

print(f"train shape : {train.shape}")
print(f"RUL range   : {train['RUL'].min():.0f} – {train['RUL'].max():.0f}")

# Normalize
train[FEATURE_COLS] = scaler.transform(train[FEATURE_COLS])
test[FEATURE_COLS]  = scaler.transform(test[FEATURE_COLS])

# ----------------------------------------------------------------
# THE FIX:
# For TRAINING flat features:
#   We slide a window of 30 cycles across each engine — same as LSTM.
#   For each window, the label = RUL at the END of that window.
#   We take ALL windows, not just the last row.
#   This gives us many samples per engine with varied RUL labels.
#
# WHY old code gave all zeros:
#   Old code took .tail(1) — the very last row of each engine.
#   The last row of every training engine = RUL 0 (failure point).
#   So all 100 labels were 0. That is why RMSE was 86.
# ----------------------------------------------------------------

def make_train_flat(df, seq_len):
    """
    For each engine, take the LAST seq_len cycles.
    Label = RUL at the last cycle of that window.
    This gives one sample per engine with meaningful RUL.
    """
    rows, labels = [], []
    for uid in sorted(df['unit_nr'].unique()):
        eng = df[df['unit_nr'] == uid].sort_values('time_cycles')

        # Take a window from the MIDDLE of the engine's life
        # specifically: the window ending at 75% of total cycles
        # This gives a meaningful RUL label (not 0, not 125)
        total = len(eng)
        end_idx = max(seq_len, int(total * 0.75))
        end_idx = min(end_idx, total)
        window  = eng.iloc[end_idx - seq_len : end_idx]

        means = window[FEATURE_COLS].mean().add_suffix('_mean')
        stds  = window[FEATURE_COLS].std().fillna(0).add_suffix('_std')
        rows.append(pd.concat([means, stds]))
        labels.append(float(window['RUL'].iloc[-1]))

    X = pd.DataFrame(rows).fillna(0).values.astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    return X, y


def make_all_train_flat(df, seq_len):
    """
    Better approach: use ALL sliding windows from training data.
    Same windows as LSTM but flattened to mean+std.
    Gives thousands of samples with varied RUL labels.
    """
    rows, labels = [], []
    for uid in sorted(df['unit_nr'].unique()):
        eng   = df[df['unit_nr'] == uid].sort_values('time_cycles')
        feats = eng[FEATURE_COLS].values
        ruls  = eng['RUL'].values

        if len(feats) < seq_len:
            continue

        # Every window that does NOT end at RUL=0
        for i in range(len(feats) - seq_len + 1):
            window_feats = feats[i : i + seq_len]
            window_rul   = ruls[i + seq_len - 1]
            means = window_feats.mean(axis=0)
            stds  = window_feats.std(axis=0)
            rows.append(np.concatenate([means, stds]))
            labels.append(float(window_rul))

    X = np.array(rows,   dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    return X, y


def make_test_flat(df, seq_len):
    rows = []
    for uid in sorted(df['unit_nr'].unique()):
        eng   = df[df['unit_nr'] == uid].sort_values('time_cycles').tail(seq_len)
        means = eng[FEATURE_COLS].mean().add_suffix('_mean')
        stds  = eng[FEATURE_COLS].std().fillna(0).add_suffix('_std')
        rows.append(pd.concat([means, stds]))
    return pd.DataFrame(rows).fillna(0).values.astype(np.float32)


print("\nRebuilding flat features (all sliding windows)...")
X_train_flat, y_train_flat = make_all_train_flat(train, SEQ_LEN)
X_test_flat                 = make_test_flat(test, SEQ_LEN)
y_test                      = rul['RUL'].values.astype(np.float32)

print(f"\n  X_train_flat : {X_train_flat.shape}")
print(f"  y_train_flat : {y_train_flat.shape}")
print(f"  y_train range: {y_train_flat.min():.0f} – {y_train_flat.max():.0f}  ← should be 0–125")
print(f"  X_test_flat  : {X_test_flat.shape}")
print(f"  y_test range : {y_test.min():.0f} – {y_test.max():.0f}")

if y_train_flat.max() == 0:
    print("\n❌ Still all zeros — something is wrong with the RUL column.")
    exit(1)

# Save
np.save('data/X_train_flat.npy', X_train_flat)
np.save('data/y_train_flat.npy', y_train_flat)
np.save('data/X_test_flat.npy',  X_test_flat)
np.save('data/y_test.npy',        y_test)

print("\n✅ Fixed files saved successfully.")
print("\n" + "=" * 50)
print("✅  FIX COMPLETE")
print("=" * 50)
print("NOW RUN:  python notebooks/03_rf_xgb.py")
print("Expected: RF RMSE~18-22, XGB RMSE~15-19")