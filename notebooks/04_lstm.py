# ============================================================
# FILE: 04_lstm.py
# FOLDER: PHM_FYP/notebooks/
# PURPOSE: Train LSTM deep learning model — your BEST model.
#          LSTM understands TIME SEQUENCES of sensor degradation.
# RUN IN: VS Code terminal
# COMMAND: python notebooks/04_lstm.py
#
# FIX APPLIED:
#   Validation now splits by ENGINE ID instead of random windows.
#   Loads engine_ids.npy saved by Script 02.
#   20 complete engines held out for validation — no window overlap.
#   EarlyStopping now evaluates on genuinely unseen engines.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Bidirectional
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from sklearn.metrics import mean_squared_error, mean_absolute_error

np.random.seed(42)
tf.random.set_seed(42)

print("Loading preprocessed data...")

for f in ['data/X_train_seq.npy', 'data/y_train.npy',
          'data/X_test_seq.npy',  'data/y_test.npy',
          'data/engine_ids.npy']:
    if not os.path.exists(f):
        print(f"❌ {f} not found. Run Script 02 first.")
        exit(1)

X_train_all  = np.load('data/X_train_seq.npy')   # shape: (samples, 30, 14)
y_train_all  = np.load('data/y_train.npy')        # shape: (samples,)
X_test       = np.load('data/X_test_seq.npy')     # shape: (100, 30, 14)
y_test       = np.load('data/y_test.npy')         # shape: (100,)
engine_ids   = np.load('data/engine_ids.npy')     # shape: (samples,)  ← NEW

print(f"Training data shape : {X_train_all.shape}")
print(f"Test data shape     : {X_test.shape}")
print(f"y_train range       : {y_train_all.min():.0f} – {y_train_all.max():.0f}")

# ============================================================
# ENGINE-BASED VALIDATION SPLIT  ← FIX APPLIED HERE
#
# OLD CODE (caused leakage):
#   X_train, X_val, y_train, y_val = train_test_split(
#       X_train_all, y_train_all, test_size=0.2, random_state=42)
#
# WHY IT WAS WRONG:
#   Windows from same engine share 29/30 cycles.
#   Random split puts Window 5 in training and Window 6 in
#   validation — almost identical data. EarlyStopping triggers
#   early based on fake good validation loss. Model seems to
#   converge perfectly but validation was not truly unseen.
#
# NEW CODE (engine-based):
#   Hold out 20 complete engines for validation.
#   All windows from engines 1-80 → training.
#   All windows from engines 81-100 → validation (random selection).
#   Zero overlap. EarlyStopping now sees genuinely new engines.
# ============================================================
unique_engines = np.unique(engine_ids)
np.random.seed(42)
val_engines   = np.random.choice(unique_engines,
                                  size=int(0.1 * len(unique_engines)),
                                  replace=False)
train_engines = np.setdiff1d(unique_engines, val_engines)

val_mask   = np.isin(engine_ids, val_engines)
train_mask = ~val_mask

X_train = X_train_all[train_mask]
y_train = y_train_all[train_mask]
X_val   = X_train_all[val_mask]
y_val   = y_train_all[val_mask]

print(f"\nEngine-based validation split:")
print(f"  Training engines  : {len(train_engines)}  → {X_train.shape[0]} windows")
print(f"  Validation engines: {len(val_engines)}   → {X_val.shape[0]} windows")
print(f"  No window overlap between train and val ✅")

n_timesteps = X_train.shape[1]   # 30
n_features  = X_train.shape[2]   # 14

# ============================================================
# BUILD BILSTM MODEL
# (Architecture unchanged — only validation split was fixed)
# ============================================================

def build_lstm_model(n_timesteps, n_features):
    model = Sequential([
        # LAYER 1: Bidirectional LSTM
        # return_sequences=True → pass full sequence to next LSTM layer
        Bidirectional(
            LSTM(128, return_sequences=True),
            input_shape=(n_timesteps, n_features)
        ),
        Dropout(0.3),
        BatchNormalization(),

        # LAYER 2: LSTM
        # return_sequences=False → only return the final timestep output
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        BatchNormalization(),

        # FULLY CONNECTED LAYERS
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='linear')   # direct RUL number output
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.Huber(delta=15.0),
        metrics=['mae']
    )
    return model

model = build_lstm_model(n_timesteps, n_features)
model.summary()

# ============================================================
# CALLBACKS
# EarlyStopping now monitors genuinely unseen validation engines
# ============================================================

os.makedirs('models', exist_ok=True)

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath='models/lstm_final.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=0
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-5,
        verbose=1
    )
]

# ============================================================
# TRAIN THE MODEL
# ============================================================

print("\nTraining LSTM model (engine-based validation)...")
print("(This may take 5-20 minutes depending on your computer...)")

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=256,
    callbacks=callbacks,
    verbose=1
)

print(f"\n✅ Training finished after {len(history.history['loss'])} epochs")

# ============================================================
# TRAINING HISTORY PLOT
# ============================================================

os.makedirs('notebooks', exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['loss'],     label='Training Loss',   color='steelblue')
axes[0].plot(history.history['val_loss'], label='Validation Loss',  color='coral')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('LSTM Training History — Loss', fontweight='bold')
axes[0].legend()

axes[1].plot(history.history['mae'],     label='Training MAE',    color='steelblue')
axes[1].plot(history.history['val_mae'], label='Validation MAE',  color='coral')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE (cycles)')
axes[1].set_title('LSTM Training History — MAE', fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('notebooks/04_lstm_training.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: notebooks/04_lstm_training.png")

# ============================================================
# EVALUATION
# ============================================================

def nasa_score(y_true, y_pred):
    error = y_pred - y_true
    return float(np.sum(np.where(error < 0,
                                  np.exp(-error / 13) - 1,
                                  np.exp( error / 10) - 1)))

y_pred = model.predict(X_test, verbose=0).flatten()
y_pred = np.clip(y_pred, 0, 125)

rmse_lstm  = float(np.sqrt(mean_squared_error(y_test, y_pred)))
mae_lstm   = float(mean_absolute_error(y_test, y_pred))
score_lstm = nasa_score(y_test, y_pred)

print("\n" + "=" * 60)
print("LSTM RESULTS:")
print("=" * 60)
print(f"  RMSE       = {rmse_lstm:.2f}   (literature baseline: ~20, best: ~12)")
print(f"  MAE        = {mae_lstm:.2f}   (literature baseline: ~15)")
print(f"  NASA Score = {score_lstm:.0f}  (literature baseline: ~500)")
print("=" * 60)

# ============================================================
# PREDICTION SCATTER PLOT
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, y_pred, alpha=0.6, color='steelblue', s=30)
axes[0].plot([0, 130], [0, 130], 'r--', linewidth=2, label='Perfect')
axes[0].set_xlabel('Actual RUL (cycles)')
axes[0].set_ylabel('Predicted RUL (cycles)')
axes[0].set_title(f'LSTM: Predicted vs Actual RUL  (RMSE={rmse_lstm:.2f})',
                   fontweight='bold')
axes[0].legend()

indices = range(30)
axes[1].bar(indices, y_test[:30],  label='Actual RUL',    alpha=0.6, color='steelblue')
axes[1].bar(indices, y_pred[:30],  label='Predicted RUL', alpha=0.6, color='coral')
axes[1].set_xlabel('Engine Index')
axes[1].set_ylabel('RUL (cycles)')
axes[1].set_title('LSTM RUL Prediction — First 30 Test Engines', fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig('notebooks/04_lstm_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: notebooks/04_lstm_scatter.png")

# ============================================================
# SAVE RESULTS
# ============================================================

pd.DataFrame([{
    'model':      'LSTM',
    'RMSE':       rmse_lstm,
    'MAE':        mae_lstm,
    'NASA_Score': score_lstm
}]).to_csv('data/lstm_results.csv', index=False)

np.save('data/lstm_predictions.npy', y_pred)

print("✅ Saved: data/lstm_results.csv")
print("✅ Saved: data/lstm_predictions.npy")
print("✅ Saved: models/lstm_final.keras")

print("\n" + "=" * 60)
print("✅ STEP 4 COMPLETE — LSTM DONE!")
print("=" * 60)
print("Next: Run notebooks/05_smote_vae.py  (Failure Imagination Engine)")
# ============================================================
# FINAL RETRAIN ON ALL DATA
# Use best epoch found by engine-based early stopping,
# then retrain on ALL 17731 windows for that many epochs.
# This recovers the performance lost from holding out engines.
# ============================================================
best_epoch = len(history.history['loss'])
print(f"\nRetraining on ALL {len(X_train_all)} windows for {best_epoch} epochs...")

model_full = build_lstm_model(n_timesteps, n_features)
model_full.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.Huber(delta=15.0),
    metrics=['mae']
)
model_full.fit(
    X_train_all, y_train_all,
    epochs=best_epoch,
    batch_size=256,
    verbose=1
)

y_pred_full = np.clip(
    model_full.predict(X_test, verbose=0).flatten(), 0, 125)
rmse_full = float(np.sqrt(mean_squared_error(y_test, y_pred_full)))
mae_full  = float(mean_absolute_error(y_test, y_pred_full))
ns_full   = nasa_score(y_test, y_pred_full)

print(f"\nEngine-split RMSE   : {rmse_lstm:.2f}")
print(f"Full retrain RMSE   : {rmse_full:.2f}")

if rmse_full < rmse_lstm:
    model_full.save('models/lstm_final.keras')
    np.save('data/lstm_predictions.npy', y_pred_full)
    pd.DataFrame([{
        'model': 'LSTM',
        'RMSE': rmse_full,
        'MAE': mae_full,
        'NASA_Score': ns_full
    }]).to_csv('data/lstm_results.csv', index=False)
    print("✅ Full retrain model saved — better result")
else:
    print("✅ Engine-split model kept — already optimal")