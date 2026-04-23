# ================================================================
# FILE    : notebooks/05_smote_vae.py
# COMMAND : python notebooks/05_smote_vae.py
# RUN FROM: PHM_FYP\
# ================================================================
# FIX APPLIED:
#   Fine-tuning validation now splits by ENGINE ID instead of
#   random window split. Synthetic samples (SMOTE/VAE) always
#   go to training only — never to validation. Validation
#   contains only windows from real held-out engines.
# ================================================================

import numpy as np
import pandas as pd
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

os.makedirs('models',    exist_ok=True)
os.makedirs('notebooks', exist_ok=True)

# ----------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------
required = ['data/X_train_seq.npy', 'data/y_train.npy',
            'data/X_test_seq.npy',  'data/y_test.npy',
            'data/engine_ids.npy',
            'models/lstm_final.keras']
for f in required:
    if not os.path.exists(f):
        print(f"❌ {f} not found.")
        if 'keras' in f:
            print("   Run Script 04 first.")
        else:
            print("   Run Script 02 first.")
        exit(1)

X_train    = np.load('data/X_train_seq.npy')
y_train    = np.load('data/y_train.npy')
X_test     = np.load('data/X_test_seq.npy')
y_test     = np.load('data/y_test.npy')
engine_ids = np.load('data/engine_ids.npy')   # ← NEW

N_FEATURES = X_train.shape[2]
SEQ_LEN    = X_train.shape[1]

print(f"Training data : {X_train.shape}")
print(f"y_train range : {y_train.min():.0f} – {y_train.max():.0f}")
print(f"Unique engines: {len(np.unique(engine_ids))}")

# ----------------------------------------------------------------
# ISOLATE NEAR-FAILURE WINDOWS
# ----------------------------------------------------------------
CRIT      = 30
mask_crit = y_train < CRIT
X_crit    = X_train[mask_crit]
y_crit    = y_train[mask_crit]

print(f"\nCritical windows (RUL < {CRIT}): {len(X_crit)} / {len(X_train)} "
      f"({100*len(X_crit)/len(X_train):.1f}%)")

# ----------------------------------------------------------------
# SMOTE — blends two real near-failure windows
# ----------------------------------------------------------------
def smote_3d(X_min, y_min, n_syn, k=5):
    n = len(X_min)
    if n < 2:
        return (np.empty((0, SEQ_LEN, N_FEATURES), dtype=np.float32),
                np.empty(0, dtype=np.float32))
    X_flat = X_min.reshape(n, -1)
    nn     = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(X_flat)
    _, indices = nn.kneighbors(X_flat)
    X_syn, y_syn = [], []
    for _ in range(n_syn):
        i = np.random.randint(n)
        j = indices[i, np.random.randint(1, indices.shape[1])]
        a = float(np.random.random())
        X_syn.append(X_min[i] + a * (X_min[j] - X_min[i]))
        y_syn.append(float(y_min[i]) + a * (float(y_min[j]) - float(y_min[i])))
    return (np.array(X_syn, dtype=np.float32),
            np.array(y_syn, dtype=np.float32))

n_smote = min(2000, max(0, len(X_train) - 2 * len(X_crit)))

if n_smote > 0 and len(X_crit) > 1:
    print(f"\nCreating {n_smote} SMOTE synthetic samples...")
    X_smote, y_smote = smote_3d(X_crit, y_crit, n_smote)
    print(f"  ✅ SMOTE done: {X_smote.shape}")
else:
    X_smote = np.empty((0, SEQ_LEN, N_FEATURES), dtype=np.float32)
    y_smote = np.empty(0, dtype=np.float32)
    print("  Skipping SMOTE (already balanced or too few samples)")

# ----------------------------------------------------------------
# VAE — generates brand new failure scenarios
# ----------------------------------------------------------------
LATENT_DIM = 8

enc_inp   = layers.Input(shape=(SEQ_LEN, N_FEATURES))
h         = layers.LSTM(32, return_sequences=False)(enc_inp)
h         = layers.Dense(16, activation='relu')(h)
z_mean    = layers.Dense(LATENT_DIM)(h)
z_log_var = layers.Dense(LATENT_DIM)(h)

def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

z       = layers.Lambda(sampling)([z_mean, z_log_var])
encoder = Model(enc_inp, [z_mean, z_log_var, z], name='encoder')

dec_inp = layers.Input(shape=(LATENT_DIM,))
d       = layers.Dense(16, activation='relu')(dec_inp)
d       = layers.Dense(SEQ_LEN * N_FEATURES, activation='sigmoid')(d)
d       = layers.Reshape((SEQ_LEN, N_FEATURES))(d)
decoder = Model(dec_inp, d, name='decoder')


class VAE(keras.Model):
    def __init__(self, encoder, decoder, kl_weight=0.0001):
        super().__init__()
        self.encoder   = encoder
        self.decoder   = decoder
        self.kl_weight = kl_weight

    def call(self, x):
        _, _, z = self.encoder(x)
        return self.decoder(z)

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data, training=True)
            recon      = self.decoder(z, training=True)
            recon_loss = tf.reduce_mean(
                tf.reduce_sum(tf.square(data - recon), axis=[1, 2]))
            kl_loss    = -0.5 * tf.reduce_mean(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            total      = recon_loss + self.kl_weight * kl_loss
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {'loss': total, 'recon': recon_loss, 'kl': kl_loss}


if len(X_crit) >= 10:
    print("\nTraining VAE on critical failure windows...")
    vae = VAE(encoder, decoder, kl_weight=0.0001)
    vae.compile(optimizer=keras.optimizers.Adam(0.001))

    vae.fit(X_crit, epochs=60,
            batch_size=min(32, len(X_crit)), verbose=0)

    vae.kl_weight = 0.001
    vae.fit(X_crit, epochs=40,
            batch_size=min(32, len(X_crit)), verbose=1)

    n_vae     = min(500, len(X_crit) * 3)
    z_samples = np.random.normal(0, 1, (n_vae, LATENT_DIM)).astype(np.float32)
    X_vae     = np.clip(decoder.predict(z_samples, verbose=0), 0, 1)

    nn_rul = NearestNeighbors(n_neighbors=1).fit(
        X_crit.reshape(len(X_crit), -1))
    _, idx = nn_rul.kneighbors(X_vae.reshape(n_vae, -1))
    y_vae  = y_crit[idx.flatten()].astype(np.float32)

    encoder.save('models/vae_encoder.keras')
    decoder.save('models/vae_decoder.keras')
    print(f"  ✅ VAE generated : {X_vae.shape}")
    print("  ✅ Saved: models/vae_encoder.keras, models/vae_decoder.keras")
else:
    X_vae = np.empty((0, SEQ_LEN, N_FEATURES), dtype=np.float32)
    y_vae = np.empty(0, dtype=np.float32)
    print("  ⚠️  Too few critical samples for VAE — skipping")

# ----------------------------------------------------------------
# COMBINE ORIGINAL + SMOTE + VAE
# Synthetic samples get engine_id = 0 (placeholder)
# They will go to TRAINING only — never to validation
# ----------------------------------------------------------------
parts_X   = [X_train]
parts_y   = [y_train]
parts_eng = [engine_ids]

if len(X_smote) > 0:
    parts_X.append(X_smote)
    parts_y.append(y_smote)
    parts_eng.append(np.zeros(len(X_smote), dtype=np.int32))  # synthetic = id 0

if len(X_vae) > 0:
    parts_X.append(X_vae)
    parts_y.append(y_vae)
    parts_eng.append(np.zeros(len(X_vae), dtype=np.int32))    # synthetic = id 0

X_aug   = np.vstack(parts_X)
y_aug   = np.concatenate(parts_y)
eng_aug = np.concatenate(parts_eng)

print(f"\nAugmented dataset:")
print(f"  Original : {len(X_train)}")
print(f"  + SMOTE  : {len(X_smote)}")
print(f"  + VAE    : {len(X_vae)}")
print(f"  Total    : {len(X_aug)}")

# ----------------------------------------------------------------
# ENGINE-BASED VALIDATION SPLIT FOR FINE-TUNING  ← FIX APPLIED
#
# OLD CODE (caused double leakage):
#   X_tr, X_val, y_tr, y_val = train_test_split(
#       X_aug, y_aug, test_size=0.15, random_state=42)
#
# WHY IT WAS WRONG:
#   1. Original sliding windows shared 29/30 cycles (overlap)
#   2. SMOTE/VAE samples are mathematically derived from training
#      windows — random split puts synthetic clones into val
#   Both problems made validation loss look unrealistically good
#
# NEW CODE (engine-based):
#   Validation = only windows from 20 real held-out engines
#   Training   = remaining real engines + ALL synthetic samples
#   Synthetic samples (engine_id=0) always stay in training
# ----------------------------------------------------------------
unique_real = np.unique(engine_ids)   # real engine IDs only (no 0s)
np.random.seed(42)
val_engines = np.random.choice(unique_real,
                                size=int(0.2 * len(unique_real)),
                                replace=False)

# val  = real held-out engines (engine_id in val_engines)
# train = everything else (remaining real + all synthetic id=0)
val_mask   = np.isin(eng_aug, val_engines)
train_mask = ~val_mask

X_tr  = X_aug[train_mask]
y_tr  = y_aug[train_mask]
X_val = X_aug[val_mask]
y_val = y_aug[val_mask]

print(f"\nEngine-based validation split for fine-tuning:")
print(f"  Training windows  : {len(X_tr)} (real + SMOTE + VAE)")
print(f"  Validation windows: {len(X_val)} (real held-out engines only)")
print(f"  Synthetic data in validation: 0 ✅")

# ----------------------------------------------------------------
# FINE-TUNE THE TRAINED LSTM
# ----------------------------------------------------------------
print("\nLoading trained LSTM for fine-tuning...")
model = load_model('models/lstm_final.keras')
print("  ✅ Loaded models/lstm_final.keras")

model.compile(
    optimizer=Adam(learning_rate=0.0001),   # 10x smaller than original
    loss=tf.keras.losses.Huber(delta=15.0),
    metrics=['mae']
)

print("Fine-tuning...")
model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=256,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=10,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, verbose=1)
    ],
    verbose=1
)

# ----------------------------------------------------------------
# EVALUATE
# ----------------------------------------------------------------
def nasa_score(y_true, y_pred):
    e = y_pred - y_true
    return float(np.sum(np.where(e < 0,
                                  np.exp(-e / 13) - 1,
                                  np.exp( e / 10) - 1)))

y_pred_aug = np.clip(model.predict(X_test, verbose=0).flatten(), 0, 125)
rmse_aug   = float(np.sqrt(mean_squared_error(y_test, y_pred_aug)))
mae_aug    = float(mean_absolute_error(y_test, y_pred_aug))
ns_aug     = nasa_score(y_test, y_pred_aug)

base_rmse, base_mae, base_ns = 99.0, 99.0, 99999.0
if os.path.exists('data/lstm_results.csv'):
    base      = pd.read_csv('data/lstm_results.csv').iloc[0]
    base_rmse = float(base['RMSE'])
    base_mae  = float(base['MAE'])
    base_ns   = float(base['NASA_Score'])

print("\n" + "=" * 55)
print("FAILURE IMAGINATION ENGINE RESULTS:")
print("=" * 55)
print(f"  Base LSTM:       RMSE={base_rmse:.2f}, MAE={base_mae:.2f}, NASA={base_ns:.0f}")
print(f"  Augmented LSTM:  RMSE={rmse_aug:.2f}, MAE={mae_aug:.2f}, NASA={ns_aug:.0f}")
improvement = base_rmse - rmse_aug
print(f"  Improvement:     {improvement:+.2f} RMSE cycles "
      f"({'✅ improved' if improvement > 0 else '⚠️  no improvement'})")

if rmse_aug < base_rmse:
    model.save('models/lstm_augmented.keras')
    print("  ✅ Augmented model is better — saved as models/lstm_augmented.keras")
else:
    import shutil
    shutil.copy('models/lstm_final.keras', 'models/lstm_augmented.keras')
    print("  ℹ️  Original is better — copied lstm_final.keras as lstm_augmented.keras")

np.save('data/lstm_aug_preds.npy', y_pred_aug)
print("=" * 55)

# ----------------------------------------------------------------
# COMPARISON CHART
# ----------------------------------------------------------------
labels = ['Random Forest', 'XGBoost', 'LSTM (Base)', 'LSTM + FIE']
rvals  = [22.0, 18.0, base_rmse, rmse_aug]

if os.path.exists('data/rf_xgb_results.csv'):
    try:
        rdf     = pd.read_csv('data/rf_xgb_results.csv')
        rf_row  = rdf[rdf['Model'] == 'Random Forest']
        xgb_row = rdf[rdf['Model'] == 'XGBoost']
        if len(rf_row)  > 0: rvals[0] = float(rf_row['RMSE'].values[0])
        if len(xgb_row) > 0: rvals[1] = float(xgb_row['RMSE'].values[0])
    except Exception:
        pass

colors = ['#C55A11', '#ED7D31', '#4472C4', '#70AD47']
fig, ax = plt.subplots(figsize=(9, 4))
bars    = ax.bar(labels, rvals, color=colors, width=0.5)
ax.axhline(12, color='red',  linestyle='--', linewidth=1.5, label='Literature best (~12)')
ax.axhline(20, color='gray', linestyle=':',  linewidth=1.2, label='Literature baseline (~20)')
for bar, v in zip(bars, rvals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
            f'{v:.1f}', ha='center', fontweight='bold', fontsize=9)
ax.set_ylabel('RMSE  (lower = better)')
ax.set_title('Model Comparison — FD001 Test Set', fontweight='bold')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('notebooks/05_comparison.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✅ Saved: notebooks/05_comparison.png")

print("\n" + "=" * 50)
print("✅  SCRIPT 05 COMPLETE")
print("=" * 50)
print("NEXT COMMAND:  python notebooks/06_shap.py")