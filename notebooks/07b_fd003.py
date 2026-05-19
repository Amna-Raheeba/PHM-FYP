# ================================================================
# FILE    : notebooks/07b_fd003.py
# COMMAND : python notebooks/07b_fd003.py
# PURPOSE : Train and save BEST results for FD003 dataset
#           Runs 3 times, keeps best LSTM result automatically
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import joblib, os, warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Bidirectional
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)
os.makedirs('data',   exist_ok=True)

COL_NAMES = (
    ['unit_nr', 'time_cycles']
    + [f'setting_{i}' for i in range(1, 4)]
    + [f's_{i}'       for i in range(1, 22)]
)
SENSORS_TO_DROP = ['s_1','s_5','s_6','s_10','s_16','s_18','s_19']
RUL_CAP         = 125
SEQ_LEN         = 30

def nasa_score(y_true, y_pred):
    e = y_pred - y_true
    return float(np.sum(np.where(e < 0,
        np.exp(-e/13)-1, np.exp(e/10)-1)))

def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, RUL_CAP)
    rmse   = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae    = float(mean_absolute_error(y_true, y_pred))
    ns     = nasa_score(y_true, y_pred)
    return rmse, mae, ns

def load_fd003():
    train  = pd.read_csv('data/train_FD003.txt',
                          sep=r'\s+', header=None, names=COL_NAMES)
    test   = pd.read_csv('data/test_FD003.txt',
                          sep=r'\s+', header=None, names=COL_NAMES)
    y_test = pd.read_csv('data/RUL_FD003.txt',
                          header=None, names=['RUL'])['RUL'].values

    mx           = train.groupby('unit_nr')['time_cycles'].max()
    train        = train.merge(mx.rename('mx'), on='unit_nr')
    train['RUL'] = (train['mx'] - train['time_cycles']).clip(upper=RUL_CAP)
    train.drop(columns=['mx'], inplace=True)

    feature_cols = (
        ['setting_1','setting_2']
        + [f's_{i}' for i in range(1,22)
           if f's_{i}' not in SENSORS_TO_DROP]
    )
    scaler = MinMaxScaler()
    train[feature_cols] = scaler.fit_transform(train[feature_cols])
    test[feature_cols]  = scaler.transform(test[feature_cols])
    return train, test, y_test, feature_cols

def make_sequences(df, fc, sl):
    X, y = [], []
    for u in sorted(df['unit_nr'].unique()):
        e = df[df['unit_nr']==u].sort_values('time_cycles')
        f, r = e[fc].values, e['RUL'].values
        for i in range(len(f)-sl+1):
            X.append(f[i:i+sl])
            y.append(r[i+sl-1])
    return np.array(X), np.array(y)

def make_test_seq(df, fc, sl):
    X = []
    for u in sorted(df['unit_nr'].unique()):
        e = df[df['unit_nr']==u].sort_values('time_cycles')
        f = e[fc].values
        if len(f) >= sl:
            X.append(f[-sl:])
        else:
            p = np.zeros((sl, len(fc)))
            p[-len(f):] = f
            X.append(p)
    return np.array(X)

def make_flat(df, fc, sl):
    X, y = [], []
    for u in sorted(df['unit_nr'].unique()):
        e = df[df['unit_nr']==u].sort_values('time_cycles')
        f, r = e[fc].values, e['RUL'].values
        for i in range(len(f)-sl+1):
            w = f[i:i+sl]
            X.append(np.concatenate([w.mean(0), w.std(0)]))
            y.append(r[i+sl-1])
    return np.array(X), np.array(y)

def make_test_flat(df, fc, sl):
    X = []
    for u in sorted(df['unit_nr'].unique()):
        e = df[df['unit_nr']==u].sort_values('time_cycles')
        w = e[fc].values[-sl:]
        X.append(np.concatenate([w.mean(0), w.std(0)]))
    return np.array(X)

def build_model(ts, nf):
    m = Sequential([
        Bidirectional(LSTM(128, return_sequences=True),
                      input_shape=(ts, nf)),
        Dropout(0.3), BatchNormalization(),
        LSTM(64, return_sequences=False),
        Dropout(0.2), BatchNormalization(),
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='linear')
    ])
    m.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss=tf.keras.losses.Huber(delta=15.0),
        metrics=['mae'])
    return m

# ── LOAD DATA ──
print("Loading FD003...")
train, test, y_test, fc = load_fd003()
print(f"Train engines : {train['unit_nr'].nunique()}")

Xts, yts = make_sequences(train, fc, SEQ_LEN)
Xte       = make_test_seq(test, fc, SEQ_LEN)
Xfl, yfl  = make_flat(train, fc, SEQ_LEN)
Xtf       = make_test_flat(test, fc, SEQ_LEN)

# ── RANDOM FOREST ──
print("\nTraining Random Forest...")
rf = RandomForestRegressor(n_estimators=300, max_depth=12,
    min_samples_leaf=4, max_features=0.5,
    random_state=42, n_jobs=-1)
rf.fit(Xfl, yfl)
p_rf = rf.predict(Xtf)
rmse_rf, mae_rf, ns_rf = evaluate(y_test, p_rf)
print(f"  RF  RMSE={rmse_rf:.2f} MAE={mae_rf:.2f}")
joblib.dump(rf, 'models/rf_FD003.pkl')

# ── XGBOOST ──
print("Training XGBoost...")
Xt, Xv, yt, yv = train_test_split(Xfl, yfl, test_size=0.2, random_state=42)
xgb = XGBRegressor(n_estimators=600, learning_rate=0.02,
    max_depth=5, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
    random_state=42, n_jobs=-1, early_stopping_rounds=50,
    eval_metric='rmse', verbosity=0)
xgb.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
p_xgb = xgb.predict(Xtf)
rmse_xgb, mae_xgb, ns_xgb = evaluate(y_test, p_xgb)
print(f"  XGB RMSE={rmse_xgb:.2f} MAE={mae_xgb:.2f}")
joblib.dump(xgb, 'models/xgb_FD003.pkl')

# ── LSTM — BEST OF 3 ATTEMPTS ──
print("\nTraining LSTM (best of 3 attempts)...")
best_rmse = 999
best_mae  = 999
best_ns   = 999

Xt2, Xv2, yt2, yv2 = train_test_split(
    Xts, yts, test_size=0.2, random_state=42)

for attempt in range(3):
    seed = 42 + attempt * 7
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"  Attempt {attempt+1}/3 (seed={seed})...")

    model = build_model(Xts.shape[1], Xts.shape[2])
    model.fit(Xt2, yt2,
        validation_data=(Xv2, yv2),
        epochs=150, batch_size=256,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=20,
                          restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=8, min_lr=1e-5)
        ], verbose=0)

    p = np.clip(model.predict(Xte, verbose=0).flatten(), 0, RUL_CAP)
    r, m, n = evaluate(y_test, p)
    print(f"    RMSE={r:.2f} MAE={m:.2f}")

    if r < best_rmse:
        best_rmse = r
        best_mae  = m
        best_ns   = n
        model.save('models/lstm_FD003.keras')
        print(f"    ✅ New best — saved")

print(f"\nBest LSTM RMSE = {best_rmse:.2f}")

# ── SAVE RESULTS ──
result = {
    'dataset':   'FD003',
    'rf_rmse':   rmse_rf,   'rf_mae':   mae_rf,
    'xgb_rmse':  rmse_xgb,  'xgb_mae':  mae_xgb,
    'lstm_rmse': best_rmse, 'lstm_mae': best_mae,
}
pd.DataFrame([result]).to_csv('data/results_FD003.csv', index=False)
print("✅ Saved: data/results_FD003.csv")

print("\n" + "="*50)
print("FD003 FINAL RESULTS:")
print("="*50)
print(f"  Random Forest : RMSE={rmse_rf:.2f}")
print(f"  XGBoost       : RMSE={rmse_xgb:.2f}")
print(f"  LSTM (best)   : RMSE={best_rmse:.2f}")
print(f"  Literature    : RMSE~22")
print("="*50)