# Quick script to evaluate saved FD002 models
# and generate results_FD002.csv
import numpy as np
import pandas as pd
import joblib
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

RUL_CAP = 125

COL_NAMES = (
    ['unit_nr', 'time_cycles']
    + [f'setting_{i}' for i in range(1, 4)]
    + [f's_{i}'       for i in range(1, 22)]
)
SENSORS_TO_DROP = ['s_1','s_5','s_6','s_10','s_16','s_18','s_19']
SEQ_LEN = 40

def nasa_score(y_true, y_pred):
    e = y_pred - y_true
    return float(np.sum(np.where(e < 0,
        np.exp(-e/13)-1, np.exp(e/10)-1)))

# Load FD002
print("Loading FD002...")
train  = pd.read_csv('data/train_FD002.txt',
                      sep=r'\s+', header=None, names=COL_NAMES)
test   = pd.read_csv('data/test_FD002.txt',
                      sep=r'\s+', header=None, names=COL_NAMES)
y_test = pd.read_csv('data/RUL_FD002.txt',
                      header=None, names=['RUL'])['RUL'].values

mx           = train.groupby('unit_nr')['time_cycles'].max()
train        = train.merge(mx.rename('mx'), on='unit_nr')
train['RUL'] = (train['mx'] - train['time_cycles']).clip(upper=RUL_CAP)
train.drop(columns=['mx'], inplace=True)

feature_cols = (
    ['setting_1','setting_2','setting_3']
    + [f's_{i}' for i in range(1,22)
       if f's_{i}' not in SENSORS_TO_DROP]
)

for df in [train, test]:
    df['s1r'] = df['setting_1'].round(1)
    df['s2r'] = df['setting_2'].round(1)
    df['s3r'] = df['setting_3'].round(0)

kmeans = KMeans(n_clusters=6, random_state=42, n_init=20)
train['op_cluster'] = kmeans.fit_predict(train[['s1r','s2r','s3r']])
test['op_cluster']  = kmeans.predict(test[['s1r','s2r','s3r']])

for df in [train, test]:
    df.drop(columns=['s1r','s2r','s3r'], inplace=True)

for cluster in range(6):
    tr_m = train['op_cluster'] == cluster
    te_m = test['op_cluster']  == cluster
    if tr_m.sum() == 0:
        continue
    sc = MinMaxScaler()
    train.loc[tr_m, feature_cols] = sc.fit_transform(
        train.loc[tr_m, feature_cols])
    if te_m.sum() > 0:
        test.loc[te_m, feature_cols] = sc.transform(
            test.loc[te_m, feature_cols])

le = LabelEncoder()
train['cond'] = le.fit_transform(train['op_cluster'])
test['cond']  = le.transform(test['op_cluster'])
feature_cols  = feature_cols + ['cond']
train.drop(columns=['op_cluster'], inplace=True)
test.drop(columns=['op_cluster'],  inplace=True)

# Test sequences
X_test_seq = []
for unit in sorted(test['unit_nr'].unique()):
    eng = test[test['unit_nr']==unit].sort_values('time_cycles')
    f   = eng[feature_cols].values
    if len(f) >= SEQ_LEN:
        X_test_seq.append(f[-SEQ_LEN:])
    else:
        p = np.zeros((SEQ_LEN, len(feature_cols)))
        p[-len(f):] = f
        X_test_seq.append(p)
X_test_seq = np.array(X_test_seq)

# Test flat
X_test_flat = []
for unit in sorted(test['unit_nr'].unique()):
    eng = test[test['unit_nr']==unit].sort_values('time_cycles')
    w   = eng[feature_cols].values[-SEQ_LEN:]
    X_test_flat.append(np.concatenate([w.mean(0), w.std(0)]))
X_test_flat = np.array(X_test_flat)

# Evaluate RF
print("Evaluating Random Forest...")
rf      = joblib.load('models/rf_FD002.pkl')
p_rf    = np.clip(rf.predict(X_test_flat), 0, RUL_CAP)
rmse_rf = float(np.sqrt(mean_squared_error(y_test, p_rf)))
mae_rf  = float(mean_absolute_error(y_test, p_rf))
print(f"  RF  RMSE={rmse_rf:.2f}")

# Evaluate XGBoost
print("Evaluating XGBoost...")
xgb      = joblib.load('models/xgb_FD002.pkl')
p_xgb    = np.clip(xgb.predict(X_test_flat), 0, RUL_CAP)
rmse_xgb = float(np.sqrt(mean_squared_error(y_test, p_xgb)))
mae_xgb  = float(mean_absolute_error(y_test, p_xgb))
print(f"  XGB RMSE={rmse_xgb:.2f}")

# Evaluate LSTM
print("Evaluating LSTM...")
lstm      = load_model('models/lstm_FD002.keras')
p_lstm    = np.clip(lstm.predict(X_test_seq, verbose=0).flatten(), 0, RUL_CAP)
rmse_lstm = float(np.sqrt(mean_squared_error(y_test, p_lstm)))
mae_lstm  = float(mean_absolute_error(y_test, p_lstm))
print(f"  LSTM RMSE={rmse_lstm:.2f}")

# Save results
result = {
    'dataset':   'FD002',
    'rf_rmse':   rmse_rf,   'rf_mae':   mae_rf,
    'xgb_rmse':  rmse_xgb,  'xgb_mae':  mae_xgb,
    'lstm_rmse': rmse_lstm, 'lstm_mae': mae_lstm,
}
pd.DataFrame([result]).to_csv('data/results_FD002.csv', index=False)

print("\n" + "="*50)
print("FD002 RESULTS:")
print("="*50)
print(f"  RF   RMSE = {rmse_rf:.2f}")
print(f"  XGB  RMSE = {rmse_xgb:.2f}")
print(f"  LSTM RMSE = {rmse_lstm:.2f}")
print(f"  Literature: RMSE ~ 26")
print("="*50)
print("✅ Saved: data/results_FD002.csv")
