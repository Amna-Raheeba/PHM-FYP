# ================================================================
# FILE    : notebooks/03_rf_xgb.py
# COMMAND : python notebooks/03_rf_xgb.py
# RUN FROM: PHM_FYP\
# ================================================================
# WHAT THIS DOES:
#   Trains Random Forest and XGBoost on FD001.
#   Expected results: RF RMSE~18-22, XGB RMSE~15-19
#
# FIX APPLIED:
#   XGBoost validation now splits by ENGINE ID instead of
#   random window split. Loads engine_ids_flat.npy from Script 02.
#   20 complete engines held out for validation — no window overlap.
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib, os, warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')

np.random.seed(42)

os.makedirs('models',    exist_ok=True)
os.makedirs('notebooks', exist_ok=True)

# ----------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------
for f in ['data/X_train_flat.npy', 'data/y_train_flat.npy',
          'data/X_test_flat.npy',  'data/y_test.npy',
          'data/engine_ids_flat.npy']:
    if not os.path.exists(f):
        print(f"❌ {f} not found. Run Script 02 first.")
        exit(1)

X_train      = np.load('data/X_train_flat.npy')
y_train      = np.load('data/y_train_flat.npy')
X_test       = np.load('data/X_test_flat.npy')
y_test       = np.load('data/y_test.npy')
engine_ids   = np.load('data/engine_ids_flat.npy')   # ← NEW

print(f"X_train: {X_train.shape},  y_train range: {y_train.min():.0f}–{y_train.max():.0f}")
print(f"X_test : {X_test.shape},   y_test  range: {y_test.min():.0f}–{y_test.max():.0f}")

# ----------------------------------------------------------------
# ENGINE-BASED VALIDATION SPLIT  ← FIX APPLIED HERE
#
# OLD CODE (caused leakage):
#   X_tr, X_val, y_tr, y_val = train_test_split(
#       X_train, y_train, test_size=0.15, random_state=42)
#
# WHY IT WAS WRONG:
#   Flat features = one row per engine (100 rows total).
#   But consecutive windows from same engine are nearly identical.
#   Random split puts Engine 5's row in training and a similar
#   engine's row in validation — leaked information.
#
# NEW CODE (engine-based):
#   Hold out 20 complete engines for validation.
#   No engine appears in both training and validation.
#   EarlyStopping now sees genuinely unseen engines.
# ----------------------------------------------------------------
unique_engines = np.unique(engine_ids)
np.random.seed(42)
val_engines   = np.random.choice(unique_engines,
                                  size=int(0.2 * len(unique_engines)),
                                  replace=False)
train_engines = np.setdiff1d(unique_engines, val_engines)

val_mask   = np.isin(engine_ids, val_engines)
train_mask = ~val_mask

X_tr  = X_train[train_mask]
y_tr  = y_train[train_mask]
X_val = X_train[val_mask]
y_val = y_train[val_mask]

print(f"\nEngine-based validation split:")
print(f"  Training engines  : {len(train_engines)}  → {X_tr.shape[0]} samples")
print(f"  Validation engines: {len(val_engines)}   → {X_val.shape[0]} samples")
print(f"  No overlap between train and val ✅")

# ----------------------------------------------------------------
# METRIC FUNCTIONS
# ----------------------------------------------------------------
def nasa_score(y_true, y_pred):
    """
    Official NASA PHM scoring function.
    Late predictions penalized more heavily than early predictions.
    WHY: A late warning = no time to repair = catastrophic failure.
    Lower score = better.
    """
    e = y_pred - y_true
    return float(np.sum(np.where(e < 0,
                                  np.exp(-e / 13) - 1,
                                  np.exp( e / 10) - 1)))

def evaluate(name, y_true, y_pred):
    y_pred = np.clip(y_pred, 0, 125)
    rmse   = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae    = float(mean_absolute_error(y_true, y_pred))
    ns     = nasa_score(y_true, y_pred)
    print(f"\n  {name}:")
    print(f"    RMSE       = {rmse:.2f}   (literature baseline: ~20)")
    print(f"    MAE        = {mae:.2f}   (literature baseline: ~15)")
    print(f"    NASA Score = {ns:.0f}  (literature baseline: ~500)")
    return rmse, mae, ns

# ----------------------------------------------------------------
# RANDOM FOREST
# Does not use validation — no early stopping needed.
# Trains on ALL training data.
# ----------------------------------------------------------------
print("\n" + "=" * 50)
print("Training Random Forest...")
print("=" * 50)

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=4,
    max_features=0.5,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)    # RF uses ALL training data
y_pred_rf = rf.predict(X_test)
rmse_rf, mae_rf, ns_rf = evaluate("Random Forest", y_test, y_pred_rf)

joblib.dump(rf, 'models/random_forest.pkl')
print("  ✅ Saved: models/random_forest.pkl")

# ----------------------------------------------------------------
# XGBOOST — now uses ENGINE-BASED validation for early stopping
# ----------------------------------------------------------------
print("\n" + "=" * 50)
print("Training XGBoost (engine-based validation)...")
print("=" * 50)

xgb = XGBRegressor(
    n_estimators=600,
    learning_rate=0.02,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=50,
    eval_metric='rmse',
    verbosity=0
)
# ✅ FIX: X_tr and X_val are from completely different engines
xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

y_pred_xgb = xgb.predict(X_test)
rmse_xgb, mae_xgb, ns_xgb = evaluate("XGBoost", y_test, y_pred_xgb)

joblib.dump(xgb, 'models/xgboost.pkl')
print("  ✅ Saved: models/xgboost.pkl")

# ----------------------------------------------------------------
# SUMMARY TABLE
# ----------------------------------------------------------------
print("\n" + "=" * 55)
print("COMPARISON TABLE:")
print("=" * 55)
print(f"  {'Model':20s}  {'RMSE':>7}  {'MAE':>7}  {'NASA Score':>12}")
print(f"  {'-'*20}  {'-'*7}  {'-'*7}  {'-'*12}")
print(f"  {'Random Forest':20s}  {rmse_rf:7.2f}  {mae_rf:7.2f}  {ns_rf:12.0f}")
print(f"  {'XGBoost':20s}  {rmse_xgb:7.2f}  {mae_xgb:7.2f}  {ns_xgb:12.0f}")
print(f"  {'-'*20}  {'-'*7}  {'-'*7}  {'-'*12}")
print(f"  {'Lit. baseline':20s}  {'~20':>7}  {'~15':>7}  {'~500':>12}")
print("=" * 55)

# Save results
pd.DataFrame([
    {'Model': 'Random Forest', 'RMSE': rmse_rf,  'MAE': mae_rf,  'NASA': ns_rf},
    {'Model': 'XGBoost',       'RMSE': rmse_xgb, 'MAE': mae_xgb, 'NASA': ns_xgb},
]).to_csv('data/rf_xgb_results.csv', index=False)

# ----------------------------------------------------------------
# FEATURE IMPORTANCE PLOT
# ----------------------------------------------------------------
feat_cols  = joblib.load('models/feature_cols.pkl')
flat_names = ([f'{c}_mean' for c in feat_cols]
            + [f'{c}_std'  for c in feat_cols])

imp = pd.Series(rf.feature_importances_, index=flat_names).nlargest(15).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
imp.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Top 15 Features — Random Forest', fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('notebooks/03_rf_importance.png', dpi=100, bbox_inches='tight')
plt.close()

# Scatter plots
y_pred_rf_c  = np.clip(y_pred_rf,  0, 125)
y_pred_xgb_c = np.clip(y_pred_xgb, 0, 125)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, pred, name in zip(axes, [y_pred_rf_c, y_pred_xgb_c],
                                  ['Random Forest', 'XGBoost']):
    ax.scatter(y_test, pred, alpha=0.5, s=20, color='steelblue')
    ax.plot([0, 125], [0, 125], 'r--', linewidth=1.5, label='Perfect')
    rmse_v = float(np.sqrt(mean_squared_error(y_test, pred)))
    ax.set_title(f'{name}  (RMSE={rmse_v:.2f})', fontweight='bold')
    ax.set_xlabel('True RUL')
    ax.set_ylabel('Predicted RUL')
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('notebooks/03_rf_xgb_scatter.png', dpi=100, bbox_inches='tight')
plt.close()

print("\n  ✅ Saved: notebooks/03_rf_importance.png")
print("  ✅ Saved: notebooks/03_rf_xgb_scatter.png")

# ----------------------------------------------------------------
# NAIVE BASELINE COMPARISON
# ----------------------------------------------------------------
y_naive    = np.full(len(y_test), y_test.mean())
rmse_naive = float(np.sqrt(mean_squared_error(y_test, y_naive)))
print(f"\nNaive baseline RMSE : {rmse_naive:.2f}")
print(f"RF  is {rmse_naive/rmse_rf:.1f}x better than naive baseline")
print(f"XGB is {rmse_naive/rmse_xgb:.1f}x better than naive baseline")

print("\n" + "=" * 50)
print("✅  SCRIPT 03 COMPLETE")
print("=" * 50)
print("NEXT COMMAND:  python notebooks/04_lstm.py")