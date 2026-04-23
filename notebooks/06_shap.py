# ================================================================
# FILE    : notebooks/06_shap.py
# COMMAND : python notebooks/06_shap.py
# RUN FROM: PHM_FYP\
# ================================================================
# WHAT THIS DOES:
#   Explains WHY the model predicts a specific RUL for each engine.
#   Generates 3 plots — all saved to notebooks\ folder.
#   The previous crash (1 million pixel image) is fully fixed.
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')    # MUST be before any other matplotlib import
import matplotlib.pyplot as plt
import shap
import joblib, os, warnings
warnings.filterwarnings('ignore')

os.makedirs('notebooks', exist_ok=True)

# ----------------------------------------------------------------
# LOAD
# ----------------------------------------------------------------
required = ['data/X_train_flat.npy', 'data/X_test_flat.npy',
            'data/y_test.npy', 'models/xgboost.pkl', 'models/feature_cols.pkl']
for f in required:
    if not os.path.exists(f):
        print(f"❌ {f} not found.")
        print("   Run Scripts 02 and 03 first.")
        exit(1)

X_train_flat = np.load('data/X_train_flat.npy')
X_test_flat  = np.load('data/X_test_flat.npy')
y_test       = np.load('data/y_test.npy')
xgb          = joblib.load('models/xgboost.pkl')
feat_cols    = joblib.load('models/feature_cols.pkl')

# Build feature names: one _mean and one _std per sensor
flat_names = ([f'{c}_mean' for c in feat_cols]
            + [f'{c}_std'  for c in feat_cols])

print(f"Test engines : {X_test_flat.shape[0]}")
print(f"Features     : {len(flat_names)}")

# ----------------------------------------------------------------
# CALCULATE SHAP VALUES
#
# SHAP answers: "which features pushed THIS prediction up or down?"
# Positive SHAP = feature INCREASED predicted RUL (healthy sign)
# Negative SHAP = feature DECREASED predicted RUL (bad sign)
#
# TreeExplainer is fast and exact for XGBoost.
# shap_values shape: (100 engines, n_features)
# ----------------------------------------------------------------
print("\nCalculating SHAP values (takes 2-5 minutes)...")
explainer   = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test_flat)
base_val    = float(explainer.expected_value)

print(f"  ✅ SHAP values: {shap_values.shape}")
print(f"  Base value (avg prediction): {base_val:.1f} cycles")

np.save('data/shap_values.npy', shap_values)
pd.DataFrame(shap_values, columns=flat_names).to_csv('data/shap_df.csv', index=False)

# ----------------------------------------------------------------
# PLOT 1 — BAR CHART (overall importance)
# Shows which features matter most across all 100 test engines.
# ----------------------------------------------------------------
plt.figure(figsize=(10, 5))
shap.summary_plot(shap_values, X_test_flat,
                  feature_names=flat_names,
                  max_display=15,
                  plot_type="bar",
                  show=False)          # show=False = save to file, don't open window
plt.title('SHAP Feature Importance — FD001 Test Engines',
          fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig('notebooks/06_shap_bar.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✅ Saved: notebooks/06_shap_bar.png")

# ----------------------------------------------------------------
# PLOT 2 — BEESWARM (direction and magnitude)
# Red dots = high sensor value, Blue = low sensor value.
# Position on x-axis = how much that feature changed the prediction.
# ----------------------------------------------------------------
plt.figure(figsize=(10, 5))
shap.summary_plot(shap_values, X_test_flat,
                  feature_names=flat_names,
                  max_display=15,
                  show=False)
plt.title('SHAP Beeswarm — Feature Impact Direction',
          fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig('notebooks/06_shap_beeswarm.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✅ Saved: notebooks/06_shap_beeswarm.png")

# ----------------------------------------------------------------
# PLOT 3 — WATERFALL (single most critical engine)
#
# THE CRASH FIX — 3 rules applied:
#   Rule 1: Create plt.figure(figsize=...) BEFORE calling shap plot
#   Rule 2: Always use max_display=10 (not all features)
#   Rule 3: Call plt.gcf().set_size_inches() AFTER to force size
#
# If SHAP's waterfall still fails for any reason, the manual
# backup version below will run instead — it NEVER crashes.
# ----------------------------------------------------------------
y_pred       = np.clip(xgb.predict(X_test_flat), 0, 125)
critical_idx = int(np.argmin(y_pred))   # engine with lowest predicted RUL

print(f"\nMost critical engine: #{critical_idx + 1}")
print(f"  True RUL      = {y_test[critical_idx]:.0f} cycles")
print(f"  Predicted RUL = {y_pred[critical_idx]:.1f} cycles")

try:
    explanation = shap.Explanation(
        values        = shap_values[critical_idx],
        base_values   = base_val,
        data          = X_test_flat[critical_idx],
        feature_names = flat_names
    )
    plt.figure(figsize=(10, 5))          # RULE 1: create figure first
    shap.waterfall_plot(explanation,
                        max_display=10,  # RULE 2: max 10 features
                        show=False)
    plt.gcf().set_size_inches(10, 5)     # RULE 3: force size after plot
    plt.title(
        f'SHAP Waterfall — Engine #{critical_idx+1}  '
        f'(Predicted={y_pred[critical_idx]:.0f}, True={y_test[critical_idx]:.0f})',
        fontweight='bold', fontsize=10)
    plt.tight_layout()
    plt.savefig('notebooks/06_shap_waterfall.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("  ✅ Saved: notebooks/06_shap_waterfall.png")

except Exception as e:
    print(f"  ⚠️  SHAP waterfall had an issue: {e}")
    print("      Using manual backup plot instead...")
    plt.close('all')

# ----------------------------------------------------------------
# MANUAL WATERFALL BACKUP — pure matplotlib, never crashes
# This is also the plot you can customise freely.
# ----------------------------------------------------------------
sv     = shap_values[critical_idx]
top_i  = np.argsort(np.abs(sv))[-10:]    # top 10 by absolute value
names  = [flat_names[i] for i in top_i]
vals   = [sv[i]          for i in top_i]
colors = ['#C00000' if v < 0 else '#375623' for v in vals]

fig, ax = plt.subplots(figsize=(10, 5))
y_pos = np.arange(len(names))
ax.barh(y_pos, vals, color=colors, height=0.6, edgecolor='white')
ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=9)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('SHAP value  (negative = reduces RUL, positive = increases RUL)')
ax.set_title(
    f'Why does model predict RUL={y_pred[critical_idx]:.0f} for Engine #{critical_idx+1}?\n'
    f'(True RUL={y_test[critical_idx]:.0f}  |  Base={base_val:.1f})',
    fontweight='bold', fontsize=10)
for i, v in enumerate(vals):
    ax.text(v + (0.3 if v >= 0 else -0.3), i,
            f'{v:+.2f}', va='center',
            ha='left' if v >= 0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig('notebooks/06_shap_waterfall_manual.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✅ Saved: notebooks/06_shap_waterfall_manual.png")

# ----------------------------------------------------------------
# PRINT INTERPRETATION (use this text in your paper and viva)
# ----------------------------------------------------------------
print("\n" + "=" * 55)
print(f"EXPLANATION FOR ENGINE #{critical_idx + 1}:")
print("=" * 55)
print(f"  Average model prediction (base):  {base_val:.1f} cycles")
print(f"  Adjusted prediction for this engine: {y_pred[critical_idx]:.1f} cycles")
print(f"  True remaining life:              {y_test[critical_idx]:.1f} cycles")

print("\n  TOP FEATURES REDUCING RUL (degradation signs):")
for i in np.argsort(sv)[:5]:
    print(f"    {flat_names[i]:28s}  SHAP = {sv[i]:+.2f}")

print("\n  TOP FEATURES INCREASING RUL (healthy signs):")
for i in np.argsort(sv)[-5:][::-1]:
    print(f"    {flat_names[i]:28s}  SHAP = {sv[i]:+.2f}")

print("\n" + "=" * 50)
print("✅  SCRIPT 06 COMPLETE")
print("=" * 50)
print("NEXT COMMAND:  python notebooks/07_llm.py")
print("(or: streamlit run dashboard/app.py   to launch the dashboard)")