# ================================================================
# FILE    : notebooks/save_scaled_csv.py
# COMMAND : python notebooks/scaled_csv.py
# PURPOSE : Save scaled train and test data as CSV files
# ================================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")

# Load original clean data
train = pd.read_csv('data/train_FD001_clean.csv')
test  = pd.read_csv('data/test_FD001_clean.csv')

# Load scaler
scaler = joblib.load('models/scaler.pkl')

# Load feature columns
import json
with open('data/feature_cols.json') as f:
    feature_cols = json.load(f)

print(f"Features: {len(feature_cols)}")
print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")

# Scale train
train_scaled = train.copy()
train_scaled[feature_cols] = scaler.transform(train[feature_cols])

# Scale test
test_scaled = test.copy()
test_scaled[feature_cols] = scaler.transform(test[feature_cols])

# Save
train_scaled.to_csv('data/train_scaled.csv', index=False)
test_scaled.to_csv('data/test_scaled.csv',   index=False)

print(f"\nTrain scaled shape : {train_scaled.shape}")
print(f"Test  scaled shape : {test_scaled.shape}")
print(f"Sensor range check (should be 0-1):")
print(f"  S_2 min={train_scaled['s_2'].min():.3f} max={train_scaled['s_2'].max():.3f}")
print(f"  S_4 min={train_scaled['s_4'].min():.3f} max={train_scaled['s_4'].max():.3f}")
print(f"\n✅ Saved: data/train_scaled.csv")
print(f"✅ Saved: data/test_scaled.csv")
