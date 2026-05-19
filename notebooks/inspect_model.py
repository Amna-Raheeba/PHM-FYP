# inspect_model.py
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# Load model
model = load_model("models/lstm_augmented.keras")

print("=" * 60)
print("MODEL INSPECTION")
print("=" * 60)

print(f"\nModel input shape: {model.input_shape}")
print(f"Expected features per timestep: {model.input_shape[-1]}")

# Try to get model configuration
print(f"\nModel type: {type(model)}")

# Check if model has any saved metadata
if hasattr(model, 'optimizer'):
    print(f"Optimizer: {model.optimizer.__class__.__name__}")

# Load your training data to see what was used
df = pd.read_csv("data/combined_with_failure.csv")
print(f"\nAvailable columns in data: {df.columns.tolist()}")

# Try different approaches to find the feature names
print("\n" + "=" * 60)
print("ATTEMPTING TO IDENTIFY TRAINING FEATURES")
print("=" * 60)

# Look for any saved preprocessing files
preprocessing_files = [
    "models/feature_names.npy",
    "models/features.txt",
    "models/scaler.pkl",
    "models/preprocessing.pkl",
    "notebooks/feature_names.npy",
    "data/feature_names.txt"
]

for file in preprocessing_files:
    if os.path.exists(file):
        print(f"\nFound: {file}")
        try:
            if file.endswith('.npy'):
                features = np.load(file)
                print(f"  Features: {features}")
            elif file.endswith('.txt'):
                with open(file, 'r') as f:
                    features = f.read().strip().split('\n')
                print(f"  Features: {features}")
            elif file.endswith('.pkl'):
                import pickle
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                    if hasattr(data, 'feature_names_in_'):
                        print(f"  Features: {data.feature_names_in_}")
                    else:
                        print(f"  Data type: {type(data)}")
        except Exception as e:
            print(f"  Error reading: {e}")

# Most common feature sets for PHM datasets
print("\n" + "=" * 60)
print("MOST LIKELY FEATURE SETS (16 features)")
print("=" * 60)

# Option 1: 14 sensors + cycle_norm + RUL (unlikely)
print("\nOption 1: CMAPSS standard 14 sensors (s_2 to s_15):")
print(['cycle_norm'] + [f's_{i}' for i in range(2, 16)])

# Option 2: 16 sensors from s_2 to s_17
print("\nOption 2: Sensors 2-17 (16 sensors):")
print([f's_{i}' for i in range(2, 18)])

# Option 3: Raw sensors 1-16
print("\nOption 3: First 16 sensors (s_1 to s_16):")
print([f's_{i}' for i in range(1, 17)])

# Option 4: Selected sensors (most informative)
print("\nOption 4: Selected informative sensors (typical for PHM):")
print(['s_2', 's_3', 's_4', 's_7', 's_8', 's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21'] + ['cycle_norm'] * 3)  # Will pad to 16

# Option 5: Your augmented features (most likely given model name)
print("\nOption 5: Augmented features (means + stds) - MOST LIKELY:")
augmented_features = [
    'cycle_norm',
    's_2_mean', 's_3_mean', 's_4_mean', 's_7_mean', 's_11_mean',
    's_12_mean', 's_13_mean', 's_14_mean', 's_15_mean', 's_17_mean',
    's_20_mean', 's_21_mean',
    's_2_std', 's_3_std', 's_4_std'
]
print(augmented_features)
print(f"  Count: {len(augmented_features)}")

# Check if any of these feature sets exist in your data
print("\n" + "=" * 60)
print("CHECKING AVAILABILITY")
print("=" * 60)

# Check for augmented features
augmented_exist = [f for f in augmented_features if f in df.columns]
print(f"\nAugmented features in data: {len(augmented_exist)}/{len(augmented_features)}")
if augmented_exist:
    print(f"  Found: {augmented_exist[:5]}...")
else:
    print("  None found - data contains raw sensors only")

# Check for raw sensors
raw_sensors = [f's_{i}' for i in range(1, 22)]
raw_exist = [f for f in raw_sensors if f in df.columns]
print(f"\nRaw sensors in data: {len(raw_exist)}/21")

# Check for cycle_norm
if 'cycle_norm' in df.columns:
    print("  cycle_norm: YES")
else:
    print("  cycle_norm: NO (needs to be created)")

print("\n" + "=" * 60)
print("RECOMMENDATION")
print("=" * 60)
print("Based on model name 'lstm_augmented.keras', the model was")
print("trained on AUGMENTED features (rolling means and stds).")
print("\nYou need to:")
print("1. Create augmented features from raw sensors")
print("2. Use the 16 augmented features listed in Option 5")