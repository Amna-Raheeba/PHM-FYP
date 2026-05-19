# ============================================================
# FILE: 01_data_loading.py
# FOLDER: PHM_FYP/notebooks/
# PURPOSE: Load NASA FD-001 dataset, explore it, and create
#          the RUL (Remaining Useful Life) target column.
# RUN IN: VS Code terminal OR Jupyter Notebook
# COMMAND: python notebooks/01_load_clean.py
# ============================================================

# --- WHY THESE IMPORTS? ---
import pandas as pd        # pandas = table/spreadsheet in Python. Loads .txt files as dataframes.
import numpy as np         # numpy = numbers + math operations on arrays
import matplotlib.pyplot as plt  # matplotlib = draw graphs and charts
import seaborn as sns      # seaborn = prettier charts, built on matplotlib
import os                  # os = work with files and folders

# ============================================================
# STEP 1: DEFINE COLUMN NAMES
# WHY: FD-001 .txt files have NO column headers.
#      We must assign them manually.
# WHAT: 26 columns = unit_nr + time_cycles + 3 settings + 21 sensors
# ============================================================

col_names = (
    ['unit_nr', 'time_cycles', 'setting_1', 'setting_2', 'setting_3']
    + ['s_' + str(i) for i in range(1, 22)]
)

print("Column names defined:")
print(col_names)
print(f"\nTotal columns: {len(col_names)}")

# ============================================================
# STEP 2: LOAD TRAINING AND TEST DATA
# WHY: sep='\s+' means columns are separated by spaces (not commas).
#      header=None means the file has no header row.
# WHERE: Files must be in PHM_FYP/data/ folder
# ============================================================

# --- Make sure the data folder exists ---
data_path = "data"
if not os.path.exists(data_path):
    os.makedirs(data_path)
    print(f"\nCreated folder: {data_path}")
    print(">>> PLEASE place these 3 files inside the 'data' folder:")
    print("    1. train_FD001.txt")
    print("    2. test_FD001.txt")
    print("    3. RUL_FD001.txt")
    print("Download from: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data")
    exit()

try:
    train = pd.read_csv(
        f"{data_path}/train_FD001.txt",
        sep=r'\s+',          # columns separated by whitespace
        header=None,          # no header row in the file
        names=col_names       # our column names from above
    )

    test = pd.read_csv(
        f"{data_path}/test_FD001.txt",
        sep=r'\s+',
        header=None,
        names=col_names
    )

    # RUL_FD001.txt has ONE number per line = true RUL for each test engine
    rul_truth = pd.read_csv(
        f"{data_path}/RUL_FD001.txt",
        header=None,
        names=['RUL']
    )

    print("\n✅ Data loaded successfully!")
    print(f"Training data shape: {train.shape}  → {train.shape[0]} rows, {train.shape[1]} columns")
    print(f"Test data shape:     {test.shape}")
    print(f"RUL truth shape:     {rul_truth.shape}  → {rul_truth.shape[0]} engines")

except FileNotFoundError as e:
    print(f"\n❌ ERROR: File not found — {e}")
    print("Please download FD-001 files and place them in the 'data' folder.")
    exit()

# ============================================================
# STEP 3: EXPLORE THE DATA
# WHY: Before any ML model, we must understand what the data looks like.
# ============================================================

print("\n" + "="*60)
print("TRAINING DATA — First 5 rows:")
print("="*60)
print(train.head())

print("\n" + "="*60)
print("BASIC STATISTICS (mean, min, max of each column):")
print("="*60)
print(train.describe())

print("\n" + "="*60)
print("MISSING VALUES CHECK:")
print("="*60)
missing = train.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "✅ No missing values found!")

# ============================================================
# STEP 4: CREATE THE RUL COLUMN FOR TRAINING DATA
# WHY: RUL = Remaining Useful Life = how many cycles left before failure.
#      It is NOT in the file — we calculate it ourselves.
# FORMULA: RUL = max_cycle_of_that_engine - current_cycle
# EXAMPLE: Engine 5 ran 200 cycles total. At cycle 150, RUL = 200-150 = 50.
# ============================================================

# For each engine (unit_nr), find the maximum cycle it reached (= failure cycle)
max_cycles = train.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycles.columns = ['unit_nr', 'max_cycle']

# Merge this info back into the main dataframe
train = train.merge(max_cycles, on='unit_nr', how='left')

# Calculate RUL
train['RUL'] = train['max_cycle'] - train['time_cycles']

# We no longer need max_cycle column
train.drop('max_cycle', axis=1, inplace=True)

print("\n" + "="*60)
print("AFTER ADDING RUL COLUMN — First 5 rows:")
print("="*60)
print(train[['unit_nr', 'time_cycles', 'RUL']].head(10))

print(f"\nRUL statistics:")
print(f"  Maximum RUL: {train['RUL'].max()} cycles")
print(f"  Minimum RUL: {train['RUL'].min()} cycles (should be 0 = failure point)")
print(f"  Average RUL: {train['RUL'].mean():.1f} cycles")

# ============================================================
# STEP 5: APPLY PIECEWISE LINEAR RUL CAP
# WHY: Engines behave NORMALLY when they are far from failure.
#      We only care about the degradation phase (last 125 cycles).
#      Capping RUL at 125 is the STANDARD technique in all FD-001 papers.
#      Without this cap, the model tries to predict "engine is fine = 400 cycles"
#      which adds noise and hurts accuracy.
# ============================================================

RUL_CAP = 125

train['RUL'] = train['RUL'].clip(upper=RUL_CAP)

print(f"\n✅ RUL capped at {RUL_CAP}")
print(f"New RUL max: {train['RUL'].max()}")

# ============================================================
# STEP 6: IDENTIFY CONSTANT SENSORS (to remove later)
# WHY: Some sensors don't change at all in FD-001 (flat line).
#      They give the model zero useful information.
#      Keeping them adds noise. We identify and remove them.
# ============================================================

sensor_cols = ['s_' + str(i) for i in range(1, 22)]
sensor_std = train[sensor_cols].std()

constant_sensors = sensor_std[sensor_std < 0.01].index.tolist()
useful_sensors   = sensor_std[sensor_std >= 0.01].index.tolist()

print(f"\nSensors with near-zero variance (WILL BE REMOVED): {constant_sensors}")
print(f"Useful sensors (WILL BE KEPT): {useful_sensors}")
print(f"Total useful sensors: {len(useful_sensors)}")

# ============================================================
# STEP 7: VISUALIZE SENSOR DEGRADATION
# WHY: This is a KEY visual — shows that sensors change as
#      engines approach failure. This PROVES the data is meaningful
#      for RUL prediction.
# ============================================================

print("\n📊 Generating sensor degradation plots...")

fig, axes = plt.subplots(3, 3, figsize=(16, 10))
fig.suptitle('NASA FD-001: Sensor Readings Over Time\n(Each color = one engine)', fontsize=14, fontweight='bold')

# Pick 9 informative sensors to plot
plot_sensors = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_9', 's_11', 's_12', 's_15']

# Plot 5 random engines to see degradation trends
sample_engines = train['unit_nr'].sample(5, random_state=42).values

for idx, sensor in enumerate(plot_sensors):
    ax = axes[idx // 3][idx % 3]
    for eng in sample_engines:
        engine_data = train[train['unit_nr'] == eng]
        ax.plot(engine_data['time_cycles'], engine_data[sensor], alpha=0.7, linewidth=0.8)
    ax.set_title(f'{sensor}', fontsize=10, fontweight='bold')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Sensor Value')

plt.tight_layout()
plt.savefig('notebooks/sensor_degradation_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Plot saved: notebooks/sensor_degradation_plot.png")

# ============================================================
# STEP 8: VISUALIZE RUL DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
train['RUL'].hist(bins=50, color='steelblue', edgecolor='white')
plt.title('RUL Distribution in Training Data', fontweight='bold')
plt.xlabel('Remaining Useful Life (cycles)')
plt.ylabel('Count')

plt.subplot(1, 2, 2)
# Show how many engines we have and their max lifetimes
max_cycles_per_engine = train.groupby('unit_nr')['time_cycles'].max()
max_cycles_per_engine.hist(bins=30, color='coral', edgecolor='white')
plt.title('Engine Lifetime Distribution', fontweight='bold')
plt.xlabel('Total Cycles Until Failure')
plt.ylabel('Number of Engines')

plt.tight_layout()
plt.savefig('notebooks/rul_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Plot saved: notebooks/rul_distribution.png")

# ============================================================
# STEP 9: SAVE PROCESSED DATA
# WHY: Save the cleaned data so we don't repeat this step
#      in every notebook. Next script loads train_processed.csv.
# ============================================================

train.to_csv('data/train_processed.csv', index=False)
test.to_csv('data/test_processed.csv', index=False)
rul_truth.to_csv('data/rul_truth.csv', index=False)

print("\n✅ Processed data saved:")
print("   data/train_processed.csv")
print("   data/test_processed.csv")
print("   data/rul_truth.csv")

print("\n" + "="*60)
print("✅ STEP 1 COMPLETE — DATA LOADING DONE!")
print("="*60)
print("Next: Run notebooks/02_preprocess.py")