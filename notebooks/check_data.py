# check_data.py
import pandas as pd

df = pd.read_csv("data/combined_with_failure.csv")

print("=" * 60)
print("DATA INSPECTION")
print("=" * 60)

print(f"\nShape: {df.shape}")
print(f"\nColumns ({len(df.columns)}):")
for i, col in enumerate(df.columns):
    print(f"  {i+1:3}. {col}")

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nData types:")
print(df.dtypes)

# Check for failure column
if 'failure' in df.columns:
    print(f"\nFailure distribution:")
    print(df['failure'].value_counts())
elif 'RUL' in df.columns:
    print(f"\nRUL stats:")
    print(f"  Min RUL: {df['RUL'].min()}")
    print(f"  Max RUL: {df['RUL'].max()}")
    print(f"  Failure (RUL<30): {(df['RUL'] < 30).sum()}")