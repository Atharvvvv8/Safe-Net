
from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
FILE = DATA_DIR / "X_train_binary.csv"

print("=" * 60)
print("       SAFENET AI - FEATURE DIAGNOSTICS")
print("=" * 60)

# Check file
if not FILE.exists():
    print("\nERROR: Training dataset not found!")
    print("Expected file:", FILE)
    raise SystemExit

# Load training features
df = pd.read_csv(FILE)

limit = np.finfo(np.float32).max

print("\nDataset shape:", df.shape)
print("Float32 maximum:", limit)

# Check non-finite values
print("\n--- NON-FINITE VALUES ---")

non_finite = []

for col in df.columns:
    values = pd.to_numeric(df[col], errors="coerce")
    count = (~np.isfinite(values)).sum()

    if count:
        non_finite.append((col, int(count)))

if non_finite:
    for col, count in non_finite:
        print(f"{col}: {count}")
else:
    print("No non-finite values found.")

# Check extremely large values
print("\n--- EXTREMELY LARGE VALUES ---")

large_features = []

for col in df.columns:
    values = pd.to_numeric(df[col], errors="coerce")
    valid = values[np.isfinite(values)]

    if len(valid):
        maximum = valid.abs().max()

        if maximum > limit:
            large_features.append((col, maximum))

if large_features:
    for col, maximum in large_features:
        print(f"{col}: {maximum}")
else:
    print("No values exceed float32 range.")

# Show largest feature values
print("\n--- TOP 10 LARGEST FEATURE VALUES ---")

max_values = df.abs().max().sort_values(ascending=False)
print(max_values.head(10).to_string())

# Data types
print("\n--- DATA TYPES ---")
print(df.dtypes.value_counts())

print("\nDIAGNOSTICS COMPLETED")
print("=" * 60)
