from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
csv_file = next(DATA_DIR.glob("*.csv"), None)

if csv_file is None:
    raise FileNotFoundError("Dataset CSV not found!")

print("=" * 55)
print("       SAFENET AI - DATASET VALIDATION")
print("=" * 55)

df = pd.read_csv(
    csv_file,
    nrows=10000,
    low_memory=False
)

df.columns = df.columns.str.strip()

print("\n1. EXACT COLUMN NAMES")
for i, col in enumerate(df.columns):
    print(f"{i + 1}. {col!r}")

print("\n2. DATA TYPES")
print(df.dtypes.to_string())

print("\n3. DATASET SOURCE DISTRIBUTION")
if "Dataset" in df.columns:
    print(df["Dataset"].value_counts(dropna=False))

print("\n4. BINARY LABEL DISTRIBUTION")
if "Label" in df.columns:
    print(df["Label"].value_counts(dropna=False))

print("\n5. MULTICLASS ATTACK DISTRIBUTION")
if "Attack" in df.columns:
    print(df["Attack"].value_counts(dropna=False))

print("\n6. DUPLICATE COLUMN NAMES")
duplicates = df.columns[df.columns.duplicated()].tolist()
print(duplicates if duplicates else "None")

print("\n7. INFINITE NUMERIC VALUES")
numeric = df.select_dtypes(include="number")
print(
    numeric.isin([float("inf"), float("-inf")])
    .sum()
    .sum()
)

print("\n8. VALIDATION COMPLETED")
print("=" * 55)