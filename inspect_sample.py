
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

FILE = BASE_DIR / "data" / "processed" / "safenet_sample.csv"

print("=" * 55)
print("       SAFENET AI - SAMPLE DATA INSPECTION")
print("=" * 55)

if not FILE.exists():
    raise FileNotFoundError(f"Sample not found: {FILE}")

df = pd.read_csv(FILE, low_memory=False)

print("\n1. DATASET SHAPE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. MISSING VALUES")
print(df.isnull().sum().sum())

print("\n3. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n4. ATTACK DISTRIBUTION")
print(df["Attack"].value_counts())

print("\n5. BINARY LABEL DISTRIBUTION")
print(df["Label"].value_counts())

print("\n6. DATASET SOURCE DISTRIBUTION")
print(df["Dataset"].value_counts())

print("\n7. INFINITE VALUES")

numeric_df = df.select_dtypes(include="number")

print(
    numeric_df.isin([float("inf"), float("-inf")])
    .sum().sum()
)

print("\n8. SAMPLE INSPECTION COMPLETED!")
print("=" * 55)
