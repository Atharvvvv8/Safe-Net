from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

print("=" * 60)
print("          SAFENET AI - DATASET INSPECTION")
print("=" * 60)

csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    print("\nERROR: No CSV file found inside data folder.")
    raise SystemExit(1)

print(f"\nCSV files found: {len(csv_files)}")

for file in csv_files:
    size_gb = file.stat().st_size / (1024 ** 3)
    print(f"\nFile: {file.name}")
    print(f"Size: {size_gb:.3f} GB")

dataset_file = csv_files[0]

print("\nLoading first 10,000 rows only...")

try:
    df = pd.read_csv(
        dataset_file,
        nrows=10_000,
        low_memory=False,
        encoding="utf-8"
    )
except UnicodeDecodeError:
    df = pd.read_csv(
        dataset_file,
        nrows=10_000,
        low_memory=False,
        encoding="latin-1"
    )

df.columns = df.columns.str.strip()

print("\n--- DATASET OVERVIEW ---")
print("Rows loaded:", len(df))
print("Columns:", len(df.columns))
print("Memory used:", round(
    df.memory_usage(deep=True).sum() / (1024 ** 2), 2
), "MB")

print("\n--- COLUMN NAMES ---")
for column in df.columns:
    print(column)

print("\n--- FIRST 5 ROWS ---")
print(df.head().to_string())

print("\n--- MISSING VALUES ---")
missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("No missing values in this sample.")
else:
    print(missing.sort_values(ascending=False).head(15))

print("\n--- LABEL DISTRIBUTION ---")
label_columns = [
    col for col in df.columns
    if col.lower() in ("label", "attack")
]

if label_columns:
    for col in label_columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())
else:
    print("No Label or Attack column found.")

print("\n--- DUPLICATE ROWS ---")
print("Duplicates:", df.duplicated().sum())

print("\n" + "=" * 60)
print("       DATASET INSPECTION COMPLETED!")
print("=" * 60)