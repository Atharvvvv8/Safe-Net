from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
csv_file = next(DATA_DIR.glob("*.csv"), None)

if csv_file is None:
    raise FileNotFoundError("Dataset CSV not found!")

CHUNK_SIZE = 100_000

attack_counts = {}
label_counts = {}
source_counts = {}
missing_counts = {}
total_rows = 0

print("=" * 60)
print("       SAFENET AI - FULL DATASET PROFILING")
print("=" * 60)

print("\nDataset:", csv_file.name)
print("Processing in chunks of", CHUNK_SIZE, "rows...")
print("This may take some time for a 12.8 GB file.\n")

for chunk_number, chunk in enumerate(
    pd.read_csv(csv_file, chunksize=CHUNK_SIZE, low_memory=False),
    start=1
):
    chunk.columns = chunk.columns.str.strip()
    total_rows += len(chunk)

    for col in chunk.columns:
        missing_counts[col] = (
            missing_counts.get(col, 0) + int(chunk[col].isna().sum())
        )

    if "Attack" in chunk.columns:
        counts = chunk["Attack"].value_counts(dropna=False)
        for key, value in counts.items():
            attack_counts[str(key)] = (
                attack_counts.get(str(key), 0) + int(value)
            )

    if "Label" in chunk.columns:
        counts = chunk["Label"].value_counts(dropna=False)
        for key, value in counts.items():
            label_counts[str(key)] = (
                label_counts.get(str(key), 0) + int(value)
            )

    if "Dataset" in chunk.columns:
        counts = chunk["Dataset"].value_counts(dropna=False)
        for key, value in counts.items():
            source_counts[str(key)] = (
                source_counts.get(str(key), 0) + int(value)
            )

    print(
        f"Processed chunk {chunk_number} | "
        f"Total rows: {total_rows:,}"
    )

print("\n" + "=" * 60)
print("FULL DATASET RESULTS")
print("=" * 60)

print("\nTOTAL ROWS:", f"{total_rows:,}")

print("\n--- BINARY LABEL DISTRIBUTION ---")
print(pd.Series(label_counts).sort_values(ascending=False))

print("\n--- ATTACK DISTRIBUTION ---")
print(pd.Series(attack_counts).sort_values(ascending=False))

print("\n--- DATASET SOURCE DISTRIBUTION ---")
print(pd.Series(source_counts).sort_values(ascending=False))

print("\n--- MISSING VALUES ---")
missing = pd.Series(missing_counts)
missing = missing[missing > 0]

if missing.empty:
    print("No missing values found.")
else:
    print(missing.sort_values(ascending=False))

print("\nFULL DATASET PROFILING COMPLETED!")