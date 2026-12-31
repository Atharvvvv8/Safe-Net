
from pathlib import Path
import pandas as pd
import numpy as np
import json

from sklearn.model_selection import train_test_split

# ==========================================
# SAFENET AI - AUDITED PREPROCESSING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "safenet_sample.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "audited"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

print("=" * 60)
print("       SAFENET AI - AUDITED PREPROCESSING")
print("=" * 60)

# 1. LOAD DATA

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("\nOriginal shape:", df.shape)

# 2. REMOVE DUPLICATES

before = len(df)
df = df.drop_duplicates().copy()

print("Duplicates removed:", before - len(df))

# 3. CLEAN TARGETS

df["Attack"] = df["Attack"].astype(str).str.strip()
df["Label"] = pd.to_numeric(df["Label"], errors="coerce")

df = df.dropna(subset=["Attack", "Label"]).copy()

df["Label"] = df["Label"].astype(int)

if not set(df["Label"].unique()).issubset({0, 1}):
    raise ValueError("Binary labels must contain only 0 and 1.")

# 4. SEPARATE FEATURES AND TARGETS

y_binary = df["Label"].copy()
y_multiclass = df["Attack"].copy()

drop_columns = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "Dataset",
    "Attack",
    "Label"
]

X = df.drop(columns=drop_columns, errors="ignore").copy()

# 5. NUMERIC CONVERSION

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

print("\nInitial feature count:", X.shape[1])

# 6. TRAIN-TEST SPLIT FIRST
# No median imputation before splitting.

def prepare_task(X, y, task):

    print(f"\nPreparing {task.upper()} dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Determine usable columns using training data only.
    all_missing = X_train.columns[
        X_train.isna().all()
    ].tolist()

    X_train = X_train.drop(columns=all_missing)
    X_test = X_test.drop(columns=all_missing)

    # Remove constant columns using training data only.
    constant_columns = [
        col for col in X_train.columns
        if X_train[col].nunique(dropna=True) <= 1
    ]

    X_train = X_train.drop(columns=constant_columns)
    X_test = X_test.drop(columns=constant_columns)

    if X_train.shape[1] == 0:
        raise ValueError("No usable features remain.")

    # Save data without imputation.
    # Imputation will happen inside the training pipeline.

    files = {
        f"X_train_{task}.csv": X_train,
        f"X_test_{task}.csv": X_test,
        f"y_train_{task}.csv": y_train,
        f"y_test_{task}.csv": y_test
    }

    for filename, data in files.items():
        data.to_csv(OUTPUT_DIR / filename, index=False)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features remaining:", X_train.shape[1])
    print("All-missing columns removed:", all_missing)
    print("Constant columns removed:", constant_columns)

    return X_train.columns.tolist()


# 7. PREPARE BOTH TASKS

binary_features = prepare_task(X, y_binary, "binary")

multiclass_features = prepare_task(
    X, y_multiclass, "multiclass"
)

# 8. SAVE METADATA

metadata = {
    "experiment": "audited",
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "binary_features": binary_features,
    "multiclass_features": multiclass_features,
    "binary_classes": sorted(y_binary.unique().tolist()),
    "multiclass_classes": sorted(
        y_multiclass.unique().tolist()
    )
}

with open(OUTPUT_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n" + "=" * 60)
print("       AUDITED PREPROCESSING COMPLETED")
print("=" * 60)

print("\nOutput directory:", OUTPUT_DIR)
print("Binary features:", len(binary_features))
print("Multiclass features:", len(multiclass_features))
print("Attack categories:", y_multiclass.nunique())

print("\nImputation has NOT been performed here.")
print("It will be fitted using training data only.")

print("\nSAFENET AI AUDITED PREPROCESSING SUCCESSFUL!")
