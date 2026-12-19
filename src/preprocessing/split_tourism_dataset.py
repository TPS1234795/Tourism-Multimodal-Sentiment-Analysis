
import csv
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_reviews_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

# Load only the small columns needed to calculate the split
print("Reading review IDs and business IDs...")

metadata = pd.read_csv(
    INPUT_FILE,
    usecols=["business_id", "sentiment"]
)

print("Total reviews:", len(metadata))
print("Unique businesses:", metadata["business_id"].nunique())

# First split: 15% test, 85% train + validation
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split1.split(
        metadata,
        groups=metadata["business_id"]
    )
)

train_val = metadata.iloc[train_val_idx].copy()
test = metadata.iloc[test_idx].copy()

# Second split: approximately 15% of total for validation
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.17647,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(
        train_val,
        groups=train_val["business_id"]
    )
)

train = train_val.iloc[train_idx]
val = train_val.iloc[val_idx]

# Get business IDs for each split
train_businesses = set(train["business_id"].unique())
val_businesses = set(val["business_id"].unique())
test_businesses = set(test["business_id"].unique())

# Verify there is no business overlap
assert train_businesses.isdisjoint(val_businesses)
assert train_businesses.isdisjoint(test_businesses)
assert val_businesses.isdisjoint(test_businesses)

print("\nBusiness separation verified!")

# Write full review records without loading all text into RAM
train_path = OUTPUT_DIR / "train.csv"
val_path = OUTPUT_DIR / "validation.csv"
test_path = OUTPUT_DIR / "test.csv"

counts = {"train": 0, "validation": 0, "test": 0}

with open(INPUT_FILE, "r", encoding="utf-8", newline="") as infile:
    reader = csv.DictReader(infile)
    fieldnames = reader.fieldnames

    with open(train_path, "w", encoding="utf-8", newline="") as train_file, \
         open(val_path, "w", encoding="utf-8", newline="") as val_file, \
         open(test_path, "w", encoding="utf-8", newline="") as test_file:

        writers = {
            "train": csv.DictWriter(train_file, fieldnames=fieldnames),
            "validation": csv.DictWriter(val_file, fieldnames=fieldnames),
            "test": csv.DictWriter(test_file, fieldnames=fieldnames)
        }

        for writer in writers.values():
            writer.writeheader()

        for row in reader:
            business_id = row["business_id"]

            if business_id in train_businesses:
                key = "train"
            elif business_id in val_businesses:
                key = "validation"
            elif business_id in test_businesses:
                key = "test"
            else:
                continue

            writers[key].writerow(row)
            counts[key] += 1

print("\n========== DATASET SPLIT RESULTS ==========")

total = sum(counts.values())

for name, count in counts.items():
    percentage = count / total * 100
    print(f"{name}: {count} reviews ({percentage:.2f}%)")

print("Total:", total)

print("\nSentiment distribution:")
for name, dataframe in [
    ("Train", train),
    ("Validation", val),
    ("Test", test)
]:
    print(f"\n{name}:")
    print(dataframe["sentiment"].value_counts())

print("\nDataset splitting completed!")
print("Files saved in:", OUTPUT_DIR)
