
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PHOTO_FILE = ROOT / "dataset/processed/tourism_photos.csv"

TRAIN_FILE = ROOT / "dataset/processed/train.csv"
VAL_FILE = ROOT / "dataset/processed/validation.csv"
TEST_FILE = ROOT / "dataset/processed/test.csv"

# Load photos and keep only images that exist
photos = pd.read_csv(PHOTO_FILE)

photos = photos[photos["image_exists"] == True].copy()

photo_businesses = set(photos["business_id"].astype(str))

print("Available tourism images:", len(photos))
print("Businesses with images:", len(photo_businesses))

splits = {
    "Train": TRAIN_FILE,
    "Validation": VAL_FILE,
    "Test": TEST_FILE
}

print("\n========== MULTIMODAL COVERAGE ==========")

for split_name, file_path in splits.items():

    reviews = pd.read_csv(file_path)

    matched = reviews[
        reviews["business_id"].astype(str).isin(photo_businesses)
    ]

    print(f"\n{split_name} split")
    print("Total reviews:", len(reviews))
    print("Reviews from businesses with images:", len(matched))
    print(
        "Unique businesses with images:",
        matched["business_id"].nunique()
    )

print("\n========== IMAGE CATEGORY COUNTS ==========")
print(photos["label"].value_counts())

print("\nCoverage analysis completed.")
