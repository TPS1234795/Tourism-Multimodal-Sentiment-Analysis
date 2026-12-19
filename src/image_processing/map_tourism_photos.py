
import json
from pathlib import Path

import pandas as pd

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Input files
BUSINESS_FILE = ROOT / "dataset" / "processed" / "tourism_businesses.csv"
PHOTO_METADATA_FILE = ROOT / "dataset" / "raw" / "yelp_photos" / "photos.json"

# Your already-extracted Yelp photo images
PHOTO_FOLDER = (
    Path.home()
    / "Downloads"
    / "Yelp-Photos"
    / "Yelp Photos"
    / "yelp_photos"
    / "photos"
)

# Output file
OUTPUT_FOLDER = ROOT / "dataset" / "processed"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "tourism_photos.csv"


def main():
    print("Loading tourism businesses...")

    businesses = pd.read_csv(BUSINESS_FILE)

    if "business_id" not in businesses.columns:
        raise ValueError(
            "business_id column not found in tourism_businesses.csv"
        )

    tourism_business_ids = set(
        businesses["business_id"].dropna().astype(str)
    )

    print("Tourism businesses:", len(tourism_business_ids))

    print("\nReading Yelp photo metadata...")

    matched_photos = []
    total_metadata = 0
    missing_images = 0

    with open(PHOTO_METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            total_metadata += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            business_id = str(record.get("business_id", ""))

            # Keep only photos belonging to tourism businesses
            if business_id not in tourism_business_ids:
                continue

            photo_id = record.get("photo_id", "")

            if not photo_id:
                continue

            image_path = PHOTO_FOLDER / f"{photo_id}.jpg"
            image_exists = image_path.is_file()

            if not image_exists:
                missing_images += 1

            matched_photos.append({
                "photo_id": photo_id,
                "business_id": business_id,
                "caption": record.get("caption", ""),
                "label": record.get("label", ""),
                "image_path": str(image_path),
                "image_exists": image_exists
            })

    photos_df = pd.DataFrame(matched_photos)

    photos_df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== PHOTO MAPPING RESULTS ==========")
    print("Total metadata records:", total_metadata)
    print("Tourism photos matched:", len(photos_df))
    print("Images found:", len(photos_df) - missing_images)
    print("Images missing:", missing_images)

    if not photos_df.empty:
        print("\nPhoto labels:")
        print(photos_df["label"].value_counts())

        print("\nUnique tourism businesses with photos:",
              photos_df["business_id"].nunique())

    print("\nSaved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
