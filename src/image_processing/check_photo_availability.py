
import json
from pathlib import Path
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[2]

PHOTO_FOLDER = (
    Path.home()
    / "Downloads"
    / "Yelp-Photos"
    / "Yelp Photos"
    / "yelp_photos"
    / "photos"
)

METADATA_FILE = ROOT / "dataset" / "raw" / "yelp_photos" / "photos.json"

BUSINESS_FILE = ROOT / "dataset" / "processed" / "tourism_businesses.csv"

# Load tourism business IDs
business_df = pd.read_csv(BUSINESS_FILE)
tourism_ids = set(business_df["business_id"].dropna().astype(str))

# Load available image IDs
available_ids = {path.stem for path in PHOTO_FOLDER.glob("*.jpg")}

total_metadata = 0
total_found = 0
tourism_total = 0
tourism_found = 0
businesses_with_images = set()

print("Checking Yelp photo availability...")

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        photo_id = str(record["photo_id"])
        business_id = str(record["business_id"])

        image_exists = photo_id in available_ids

        total_metadata += 1

        if image_exists:
            total_found += 1

        if business_id in tourism_ids:
            tourism_total += 1

            if image_exists:
                tourism_found += 1
                businesses_with_images.add(business_id)

print("\n========== AVAILABILITY RESULTS ==========")
print("Total metadata:", total_metadata)
print("Metadata IDs found in image folder:", total_found)
print("Tourism metadata records:", tourism_total)
print("Tourism images found:", tourism_found)
print("Tourism businesses with available images:",
      len(businesses_with_images))
