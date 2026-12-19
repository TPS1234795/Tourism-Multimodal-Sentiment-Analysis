
import pandas as pd
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Input and output paths
INPUT_FILE = ROOT_DIR / "dataset" / "processed" / "tourism_businesses.csv"
OUTPUT_DIR = ROOT_DIR / "dataset" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "tourism_image_manifest.csv"

def main():
    print("Loading tourism businesses...")

    businesses = pd.read_csv(INPUT_FILE)

    # Keep the fields needed for image identification
    manifest = businesses[
        [
            "business_id",
            "name",
            "city",
            "state",
            "categories"
        ]
    ].copy()

    # Add fields that will be filled after image collection
    manifest["image_path"] = ""
    manifest["image_source"] = ""
    manifest["image_id"] = ""

    # Remove duplicate business records
    manifest = manifest.drop_duplicates(subset="business_id")

    # Save image manifest
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_FILE, index=False)

    print("\nImage manifest created successfully!")
    print("Total businesses:", len(manifest))
    print("Output:", OUTPUT_FILE)

    print("\nSample records:")
    print(manifest.head().to_string(index=False))

if __name__ == "__main__":
    main()
