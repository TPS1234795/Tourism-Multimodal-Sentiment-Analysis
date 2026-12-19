
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "dataset" / "processed"
OUTPUT = PROCESSED / "multimodal"

OUTPUT.mkdir(parents=True, exist_ok=True)

PHOTO_FILE = PROCESSED / "tourism_photos.csv"

SPLITS = {
    "train": PROCESSED / "train.csv",
    "validation": PROCESSED / "validation.csv",
    "test": PROCESSED / "test.csv"
}


def main():

    print("Loading tourism photo dataset...")

    photos = pd.read_csv(PHOTO_FILE)

    # Keep only images that actually exist
    photos = photos[
        photos["image_exists"].astype(str).str.lower() == "true"
    ].copy()

    # Remove missing IDs and paths
    photos = photos.dropna(
        subset=["business_id", "photo_id", "image_path"]
    )

    photos["business_id"] = photos["business_id"].astype(str)

    # Verify image files
    photos = photos[
        photos["image_path"].apply(
            lambda path: Path(path).is_file()
        )
    ]

    # Create one image list per business
    business_images = (
        photos.groupby("business_id")
        .agg(
            image_paths=("image_path", list),
            photo_ids=("photo_id", list),
            photo_count=("photo_id", "count")
        )
        .reset_index()
    )

    print("Businesses with available images:",
          len(business_images))

    print("Available images:", len(photos))

    print("\nPreparing review splits...")

    for split_name, input_file in SPLITS.items():

        reviews = pd.read_csv(input_file)

        reviews["business_id"] = reviews["business_id"].astype(str)

        # Connect reviews to their business-level images
        merged = reviews.merge(
            business_images,
            on="business_id",
            how="inner"
        )

        # Keep essential columns
        columns = [
            "review_id",
            "business_id",
            "clean_text",
            "stars",
            "sentiment",
            "image_paths",
            "photo_ids",
            "photo_count"
        ]

        merged = merged[columns]

        # Save CSV
        output_file = OUTPUT / f"multimodal_{split_name}.csv"

        merged.to_csv(output_file, index=False)

        print(f"\n{split_name.upper()} RESULTS")
        print("Original reviews:", len(reviews))
        print("Multimodal reviews:", len(merged))
        print("Unique businesses:", merged["business_id"].nunique())
        print("Saved:", output_file)

    print("\nMultimodal dataset preparation completed!")


if __name__ == "__main__":
    main()
