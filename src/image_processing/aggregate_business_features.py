
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "dataset" / "processed" / "image_features"

FEATURE_FILE = FEATURE_DIR / "resnet50_features.npz"
METADATA_FILE = FEATURE_DIR / "resnet50_feature_metadata.csv"

OUTPUT_FEATURES = FEATURE_DIR / "business_image_features.npz"
OUTPUT_METADATA = FEATURE_DIR / "business_image_metadata.csv"


def main():

    print("Loading ResNet50 features...")

    data = np.load(FEATURE_FILE)
    features = data["features"]

    metadata = pd.read_csv(METADATA_FILE)

    if len(features) != len(metadata):
        raise ValueError("Feature and metadata row counts do not match.")

    print("Image feature shape:", features.shape)

    # Group image indices by business
    business_vectors = []
    business_records = []

    for business_id, group in metadata.groupby("business_id", sort=True):

        indices = group.index.to_numpy()

        # Average all image vectors for this business
        vectors = features[indices]

        mean_vector = vectors.mean(axis=0)

        business_vectors.append(mean_vector)

        business_records.append({
            "business_id": business_id,
            "image_count": len(indices),
            "photo_ids": ",".join(group["photo_id"].astype(str))
        })

    business_features = np.asarray(
        business_vectors,
        dtype=np.float32
    )

    business_metadata = pd.DataFrame(business_records)

    # Save aggregated features and corresponding IDs
    np.savez_compressed(
    OUTPUT_FEATURES,
    business_ids=business_metadata["business_id"].astype(str).to_numpy(dtype=str),
    features=business_features
)
    business_metadata.to_csv(
        OUTPUT_METADATA,
        index=False
    )

    print("\n========== BUSINESS FEATURE RESULTS ==========")
    print("Businesses with image features:", len(business_metadata))
    print("Aggregated feature shape:", business_features.shape)
    print("Total images represented:", business_metadata["image_count"].sum())

    print("\nImages per business:")
    print(business_metadata["image_count"].describe())

    print("\nSaved:", OUTPUT_FEATURES)
    print("Saved:", OUTPUT_METADATA)

    print("\nBusiness image feature aggregation completed!")


if __name__ == "__main__":
    main()
