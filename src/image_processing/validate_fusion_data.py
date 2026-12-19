
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    ROOT / "dataset/processed/image_features/business_image_features.npz"
)

SPLITS = {
    "Train": ROOT / "dataset/processed/multimodal/multimodal_train.csv",
    "Validation": ROOT / "dataset/processed/multimodal/multimodal_validation.csv",
    "Test": ROOT / "dataset/processed/multimodal/multimodal_test.csv"
}


def main():

    print("Loading aggregated image features...")

    data = np.load(FEATURE_FILE)

    business_ids = set(data["business_ids"].astype(str))
    features = data["features"]

    print("Business feature shape:", features.shape)
    print("Unique businesses:", len(business_ids))

    print("\n========== FUSION DATA VALIDATION ==========")

    for name, file_path in SPLITS.items():

        df = pd.read_csv(file_path)

        df["business_id"] = df["business_id"].astype(str)

        matched = df[
            df["business_id"].isin(business_ids)
        ]

        print(f"\n{name} split")
        print("Reviews:", len(df))
        print("Reviews with image features:", len(matched))
        print("Unique businesses:", matched["business_id"].nunique())

        print("\nSentiment distribution:")
        print(matched["sentiment"].value_counts())

    print("\nAll feature and review checks completed.")


if __name__ == "__main__":
    main()
