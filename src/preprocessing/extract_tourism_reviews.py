
import json
import csv
from pathlib import Path

# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parents[2]

BUSINESS_CSV = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_businesses.csv"
)

REVIEW_JSON = (
    PROJECT_ROOT / "dataset" / "raw"
    / "yelp_academic_dataset_review.json"
)

OUTPUT_CSV = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_reviews.csv"
)


def main():

    # Load tourism business IDs
    tourism_business_ids = set()

    with open(BUSINESS_CSV, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            tourism_business_ids.add(row["business_id"])

    print("Tourism businesses loaded:", len(tourism_business_ids))
    print("Reading Yelp reviews...")

    total_reviews = 0
    matched_reviews = 0

    fields = [
        "review_id",
        "business_id",
        "text",
        "stars",
        "sentiment",
        "date"
    ]

    # Read large JSON file line by line
    with open(REVIEW_JSON, "r", encoding="utf-8") as infile, \
         open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as outfile:

        writer = csv.DictWriter(outfile, fieldnames=fields)
        writer.writeheader()

        for line in infile:

            total_reviews += 1
            review = json.loads(line)

            business_id = review.get("business_id")

            if business_id not in tourism_business_ids:
                continue

            stars = review.get("stars")

            if stars in [1, 2]:
                sentiment = "negative"
            elif stars == 3:
                sentiment = "neutral"
            elif stars in [4, 5]:
                sentiment = "positive"
            else:
                continue

            writer.writerow({
                "review_id": review.get("review_id"),
                "business_id": business_id,
                "text": review.get("text", ""),
                "stars": stars,
                "sentiment": sentiment,
                "date": review.get("date")
            })

            matched_reviews += 1

            if matched_reviews % 10000 == 0:
                print("Reviews extracted:", matched_reviews)

    print("\nReview extraction completed!")
    print("Total Yelp reviews scanned:", total_reviews)
    print("Tourism reviews extracted:", matched_reviews)
    print("Output saved at:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
