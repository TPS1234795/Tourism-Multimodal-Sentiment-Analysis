
import csv
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_reviews.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_reviews_cleaned.csv"
)


def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Keep letters, numbers, spaces and apostrophes
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def main():

    total = 0
    removed = 0
    kept = 0

    fields = [
        "review_id",
        "business_id",
        "text",
        "clean_text",
        "stars",
        "sentiment",
        "date"
    ]

    with open(INPUT_FILE, "r", encoding="utf-8", newline="") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as outfile:

        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=fields)
        writer.writeheader()

        for row in reader:

            total += 1

            original_text = row.get("text", "")
            cleaned = clean_text(original_text)

            # Remove extremely short reviews
            if len(cleaned.split()) < 3:
                removed += 1
                continue

            row["clean_text"] = cleaned

            writer.writerow({
                "review_id": row["review_id"],
                "business_id": row["business_id"],
                "text": original_text,
                "clean_text": cleaned,
                "stars": row["stars"],
                "sentiment": row["sentiment"],
                "date": row["date"]
            })

            kept += 1

            if kept % 50000 == 0:
                print("Cleaned reviews:", kept)

    print("\n========== TEXT CLEANING RESULTS ==========")
    print("Original reviews:", total)
    print("Removed short reviews:", removed)
    print("Cleaned reviews:", kept)
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
