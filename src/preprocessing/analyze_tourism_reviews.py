
import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_reviews.csv"
)

sentiment_count = Counter()
star_count = Counter()

total_reviews = 0
empty_reviews = 0
short_reviews = 0
total_words = 0
review_ids = set()
duplicate_ids = 0

with open(INPUT_FILE, "r", encoding="utf-8", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:
        total_reviews += 1

        text = (row.get("text") or "").strip()
        sentiment = row.get("sentiment")
        stars = row.get("stars")
        review_id = row.get("review_id")

        sentiment_count[sentiment] += 1
        star_count[stars] += 1

        if not text:
            empty_reviews += 1

        if len(text.split()) < 3:
            short_reviews += 1

        total_words += len(text.split())

        if review_id in review_ids:
            duplicate_ids += 1
        else:
            review_ids.add(review_id)

print("\n========== TOURISM REVIEW EDA ==========")

print("\nTotal reviews:", total_reviews)

print("\nSentiment Distribution:")
for label in ["positive", "neutral", "negative"]:
    count = sentiment_count[label]
    percentage = count / total_reviews * 100 if total_reviews else 0
    print(f"{label}: {count} ({percentage:.2f}%)")

print("\nStar Rating Distribution:")
for star in sorted(star_count):
    print(f"{star} stars: {star_count[star]}")

print("\nData Quality:")
print("Empty reviews:", empty_reviews)
print("Very short reviews (under 3 words):", short_reviews)
print("Duplicate review IDs:", duplicate_ids)

average_words = total_words / total_reviews if total_reviews else 0
print("\nAverage words per review:", round(average_words, 2))

print("\nEDA completed!")
