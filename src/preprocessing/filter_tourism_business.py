
import json
import csv
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

BUSINESS_FILE = (
    PROJECT_ROOT / "dataset" / "raw"
    / "yelp_academic_dataset_business.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "tourism_businesses.csv"
)

# Tourism-related categories
TOURISM_KEYWORDS = [
    "Hotels & Travel",
    "Tours",
    "Museums",
    "Landmarks & Historical Buildings",
    "Parks",
    "Historical Tours",
    "Travel Services",
    "Visitor Centers",
    "Resorts",
    "Bed & Breakfast"
]

def is_tourism_business(categories):
    if not categories:
        return False

    category_list = [
        category.strip().lower()
        for category in categories.split(",")
    ]

    return any(
        keyword.lower() in category
        for category in category_list
        for keyword in TOURISM_KEYWORDS
    )

def main():
    if not BUSINESS_FILE.exists():
        print("Business JSON file not found!")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    fields = [
        "business_id",
        "name",
        "city",
        "state",
        "stars",
        "review_count",
        "categories"
    ]

    with open(BUSINESS_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as outfile:

        writer = csv.DictWriter(outfile, fieldnames=fields)
        writer.writeheader()

        for line in infile:
            business = json.loads(line)

            categories = business.get("categories", "")

            if is_tourism_business(categories):
                writer.writerow({
                    "business_id": business.get("business_id"),
                    "name": business.get("name"),
                    "city": business.get("city"),
                    "state": business.get("state"),
                    "stars": business.get("stars"),
                    "review_count": business.get("review_count"),
                    "categories": categories
                })

                count += 1

    print("\nTourism business filtering completed!")
    print("Total tourism businesses:", count)
    print("Output saved at:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
