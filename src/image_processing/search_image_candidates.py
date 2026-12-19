
import pandas as pd
import requests
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = ROOT_DIR / "dataset/processed/tourism_image_manifest.csv"
OUTPUT = ROOT_DIR / "dataset/processed/image_candidates.csv"

API_URL = "https://commons.wikimedia.org/w/api.php"

HEADERS = {
    "User-Agent": "TourismMultimodalResearch/1.0 (student project)"
}

def search_commons(query):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": 5,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 600
    }

    for attempt in range(3):
        response = requests.get(
            API_URL,
            params=params,
            headers=HEADERS,
            timeout=30
        )

        if response.status_code == 429:
            wait_time = 30 * (attempt + 1)
            print(f"Rate limited. Waiting {wait_time} seconds...")
            time.sleep(wait_time)
            continue

        response.raise_for_status()

        data = response.json()
        pages = data.get("query", {}).get("pages", {})

        candidates = []

        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            metadata = info.get("extmetadata", {})

            candidates.append({
                "title": page.get("title", ""),
                "image_url": info.get("thumburl", info.get("url", "")),
                "file_page": info.get("descriptionurl", ""),
                "artist": metadata.get("Artist", {}).get("value", ""),
                "license": metadata.get("LicenseShortName", {}).get("value", ""),
                "license_url": metadata.get("LicenseUrl", {}).get("value", "")
            })

        return candidates

    print("Skipping query after repeated rate limits.")
    return []


def main():
    businesses = pd.read_csv(MANIFEST)

    # Focus on attraction-related businesses
    keywords = [
        "Museum",
        "Park",
        "Landmark",
        "Tour",
        "Historical"
    ]

    pattern = "|".join(keywords)

    selected = businesses[
        businesses["categories"].str.contains(
            pattern, case=False, na=False
        )
    ].head(5)

    all_candidates = []

    for _, business in selected.iterrows():
        name = str(business["name"])
        city = str(business["city"])
        state = str(business["state"])

        query = f'{name} {city} {state}'

        print(f"\nSearching: {query}")

        try:
            results = search_commons(query)

            for result in results:
                result.update({
                    "business_id": business["business_id"],
                    "business_name": name,
                    "city": city,
                    "state": state,
                    "business_match_verified": False
                })
                all_candidates.append(result)

            print("Candidates found:", len(results))

        except requests.RequestException as error:
            print("Request failed:", error)

        time.sleep(10)

    df = pd.DataFrame(all_candidates)
    df.to_csv(OUTPUT, index=False)

    print("\nSearch completed.")
    print("Total candidates:", len(df))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
