
import pandas as pd
import time

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"

print("Loading datasets...")

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")

X_train = train["clean_text"].fillna("")
y_train = train["sentiment"]

X_val = validation["clean_text"].fillna("")
y_val = validation["sentiment"]

print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

# Test C and neutral weight combinations
c_values = [0.25, 0.5, 1.0]
neutral_weights = [1.0, 2.0, 3.0, 4.0]

results = []

best_f1 = -1
best_settings = None

for c in c_values:

    for weight in neutral_weights:

        class_weights = {
            "negative": 1.0,
            "neutral": weight,
            "positive": 1.0
        }

        print(f"\nTesting C={c}, Neutral weight={weight}")

        model = LinearSVC(
            C=c,
            class_weight=class_weights,
            max_iter=3000,
            random_state=42
        )

        start = time.time()
        model.fit(X_train_tfidf, y_train)

        predictions = model.predict(X_val_tfidf)

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        neutral_f1 = f1_score(
            y_val,
            predictions,
            labels=["neutral"],
            average=None
        )[0]

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Neutral F1:", round(neutral_f1, 4))
        print("Time:", round(time.time() - start, 2))

        results.append({
            "C": c,
            "neutral_weight": weight,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "neutral_f1": neutral_f1
        })

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_settings = {
                "C": c,
                "neutral_weight": weight
            }

results_df = pd.DataFrame(results)

results_df.to_csv(
    ROOT / "results" / "svm_final_tuning_results.csv",
    index=False
)

print("\n========== FINAL TUNING RESULTS ==========")
print(results_df.sort_values(
    "macro_f1", ascending=False
).to_string(index=False))

print("\nBest settings:", best_settings)
print("Best validation Macro F1:", round(best_f1, 4))
