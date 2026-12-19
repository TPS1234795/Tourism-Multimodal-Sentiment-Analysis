
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed" / "multimodal"
MODEL_DIR = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "multimodal_train.csv"
VAL_FILE = DATA_DIR / "multimodal_validation.csv"

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

for df in [train_df, val_df]:
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].astype(str)

X_train_text = train_df["clean_text"]
X_val_text = val_df["clean_text"]

y_train = train_df["sentiment"]
y_val = val_df["sentiment"]

# Fit TF-IDF on training data only
print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)

print("Training feature shape:", X_train.shape)

# Neutral class weight experiments
neutral_weights = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]

results = []

best_score = -1
best_weight = None
best_model = None

print("\n========== NEUTRAL CLASS WEIGHT EXPERIMENT ==========")

for weight in neutral_weights:

    class_weights = {
        "negative": 1.0,
        "neutral": weight,
        "positive": 1.0
    }

    model = LinearSVC(
        C=0.5,
        class_weight=class_weights,
        max_iter=3000,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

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
        average=None,
        zero_division=0
    )[0]

    results.append({
        "neutral_weight": weight,
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1,
        "neutral_f1": neutral_f1
    })

    print(f"\nNeutral weight: {weight}")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))

    if macro_f1 > best_score:
        best_score = macro_f1
        best_weight = weight
        best_model = model

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "neutral_weight_results.csv",
    index=False
)

# Save best validation model and configuration
import joblib

joblib.dump(
    best_model,
    MODEL_DIR / "best_neutral_weight_model.pkl"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "neutral_weight_tfidf.pkl"
)

joblib.dump(
    {
        "neutral_weight": best_weight,
        "C": 0.5,
        "best_validation_macro_f1": best_score
    },
    MODEL_DIR / "neutral_weight_config.pkl"
)

print("\n========== BEST CONFIGURATION ==========")
print("Best neutral weight:", best_weight)
print("Best validation Macro F1:", round(best_score, 4))

print("\nAll experiment results:")
print(results_df.to_string(index=False))

print("\nNeutral class weight optimization completed!")
