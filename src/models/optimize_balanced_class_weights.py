
from pathlib import Path
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/processed/multimodal"
MODEL_DIR = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_DIR / "multimodal_train.csv")
val = pd.read_csv(DATA_DIR / "multimodal_validation.csv")

for df in [train, val]:
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].astype(str)

X_train_text = train["clean_text"]
X_val_text = val["clean_text"]

y_train = train["sentiment"]
y_val = val["sentiment"]

print("Creating TF-IDF features...")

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

# Calculate balanced weights from training labels
import numpy as np

classes = np.array(["negative", "neutral", "positive"])

balanced_values = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

balanced_weights = dict(zip(classes, balanced_values))

print("Base balanced class weights:", balanced_weights)

balanced_weights = dict(zip(classes, balanced_values))

print("\nOriginal balanced weights:")
print(balanced_weights)

# Multiply only the neutral class weight
neutral_multipliers = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]

results = []
best_score = -1
best_multiplier = None
best_model = None

print("\n========== BALANCED CLASS WEIGHT EXPERIMENT ==========")

for multiplier in neutral_multipliers:

    weights = balanced_weights.copy()
    weights["neutral"] *= multiplier

    model = LinearSVC(
        C=0.5,
        class_weight=weights,
        max_iter=3000,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )

    neutral_f1 = f1_score(
        y_val,
        predictions,
        labels=["neutral"],
        average="macro",
        zero_division=0
    )

    results.append({
        "neutral_multiplier": multiplier,
        "neutral_class_weight": weights["neutral"],
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1,
        "neutral_f1": neutral_f1
    })

    print(f"\nNeutral multiplier: {multiplier}")
    print("Class weights:", weights)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))

    if macro_f1 > best_score:
        best_score = macro_f1
        best_multiplier = multiplier
        best_model = model

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "balanced_class_weight_results.csv",
    index=False
)

joblib.dump(
    best_model,
    MODEL_DIR / "best_balanced_svm_model.pkl"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "balanced_svm_tfidf.pkl"
)

joblib.dump(
    {
        "balanced_weights": balanced_weights,
        "neutral_multiplier": best_multiplier,
        "best_validation_macro_f1": best_score
    },
    MODEL_DIR / "balanced_svm_config.pkl"
)

print("\n========== BEST CONFIGURATION ==========")
print("Neutral multiplier:", best_multiplier)
print("Best validation Macro F1:", round(best_score, 4))
print("\n", results_df.to_string(index=False))
print("\nBalanced class-weight optimization completed!")
