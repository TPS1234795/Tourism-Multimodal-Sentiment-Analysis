
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"
MULTIMODAL_DIR = DATA_DIR / "multimodal"
FEATURE_DIR = DATA_DIR / "image_features"

MODEL_DIR = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_FILE = MULTIMODAL_DIR / "multimodal_train.csv"
VAL_FILE = MULTIMODAL_DIR / "multimodal_validation.csv"

FEATURE_FILE = FEATURE_DIR / "business_image_features.npz"


# ==================================================
# 2. LOAD DATA
# ==================================================

print("Loading training and validation datasets...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

for df in [train_df, val_df]:
    df["business_id"] = df["business_id"].astype(str)
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].astype(str)

print("Training reviews:", len(train_df))
print("Validation reviews:", len(val_df))


# ==================================================
# 3. LOAD BUSINESS IMAGE FEATURES
# ==================================================

print("\nLoading ResNet50 business features...")

image_data = np.load(FEATURE_FILE)

business_ids = image_data["business_ids"].astype(str)
business_features = image_data["features"].astype(np.float32)

image_map = {
    business_id: vector
    for business_id, vector in zip(
        business_ids, business_features
    )
}

print("Business image features:", business_features.shape)


# ==================================================
# 4. CREATE TEXT FEATURES
# ==================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_text = vectorizer.fit_transform(
    train_df["clean_text"]
)

X_val_text = vectorizer.transform(
    val_df["clean_text"]
)

print("Training text shape:", X_train_text.shape)


# ==================================================
# 5. CREATE IMAGE FEATURE MATRICES
# ==================================================

def get_image_features(df):

    missing = set(df["business_id"]) - set(image_map)

    if missing:
        raise ValueError(
            f"Missing image features for {len(missing)} businesses"
        )

    matrix = np.stack([
        image_map[business_id]
        for business_id in df["business_id"]
    ])

    return normalize(matrix, norm="l2").astype(np.float32)


print("\nPreparing image features...")

X_train_image = get_image_features(train_df)
X_val_image = get_image_features(val_df)

print("Training image shape:", X_train_image.shape)


# ==================================================
# 6. LABELS
# ==================================================

y_train = train_df["sentiment"]
y_val = val_df["sentiment"]


# ==================================================
# 7. WEIGHTED FEATURE FUSION EXPERIMENT
# ==================================================

# Text weight is fixed at 1.
# We vary the contribution of image features.

image_weights = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0]

results = []

best_macro_f1 = -1
best_weight = None
best_model = None

print("\n========== WEIGHTED FUSION EXPERIMENT ==========")

for weight in image_weights:

    print(f"\nTesting image weight: {weight}")

    X_train_fusion = hstack([
        X_train_text,
        csr_matrix(X_train_image * weight)
    ]).tocsr()

    X_val_fusion = hstack([
        X_val_text,
        csr_matrix(X_val_image * weight)
    ]).tocsr()

    classifier = LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )

    classifier.fit(X_train_fusion, y_train)

    predictions = classifier.predict(X_val_fusion)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    results.append({
        "image_weight": weight,
        "text_weight": 1.0,
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1
    })

    print("Validation accuracy:", round(accuracy, 4))
    print("Validation Macro F1:", round(macro_f1, 4))

    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1
        best_weight = weight
        best_model = classifier


# ==================================================
# 8. SAVE EXPERIMENT RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_file = RESULT_DIR / "weighted_fusion_results.csv"

results_df.to_csv(results_file, index=False)


# ==================================================
# 9. SAVE BEST VALIDATION MODEL
# ==================================================

best_model_file = MODEL_DIR / "best_weighted_fusion_model.pkl"

joblib.dump(best_model, best_model_file)

vectorizer_file = MODEL_DIR / "weighted_fusion_tfidf.pkl"

joblib.dump(vectorizer, vectorizer_file)


config = {
    "text_weight": 1.0,
    "image_weight": best_weight,
    "C": 0.5,
    "class_weight": "balanced",
    "best_validation_macro_f1": best_macro_f1
}

config_file = MODEL_DIR / "weighted_fusion_config.pkl"

joblib.dump(config, config_file)


# ==================================================
# 10. FINAL VALIDATION SUMMARY
# ==================================================

print("\n========== FUSION OPTIMIZATION RESULTS ==========")

print(results_df.to_string(index=False))

print("\nBest image weight:", best_weight)
print("Best validation Macro F1:", round(best_macro_f1, 4))

print("\nBest model saved:", best_model_file)
print("Vectorizer saved:", vectorizer_file)
print("Configuration saved:", config_file)
print("Results saved:", results_file)

print("\nWeighted fusion experiment completed!")
