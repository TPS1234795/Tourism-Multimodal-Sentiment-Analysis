
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ------------------------------------------------
# 1. Paths and configuration
# ------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"
MULTIMODAL_DIR = DATA_DIR / "multimodal"
FEATURE_DIR = DATA_DIR / "image_features"

MODEL_DIR = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = FEATURE_DIR / "business_image_features.npz"

SPLITS = {
    "train": MULTIMODAL_DIR / "multimodal_train.csv",
    "validation": MULTIMODAL_DIR / "multimodal_validation.csv",
    "test": MULTIMODAL_DIR / "multimodal_test.csv"
}

LABELS = ["negative", "neutral", "positive"]

# ------------------------------------------------
# 2. Load business image features
# ------------------------------------------------

print("Loading business image features...")

image_data = np.load(FEATURE_FILE)

business_ids = image_data["business_ids"].astype(str)
business_vectors = image_data["features"].astype(np.float32)

business_feature_map = {
    business_id: vector
    for business_id, vector in zip(
        business_ids, business_vectors
    )
}

print("Business image features:", business_vectors.shape)

# ------------------------------------------------
# 3. Load review datasets
# ------------------------------------------------

print("\nLoading multimodal review datasets...")

train_df = pd.read_csv(SPLITS["train"])
val_df = pd.read_csv(SPLITS["validation"])
test_df = pd.read_csv(SPLITS["test"])

for df in [train_df, val_df, test_df]:

    df["business_id"] = df["business_id"].astype(str)
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].astype(str)

    missing = set(df["business_id"]) - set(business_feature_map)

    if missing:
        raise ValueError(
            f"Missing image features for {len(missing)} businesses."
        )

print("Train reviews:", len(train_df))
print("Validation reviews:", len(val_df))
print("Test reviews:", len(test_df))

# ------------------------------------------------
# 4. Prepare text features
# ------------------------------------------------

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_text = vectorizer.fit_transform(train_df["clean_text"])

X_val_text = vectorizer.transform(val_df["clean_text"])

X_test_text = vectorizer.transform(test_df["clean_text"])

print("Text feature shape:", X_train_text.shape)

# ------------------------------------------------
# 5. Prepare image features
# ------------------------------------------------

def get_image_matrix(df):

    matrix = np.stack([
        business_feature_map[business_id]
        for business_id in df["business_id"]
    ])

    # L2 normalization
    matrix = normalize(matrix, norm="l2")

    return matrix.astype(np.float32)


print("\nPreparing image feature matrices...")

X_train_image = get_image_matrix(train_df)
X_val_image = get_image_matrix(val_df)
X_test_image = get_image_matrix(test_df)

print("Image feature shape:", X_train_image.shape)

# ------------------------------------------------
# 6. Prepare multimodal fusion features
# ------------------------------------------------

print("\nCombining text and image features...")

X_train_fusion = hstack([
    X_train_text,
    csr_matrix(X_train_image)
]).tocsr()

X_val_fusion = hstack([
    X_val_text,
    csr_matrix(X_val_image)
]).tocsr()

X_test_fusion = hstack([
    X_test_text,
    csr_matrix(X_test_image)
]).tocsr()

print("Fusion feature shape:", X_train_fusion.shape)

y_train = train_df["sentiment"]
y_val = val_df["sentiment"]
y_test = test_df["sentiment"]

# ------------------------------------------------
# 7. Define three classifiers
# ------------------------------------------------

models_dict = {
    "text_only": LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    ),

    "image_only": LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    ),

    "multimodal": LinearSVC(
        C=0.5,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )
}

feature_sets = {
    "text_only": (X_train_text, X_val_text, X_test_text),
    "image_only": (X_train_image, X_val_image, X_test_image),
    "multimodal": (X_train_fusion, X_val_fusion, X_test_fusion)
}

# ------------------------------------------------
# 8. Train and evaluate models
# ------------------------------------------------

results = []
trained_models = {}

for model_name, classifier in models_dict.items():

    print("\n" + "=" * 55)
    print("TRAINING:", model_name.upper())
    print("=" * 55)

    X_train, X_val, X_test = feature_sets[model_name]

    classifier.fit(X_train, y_train)

    trained_models[model_name] = classifier

    # Validation evaluation
    val_predictions = classifier.predict(X_val)

    val_accuracy = accuracy_score(y_val, val_predictions)
    val_macro_f1 = f1_score(
        y_val, val_predictions,
        average="macro"
    )

    print("\nValidation accuracy:", round(val_accuracy, 4))
    print("Validation macro F1:", round(val_macro_f1, 4))

    # Final test evaluation
    test_predictions = classifier.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)

    test_macro_f1 = f1_score(
        y_test, test_predictions,
        average="macro"
    )

    print("\nTest accuracy:", round(test_accuracy, 4))
    print("Test macro F1:", round(test_macro_f1, 4))

    report = classification_report(
        y_test,
        test_predictions,
        labels=LABELS,
        zero_division=0
    )

    print("\nTest classification report:")
    print(report)

    # Save classification report
    report_file = RESULT_DIR / f"{model_name}_report.txt"

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=LABELS
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{model_name.replace('_', ' ').title()} - Test")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    # Store metrics
    results.append({
        "model": model_name,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1
    })

    # Save classifier
    joblib.dump(
        classifier,
        MODEL_DIR / f"{model_name}_classifier.pkl"
    )

# ------------------------------------------------
# 9. Save TF-IDF vectorizer
# ------------------------------------------------

joblib.dump(
    vectorizer,
    MODEL_DIR / "multimodal_tfidf_vectorizer.pkl"
)

# ------------------------------------------------
# 10. Save comparison results
# ------------------------------------------------

results_df = pd.DataFrame(results)

results_file = RESULT_DIR / "multimodal_model_comparison.csv"

results_df.to_csv(results_file, index=False)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(results_df.to_string(index=False))

print("\nSaved comparison:", results_file)
print("\nAll three model experiments completed!")
