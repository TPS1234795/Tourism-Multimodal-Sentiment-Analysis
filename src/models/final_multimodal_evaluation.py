
import os
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

DATA_DIR = os.path.join(ROOT, "dataset", "processed", "multimodal")
FEATURE_DIR = os.path.join(ROOT, "dataset", "processed", "image_features")
MODEL_DIR = os.path.join(ROOT, "saved_models")
RESULT_DIR = os.path.join(ROOT, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

print("Loading datasets...")

train = pd.read_csv(os.path.join(DATA_DIR, "multimodal_train.csv"))
val = pd.read_csv(os.path.join(DATA_DIR, "multimodal_validation.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "multimodal_test.csv"))

features = np.load(os.path.join(FEATURE_DIR, "business_image_features.npz"))
business_ids = features["business_ids"].astype(str)
business_vectors = features["features"]

image_map = dict(zip(business_ids, business_vectors))

def get_image_features(df):
    return np.vstack([
        image_map[str(business_id)]
        for business_id in df["business_id"]
    ])

print("Preparing text and image features...")

X_train_text = train["clean_text"].fillna("")
X_test_text = test["clean_text"].fillna("")

y_train = train["sentiment"]
y_test = test["sentiment"]

vectorizer = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_tfidf = vectorizer.fit_transform(X_train_text)
X_test_tfidf = vectorizer.transform(X_test_text)

X_train_img = get_image_features(train)
X_test_img = get_image_features(test)

X_train_img = X_train_img / (
    np.linalg.norm(X_train_img, axis=1, keepdims=True) + 1e-12
)
X_test_img = X_test_img / (
    np.linalg.norm(X_test_img, axis=1, keepdims=True) + 1e-12
)

# Same fusion setup as the earlier multimodal experiment
X_train = hstack([X_train_tfidf, X_train_img]).tocsr()
X_test = hstack([X_test_tfidf, X_test_img]).tocsr()

classes = np.array(["negative", "neutral", "positive"])

base_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, base_weights))
class_weights["neutral"] *= 2.5

print("\nFinal class weights:", class_weights)

print("\nTraining final multimodal model...")

model = LinearSVC(
    C=0.5,
    class_weight=class_weights,
    random_state=42,
    max_iter=5000
)

model.fit(X_train, y_train)

print("\nEvaluating on untouched test set...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")
report = classification_report(
    y_test,
    predictions,
    labels=classes,
    zero_division=0
)
print(report)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, predictions, labels=classes)
print(cm)

# Save results
with open(os.path.join(RESULT_DIR, "final_test_report.txt"), "w") as f:
    f.write("FINAL MULTIMODAL TEST EVALUATION\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Macro F1: {macro_f1:.4f}\n\n")
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

pd.DataFrame(
    cm,
    index=classes,
    columns=classes
).to_csv(os.path.join(RESULT_DIR, "final_confusion_matrix.csv"))

joblib.dump(model, os.path.join(MODEL_DIR, "final_multimodal_model.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "final_multimodal_tfidf.pkl"))
joblib.dump(class_weights, os.path.join(MODEL_DIR, "final_class_weights.pkl"))

print("\nFinal model and evaluation results saved successfully!")
