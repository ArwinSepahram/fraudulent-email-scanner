# Author: Arwin Sepahram 
#Date last edited: August 1

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import joblib

# Load and clean data
df = (
    pd.read_csv("Updated_phish_data.csv")
      .rename(columns=str.lower)
)
for col in ("url", "email", "phone"):
    df[col] = df[col].fillna(0).astype(int)
df["text"] = df["text"].fillna("").astype(str)
df = df[["text", "label", "url", "email", "phone"]].drop_duplicates(subset="text")

# Split train/test
X = df.drop(columns="label")
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

# Build pipeline
text_vect = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=8000,
    min_df=5,
)

# helper that scales every element
def shrink_flags(X, scale=0.3):
    return X * scale            # works for dense or sparse

flag_shrink = FunctionTransformer(
    shrink_flags,               # <-- picklable function
    kw_args={"scale": 0.3},     # constant factor
    feature_names_out="one-to-one",
    validate=False
)


feat = ColumnTransformer([
    ("text", text_vect, "text"),
    ("flags", flag_shrink, ["url", "email", "phone"]),
])

model = Pipeline([
    ("feat", feat),
    ("clf", LogisticRegression(
        solver="lbfgs",
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        max_iter=10000,
        n_jobs=-1,
        random_state=42
    )),
])

# 5-fold cross-validation
cv = cross_validate(
    model,
    X_train,
    y_train,
    cv=5,
    scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
    n_jobs=-1,
)
print("\n=== 5-Fold CV (mean) ===")
for key in ("test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"):
    print(f"{key}: {cv[key].mean():.4f}")

# Final training and evaluation
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="macro", zero_division=0
)

print("\n=== Test Metrics ===")
print(f"accuracy         : {acc:.4f}")
print(f"macro precision  : {prec:.4f}")
print(f"macro recall     : {rec:.4f}")
print(f"macro F1         : {f1:.4f}")

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=model.classes_, cmap="BuPu", colorbar=False
)
plt.title("Confusion Matrix – Test Split")
plt.tight_layout()
Path("Visualizations").mkdir(exist_ok=True)
plt.savefig("Visualizations/conf_matrix_test.png", dpi=150)
print("Saved: Visualizations/conf_matrix_test.png")

# Save pipeline
joblib.dump(model, "test_tfidf_logreg.joblib")
print("Model saved to test_tfidf_logreg.joblib")
