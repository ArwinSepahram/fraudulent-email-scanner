# Author: Arwin Sepahram 
#Date last edited: August 1
import pandas as pd
import matplotlib.pyplot as plt
import pathlib, os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    ConfusionMatrixDisplay,
)
 

#   Load and Clean
df = pd.read_csv("Updated_phish_data.csv")

#normalise headers → lowercase
df = df.rename(columns=str.lower)          # TEXT → text, LABEL → label
df = df[["text", "label"]]                 # focus on the main two columns to stop the use of unecessary features

#   Split
X_train, X_test, y_train, y_test = train_test_split(
    df.text.astype(str), df.label,
    test_size=0.30, stratify=df.label, random_state=42
)

#   Pipeline Implementation
pipe = Pipeline(
    [
        # Text to TF-IDF matrix
        (
            "tfidf",
            TfidfVectorizer(
                lowercase = True,
                stop_words = "english",
                ngram_range = (1, 2),
                max_features = 8_000,   
                min_df = 5              # drop very rare terms
            ),
        ),

        # Logistic-Regression classifier
        (
            "clf",
            LogisticRegression(
                solver = "lbfgs",        # stable, supports multinomial
                penalty = "l2",          # L2 regularisation
                C = 1.0,                 # you can grid-search 0.3–3.0 later
                class_weight = "balanced",
                max_iter = 10_000,       # plenty, but will usually finish sooner
                n_jobs = -1,
                random_state = 42
            ),
        ),
    ]
)

pipe.fit(X_train, y_train)

#   Cross-validation 
cv_results = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=5,
        scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
        return_train_score=False,
        n_jobs=-1
    )

print(" 5-Fold CV Scores :))) ")
for metric in cv_results:
    print(f"{metric:20s}: {cv_results[metric].mean():.4f}")

#   Confustion matrix
y_pred = pipe.predict(X_test)

cm_fig = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=pipe.classes_,
    cmap="Reds",
    colorbar=False
)

plt.title("Confusion Matrix – Test Split")
plt.tight_layout()

# create reports/ if it doesn't exist
pathlib.Path("Visualizations").mkdir(exist_ok=True)
png_path = os.path.join("Visualizations", "conf_matrix.png")
plt.savefig(png_path, dpi=150)
print(f"Confusion matrix saved to {png_path}")


#   Evaluation
y_pred  = pipe.predict(X_test)
acc  = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="macro", zero_division=0
)

metrics_list = [
    ("accuracy",        round(acc, 4)),
    ("macro precision", round(prec, 4)),
    ("macro recall",    round(rec, 4)),
    ("macro F1",        round(f1, 4)),
]

print(" Evaluation Metrics ")
for name, val in metrics_list:
    print(f"{name:15s}: {val:.4f}")

#   Save Model
import joblib
joblib.dump(pipe, "M2_tfidf_logreg.joblib")
print("\nModel saved to M2_tfidf_logreg.joblib")



