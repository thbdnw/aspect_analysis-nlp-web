from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    precision_recall_curve, precision_score, recall_score
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "absa_baseline_models.joblib"
METRICS_PATH = BASE_DIR / "metrics_retrained.json"

CATEGORIES = [
    "Инфраструктура", "Навигация", "Общее впечатление", "Персонал", "Стоимость"
]
RANDOM_STATE = 411


def make_vectorizer():
    """Word + character TF-IDF, suitable for English and Russian text."""
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2,
            max_features=180_000, sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2,
            max_features=220_000, sublinear_tf=True
        )),
    ])


def choose_f1_thresholds(y_true, probabilities):
    """Choose one threshold per category using validation data only."""
    thresholds = []
    for col in range(y_true.shape[1]):
        precision, recall, candidates = precision_recall_curve(
            y_true[:, col], probabilities[:, col]
        )
        # precision_recall_curve returns one more precision/recall point than thresholds.
        denom = precision[:-1] + recall[:-1]
        f1_values = np.divide(
            2 * precision[:-1] * recall[:-1], denom,
            out=np.zeros_like(denom), where=denom != 0
        )
        if len(candidates) == 0:
            thresholds.append(0.5)
        else:
            thresholds.append(float(candidates[int(np.argmax(f1_values))]))
    return np.asarray(thresholds, dtype=float)


def evaluate_multilabel(y_true, probabilities, thresholds):
    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(int)
    return {
        "micro_f1": float(f1_score(y_true, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "per_category": {
            category: {
                "precision": float(precision_score(y_true[:, i], predictions[:, i], zero_division=0)),
                "recall": float(recall_score(y_true[:, i], predictions[:, i], zero_division=0)),
                "f1": float(f1_score(y_true[:, i], predictions[:, i], zero_division=0)),
                "support": int(y_true[:, i].sum()),
            }
            for i, category in enumerate(CATEGORIES)
        },
    }


def evaluate_single_label(y_true, predictions):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "report": classification_report(y_true, predictions, output_dict=True, zero_division=0),
    }


def main():
    # Load already-cleaned and group-aware split files. No re-splitting is done here.
    acd_train = pd.read_csv(BASE_DIR / "acd_train.csv")
    acd_val = pd.read_csv(BASE_DIR / "acd_validation.csv")
    acd_test = pd.read_csv(BASE_DIR / "acd_test.csv")

    asc_train = pd.read_csv(BASE_DIR / "asc_train.csv")
    asc_val = pd.read_csv(BASE_DIR / "asc_validation.csv")
    asc_test = pd.read_csv(BASE_DIR / "asc_test.csv")

    overall_train = pd.read_csv(BASE_DIR / "overall_train.csv")
    overall_val = pd.read_csv(BASE_DIR / "overall_validation.csv")
    overall_test = pd.read_csv(BASE_DIR / "overall_test.csv")

    # 1) Aspect Category Detection: multilabel classification.
    acd_vectorizer = make_vectorizer()
    X_acd_train = acd_vectorizer.fit_transform(acd_train["text"].fillna(""))
    X_acd_val = acd_vectorizer.transform(acd_val["text"].fillna(""))
    X_acd_test = acd_vectorizer.transform(acd_test["text"].fillna(""))
    y_acd_train = acd_train[CATEGORIES].astype(int).to_numpy()
    y_acd_val = acd_val[CATEGORIES].astype(int).to_numpy()
    y_acd_test = acd_test[CATEGORIES].astype(int).to_numpy()

    acd_model = OneVsRestClassifier(
        LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000)
    )
    acd_model.fit(X_acd_train, y_acd_train)
    acd_val_prob = acd_model.predict_proba(X_acd_val)
    category_thresholds = choose_f1_thresholds(y_acd_val, acd_val_prob)
    acd_test_prob = acd_model.predict_proba(X_acd_test)
    acd_metrics = evaluate_multilabel(y_acd_test, acd_test_prob, category_thresholds)

    # 2) Aspect Sentiment Classification: category-conditioned sentiment.
    def sentiment_inputs(frame):
        return ("[CATEGORY] " + frame["aspect_category"].astype(str)
                + " [TEXT] " + frame["text"].fillna(""))

    asc_vectorizer = make_vectorizer()
    X_asc_train = asc_vectorizer.fit_transform(sentiment_inputs(asc_train))
    X_asc_test = asc_vectorizer.transform(sentiment_inputs(asc_test))
    asc_model = LinearSVC(C=0.25, class_weight="balanced", max_iter=1000)
    asc_model.fit(X_asc_train, asc_train["sentiment"].astype(str))
    asc_test_pred = asc_model.predict(X_asc_test)
    asc_metrics = evaluate_single_label(asc_test["sentiment"].astype(str), asc_test_pred)

    # 3) Overall review sentiment.
    overall_vectorizer = make_vectorizer()
    X_overall_train = overall_vectorizer.fit_transform(overall_train["text"].fillna(""))
    X_overall_test = overall_vectorizer.transform(overall_test["text"].fillna(""))
    overall_model = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1200)
    overall_model.fit(X_overall_train, overall_train["overall_sentiment"].astype(str))
    overall_test_pred = overall_model.predict(X_overall_test)
    overall_metrics = evaluate_single_label(
        overall_test["overall_sentiment"].astype(str), overall_test_pred
    )

    models = {
        "acd_vectorizer": acd_vectorizer,
        "acd_model": acd_model,
        "asc_vectorizer": asc_vectorizer,
        "asc_model": asc_model,
        "categories": CATEGORIES,
        "category_thresholds": category_thresholds.tolist(),
        "sentiments": sorted(asc_train["sentiment"].astype(str).unique().tolist()),
        "overall_vectorizer": overall_vectorizer,
        "overall_model": overall_model,
    }
    joblib.dump(models, MODEL_PATH)

    metrics = {
        "acd_test": acd_metrics,
        "asc_test": asc_metrics,
        "overall_test": overall_metrics,
        "acd_validation_thresholds": dict(zip(CATEGORIES, category_thresholds.tolist())),
        "split_sizes": {
            "acd": {"train": len(acd_train), "validation": len(acd_val), "test": len(acd_test)},
            "asc": {"train": len(asc_train), "validation": len(asc_val), "test": len(asc_test)},
            "overall": {"train": len(overall_train), "validation": len(overall_val), "test": len(overall_test)},
        },
        "note": "Thresholds selected on validation data; test used only for final evaluation.",
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Models saved to:", MODEL_PATH)
    print("Metrics saved to:", METRICS_PATH)
    print("ACD macro-F1:", round(acd_metrics["macro_f1"], 4))
    print("ASC macro-F1:", round(asc_metrics["macro_f1"], 4))
    print("Overall macro-F1:", round(overall_metrics["macro_f1"], 4))
    print("ACD thresholds:", dict(zip(CATEGORIES, category_thresholds.round(4).tolist())))


if __name__ == "__main__":
    main()
