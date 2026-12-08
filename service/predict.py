import joblib
import numpy as np
from pathlib import Path
import json

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "service"
    / "absa_baseline_models.joblib"
)

def load_models(path=MODEL_PATH):
    """Load all trained models."""
    return joblib.load(path)


def predict_review(text, models):
    """Predict overall sentiment, aspect categories and their sentiment."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    # Overall sentiment prediction
    overall_X = models["overall_vectorizer"].transform([text])
    overall_sentiment = str(
        models["overall_model"].predict(overall_X)[0]
    )

    # Aspect category detection
    X = models["acd_vectorizer"].transform([text])
    probabilities = models["acd_model"].predict_proba(X)[0]

    categories = models["categories"]
    thresholds = np.asarray(
        models["category_thresholds"],
        dtype=float
    )

    selected = [
        (category, float(prob))
        for category, prob, threshold
        in zip(categories, probabilities, thresholds)
        if prob >= threshold
    ]

    # Select the most probable category if none passed the threshold
    if not selected:
        best = int(np.argmax(probabilities))
        selected = [
            (categories[best], float(probabilities[best]))
        ]

    # Aspect sentiment classification
    aspects = []

    for category, category_score in selected:
        sent_text = f"[CATEGORY] {category} [TEXT] {text}"

        X_sent = models["asc_vectorizer"].transform([sent_text])
        sentiment = str(
            models["asc_model"].predict(X_sent)[0]
        )

        aspects.append({
            "aspect_category": category,
            "sentiment": sentiment,
            "category_score": category_score
        })

    return {
        "overall": overall_sentiment,
        "aspects": aspects
    }


if __name__ == "__main__":
    models = load_models()

    example = (
        "The hotel was clean, but the staff were unfriendly "
        "and the location was excellent."
    )

    result = predict_review(example, models)

    print(json.dumps(result, ensure_ascii=False, indent=2))
