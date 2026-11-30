# """Step 6: predict good/bad for a new wine using the saved model."""
import joblib
from src.config import MODEL_DIR
import pandas as pd

from src.config import MODEL_DIR

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]


def predict_wine(sample: dict):
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")

    row = pd.DataFrame([sample])[FEATURES]
    row_scaled = pd.DataFrame(scaler.transform(row), columns=FEATURES)

    prob_good = model.predict_proba(row_scaled)[0, 1]
    label = "good" if prob_good >= 0.5 else "bad"
    return label, prob_good


if __name__ == "__main__":
    example = {
        "fixed acidity": 7.4, "volatile acidity": 0.35, "citric acid": 0.3,
        "residual sugar": 2.0, "chlorides": 0.07, "free sulfur dioxide": 15,
        "total sulfur dioxide": 40, "density": 0.996, "pH": 3.3,
        "sulphates": 0.75, "alcohol": 11.5,
    }
    label, prob = predict_wine(example)
    print(f"This wine looks {label} ({prob:.1%} chance of having a good and amazing night.)")
