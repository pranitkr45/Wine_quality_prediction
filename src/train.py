"""Step 4: train a few models, compare with cross-validation, tune the best."""
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src.config import MODEL_DIR, REPORT_DIR, SEED


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=SEED),
    }


def cross_validate_all(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in get_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        rows.append({"model": name, "cv_mean": scores.mean(), "cv_std": scores.std()})
        print(f"{name:20s} {scores.mean():.3f} (+/- {scores.std():.3f})")
    table = pd.DataFrame(rows).sort_values("cv_mean", ascending=False).round(3)
    table.to_csv(REPORT_DIR / "cv_results.csv", index=False)
    return table


def tune_random_forest(X_train, y_train):
    # small grid on purpose, the dataset is small and we don't want to overfit the CV
    grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=SEED),
        grid, cv=5, scoring="accuracy", n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best params: {search.best_params_}  (cv acc {search.best_score_:.3f})")
    return search.best_estimator_


def train_all(X_train, y_train):
    cv_table = cross_validate_all(X_train, y_train)
    tuned_rf = tune_random_forest(X_train, y_train)

    trained = {name: model.fit(X_train, y_train) for name, model in get_models().items()}
    trained["Random Forest (tuned)"] = tuned_rf

    joblib.dump(tuned_rf, MODEL_DIR / "best_model.pkl")
    return trained, cv_table
