"""Step 5: metrics and plots on the held-out test set."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.config import FIG_DIR, REPORT_DIR

sns.set_theme(style="whitegrid")


def score_models(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        })
    table = pd.DataFrame(rows).sort_values("f1", ascending=False).round(3)
    table.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))
    return table


def plot_model_comparison(table):
    melted = table.melt(id_vars="model", value_vars=["accuracy", "f1", "roc_auc"])
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="model", y="value", hue="variable", palette="mako")
    plt.ylim(0.5, 1)
    plt.xticks(rotation=15)
    plt.title("Model comparison on the test set")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_model_comparison.png", dpi=130)
    plt.close()


def plot_confusion_matrix(model, X_test, y_test, name):
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["bad", "good"], cmap="Blues"
    )
    plt.title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_confusion_matrix.png", dpi=130)
    plt.close()


def plot_roc_curves(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_roc_curves.png", dpi=130)
    plt.close()


def plot_feature_importance(model, feature_names):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    plt.figure(figsize=(8, 6))
    imp.plot.barh(color="#8b2c3b")
    plt.title("What the tuned random forest cares about")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_feature_importance.png", dpi=130)
    plt.close()
    print("\nTop features:")
    print(imp.sort_values(ascending=False).head(5).round(3))


def evaluate_all(models, X_test, y_test, best_name="Random Forest (tuned)"):
    table = score_models(models, X_test, y_test)
    best = models[best_name]

    plot_model_comparison(table)
    plot_confusion_matrix(best, X_test, y_test, best_name)
    plot_roc_curves(models, X_test, y_test)
    plot_feature_importance(best, X_test.columns)

    print(f"\nClassification report - {best_name}")
    print(classification_report(y_test, best.predict(X_test), target_names=["bad", "good"]))
    return table
