"""Step 2: exploratory plots. Everything gets saved to reports/figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIG_DIR, TARGET

sns.set_theme(style="whitegrid")


def _save(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=130)
    plt.close()


def plot_quality_distribution(df):
    plt.figure(figsize=(7, 4))
    sns.countplot(x=TARGET, data=df, color="#8b2c3b")
    plt.title("How many wines per quality score")
    _save("01_quality_distribution.png")


def plot_feature_histograms(df):
    features = df.drop(columns=TARGET)
    features.hist(bins=30, figsize=(14, 10), color="#4a6fa5", edgecolor="white")
    plt.suptitle("Feature distributions", y=1.0)
    _save("02_feature_histograms.png")


def plot_boxplots_by_quality(df):
    features = [c for c in df.columns if c != TARGET]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, col in zip(axes.ravel(), features):
        sns.boxplot(x=TARGET, y=col, data=df, ax=ax, palette="rocket", hue=TARGET, legend=False)
        ax.set_title(col)
    axes.ravel()[-1].axis("off")  # 11 features, 12 slots
    _save("03_boxplots_by_quality.png")


def plot_correlation_heatmap(df):
    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Correlation between features")
    _save("04_correlation_heatmap.png")


def plot_top_relationships(df):
    # alcohol and volatile acidity usually show the clearest link with quality
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.violinplot(x=TARGET, y="alcohol", data=df, ax=axes[0], hue=TARGET, palette="rocket", legend=False)
    axes[0].set_title("Alcohol vs quality")
    sns.violinplot(x=TARGET, y="volatile acidity", data=df, ax=axes[1], hue=TARGET, palette="rocket", legend=False)
    axes[1].set_title("Volatile acidity vs quality")
    _save("05_alcohol_and_acidity_vs_quality.png")


def run_eda(df):
    plot_quality_distribution(df)
    plot_feature_histograms(df)
    plot_boxplots_by_quality(df)
    plot_correlation_heatmap(df)
    plot_top_relationships(df)

    corr = df.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    print("Correlation with quality (strongest first):")
    print(corr.round(3))
