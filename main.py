"""Runs the whole pipeline: load -> EDA -> preprocess -> train -> evaluate."""
from src.data_loader import load_data, quick_check
from src.eda import run_eda
from src.evaluate import evaluate_all
from src.preprocessing import make_binary_target, split_and_scale
from src.train import train_all


def main():
    print("=== 1. Loading data ===")
    df = load_data()
    quick_check(df)

    print("\n=== 2. EDA ===")
    run_eda(df)

    print("\n=== 3. Preprocessing ===")
    X_train, X_test, y_train, y_test = split_and_scale(make_binary_target(df))

    print("\n=== 4. Training ===")
    models, _ = train_all(X_train, y_train)

    print("\n=== 5. Evaluation ===")
    evaluate_all(models, X_test, y_test)

    print("\nDone. Plots in reports/figures, model in models/.")


if __name__ == "__main__":
    main()
