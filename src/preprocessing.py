"""Step 3: turn quality into good/bad, split, and scale."""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (GOOD_THRESHOLD, MODEL_DIR, PROCESSED_DIR, SEED, TARGET,
                        TEST_SIZE)


def make_binary_target(df):
    df = df.copy()
    df["good"] = (df[TARGET] >= GOOD_THRESHOLD).astype(int)
    return df.drop(columns=TARGET)


def split_and_scale(df):
    X = df.drop(columns="good")
    y = df["good"]

    # stratify so train and test keep the same good/bad ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    # fit the scaler on train only, otherwise test info leaks in
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

    X_train_s.assign(good=y_train).to_csv(PROCESSED_DIR / "train.csv", index=False)
    X_test_s.assign(good=y_test).to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"Train: {X_train_s.shape}, Test: {X_test_s.shape}")
    print(f"Good wine share -> train {y_train.mean():.2%}, test {y_test.mean():.2%}")
    return X_train_s, X_test_s, y_train, y_test
