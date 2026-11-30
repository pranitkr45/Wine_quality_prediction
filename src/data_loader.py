"""Step 1: load the raw csv and run basic sanity checks."""
import pandas as pd

from src.config import RAW_DATA


def load_data(path=RAW_DATA):
    df = pd.read_csv(path)

    # Id is just a row counter, it carries no information about the wine
    if "Id" in df.columns:
        df = df.drop(columns="Id")

    # once Id is gone, some rows turn out to be exact copies of each other.
    # if copies land in both train and test the score looks better than it is
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows")

    return df


def quick_check(df):
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print("\nQuality counts:")
    print(df["quality"].value_counts().sort_index())


if __name__ == "__main__":
    quick_check(load_data())
