from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# Protocol constants
RESULTS_DIR = Path("results")

def load_data():
    data = load_wine(as_frame=True)
    X = data.data
    y = data.target.to_numpy()
    sample_id = np.arange(len(y))  # row index in load_wine, used to identify samples in all output files
    return X, y, sample_id


def save_splits(y, id_test, out_dir):
    split = np.where(np.isin(np.arange(len(y)), id_test), "test", "dev")
    df = pd.DataFrame({"sample_id": np.arange(len(y)), "y": y, "split": split})
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "splits.csv", index=False)
    return df


def compute_data_stats(X, y, X_dev, y_dev, y_test):
    rows = [
        ("all", "dataset", "n_samples", len(X)),
        ("all", "dataset", "n_features", X.shape[1]),
        ("all", "dataset", "n_missing", int(X.isna().sum().sum())),
        ("all", "dataset", "n_duplicate_rows", int(X.duplicated().sum())),
    ]
    for scope, labels in [("all", y), ("dev", y_dev), ("test", y_test)]:
        for cls, count in enumerate(np.bincount(labels)):
            rows.append((scope, f"class_{cls}", "count", int(count)))

    # Descriptive statistics only on dev; pandas std uses ddof=1
    desc = X_dev.describe().drop(index="count").rename(index={"25%": "q1", "50%": "median", "75%": "q3"})
    for feature in desc.columns:
        for stat, value in desc[feature].items():
            rows.append(("dev", feature, stat, value))

    return pd.DataFrame(rows, columns=["scope", "item", "statistic", "value"])


def main():
    X, y, sample_id = load_data()
    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        X, y, sample_id, test_size=0.2, stratify=y, random_state=42
    )
    save_splits(y, id_test, RESULTS_DIR)
    data_stats = compute_data_stats(X, y, X_dev, y_dev, y_test)
    data_stats.to_csv(RESULTS_DIR / "data_stats.csv", index=False)

    print(f"Cały zbiór:  {X.shape[0]} próbek, {X.shape[1]} cech, klasy {np.bincount(y).tolist()}")
    print(f"Development: {len(y_dev)} próbek, klasy {np.bincount(y_dev).tolist()}")
    print(f"Test:        {len(y_test)} próbek, klasy {np.bincount(y_test).tolist()}")


if __name__ == "__main__":
    main()
