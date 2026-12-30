from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import all_estimators

# Protocol constants
RESULTS_DIR = Path("results")
OUTER_FOLDS = 5
OUTER_REPEATS = 2
OUTER_CV_SEED = 2026
RANDOM_STATE = 42

EXCLUDED = {
    "ClassifierChain": "Zadanie wieloetykietowe; Wine ma jedną etykietę.",
    "MultiOutputClassifier": "Wiele zmiennych docelowych; Wine ma jedną.",
    "FixedThresholdClassifier": "Próg klasyfikacji binarnej; Wine ma trzy klasy.",
    "TunedThresholdClassifierCV": "Optymalizacja progu binarnego; Wine ma trzy klasy.",
    "LogisticRegressionCV": "Wewnętrzny dobór C; odpowiednik Pipeline + GridSearchCV.",
    "RidgeClassifierCV": "Wewnętrzny dobór alpha; odpowiednik Pipeline + GridSearchCV.",
}


@dataclass
class Config:
    name: str
    base: Pipeline
    grid: dict
    preprocessing: str
    note: str = ""

    @property
    def api_class(self):
        return type(self.base.named_steps["model"]).__name__

    @property
    def n_candidates(self):
        return len(ParameterGrid(self.grid))


def pipe(model, prep=None):
    # Fixed step names, so all grids use 'model__<param>' and 'prep__<param>'
    steps = [("prep", prep)] if prep is not None else []
    return Pipeline(steps + [("model", model)])


def make_configs():
    return [
        Config(
            "DummyClassifier",
            pipe(DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
            {"model__strategy": ["most_frequent", "stratified"]},
            "brak",
            "Punkt odniesienia.",
        ),
        Config(
            "LogisticRegression",
            pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), StandardScaler()),
            {"model__C": [0.01, 0.1, 1, 10]},
            "StandardScaler",
        ),
        Config(
            "KNeighborsClassifier",
            pipe(KNeighborsClassifier(n_neighbors=5), StandardScaler()),
            {"model__n_neighbors": [3, 5, 9], "model__weights": ["uniform", "distance"]},
            "StandardScaler",
        ),
        Config(
            "DecisionTreeClassifier",
            pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
            {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 3]},
            "brak",
        ),
        Config(
            "GaussianNB",
            pipe(GaussianNB()),
            {"model__var_smoothing": [1e-9, 1e-7, 1e-5]},
            "brak",
        ),
    ]


def load_data():
    data = load_wine(as_frame=True)
    X = data.data
    y = data.target.to_numpy()
    sample_id = np.arange(len(y))  # row index in load_wine, used to identify samples in all output files
    return X, y, sample_id


def make_outer_splits(X_dev, y_dev):
    cv = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS, random_state=OUTER_CV_SEED)
    return list(cv.split(X_dev, y_dev))

def save_splits(y, id_dev, id_test, outer_splits, out_dir):
    split = np.where(np.isin(np.arange(len(y)), id_test), "test", "dev")
    df = pd.DataFrame({"sample_id": np.arange(len(y)), "y": y, "split": split})

    # Validation fold (0-4) of each dev sample in each repeat; empty for test samples
    for repeat in range(OUTER_REPEATS):
        df[f"outer_rep{repeat + 1}_fold"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    for i, (_, val_idx) in enumerate(outer_splits):
        repeat, fold = divmod(i, OUTER_FOLDS)  # splits are ordered repeat by repeat
        df.loc[id_dev[val_idx], f"outer_rep{repeat + 1}_fold"] = fold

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


def save_registry(configs, out_dir):
    by_class = {}
    for config in configs:
        by_class.setdefault(config.api_class, []).append(config)
    all_classes = [name for name, _ in all_estimators(type_filter="classifier")]
    unknown = (set(by_class) | set(EXCLUDED)) - set(all_classes)
    assert not unknown, f"Not in all_estimators: {unknown}"
    assert not set(by_class) & set(EXCLUDED), "A class is both tested and excluded"

    rows = []
    for cls in all_classes:
        if cls in EXCLUDED:
            rows.append((cls, "excluded", "", EXCLUDED[cls]))
        elif cls in by_class:
            names = ", ".join(c.name for c in by_class[cls])
            notes = " ".join(dict.fromkeys(c.note for c in by_class[cls] if c.note))
            rows.append((cls, "tested", names, notes))
        else:
            rows.append((cls, "missing", "", ""))  # not yet in the registry
    registry = pd.DataFrame(rows, columns=["api_class", "status", "configs", "reason"])
    registry.to_csv(out_dir / "registry.csv", index=False)

    config_table = pd.DataFrame([
        {
            "name": c.name,
            "api_class": c.api_class,
            "preprocessing": c.preprocessing,
            "grid": "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in c.grid.items()),
            "n_candidates": c.n_candidates,
            "note": c.note,
        }
        for c in configs
    ])
    config_table.to_csv(out_dir / "configs.csv", index=False)
    return registry, config_table


def main():
    X, y, sample_id = load_data()
    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        X, y, sample_id, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    outer_splits = make_outer_splits(X_dev, y_dev)
    save_splits(y, id_dev, id_test, outer_splits, RESULTS_DIR)
    data_stats = compute_data_stats(X, y, X_dev, y_dev, y_test)
    data_stats.to_csv(RESULTS_DIR / "data_stats.csv", index=False)
    configs = make_configs()
    registry, config_table = save_registry(configs, RESULTS_DIR)

    print(f"Cały zbiór:  {X.shape[0]} próbek, {X.shape[1]} cech, klasy {np.bincount(y).tolist()}")
    print(f"Development: {len(y_dev)} próbek, klasy {np.bincount(y_dev).tolist()}")
    print(f"Test:        {len(y_test)} próbek, klasy {np.bincount(y_test).tolist()}")
    train_sizes = sorted({len(tr) for tr, _ in outer_splits})
    val_sizes = sorted({len(va) for _, va in outer_splits})
    print(f"Zewnętrzna CV: {len(outer_splits)} podziałów, trening {train_sizes}, walidacja {val_sizes}")
    status = registry["status"].value_counts()
    print(
        f"Rejestr: {len(configs)} konfiguracji, {config_table['n_candidates'].sum()} kandydatów; klasy: "
        f"przetestowane {status.get('tested', 0)}, wykluczone {status.get('excluded', 0)}, "
        f"bez konfiguracji {status.get('missing', 0)} (razem {len(registry)})"
    )


if __name__ == "__main__":
    main()
