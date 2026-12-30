import argparse
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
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
INNER_FOLDS = 3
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
    sample_id = np.arange(len(y))  # row index in load_wine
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


def compute_metrics(y_true, y_pred, prefix=""):
    # zero_division=0: a class never predicted (e.g. by Dummy) gets precision 0 instead of a warning
    return {
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def evaluate_split(config, X_dev, y_dev, id_dev, split_no, train_idx, val_idx):
    """Base and tuned model of one config on one outer split; only the outer training part is used for fitting."""
    repeat, fold = divmod(split_no, OUTER_FOLDS)
    X_train, y_train = X_dev.iloc[train_idx], y_dev[train_idx]
    X_val, y_val = X_dev.iloc[val_idx], y_dev[val_idx]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        base = clone(config.base)
        start = time.perf_counter()
        base.fit(X_train, y_train)
        base_fit_time = time.perf_counter() - start
        y_base = base.predict(X_val)

        inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        search = GridSearchCV(clone(config.base), config.grid, scoring="f1_macro", cv=inner_cv, n_jobs=1)
        start = time.perf_counter()
        search.fit(X_train, y_train)  # all candidates x 3 inner folds, then refit of the best on the whole X_train
        tune_time = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = search.predict(X_val)
        predict_time = time.perf_counter() - start
        y_train_pred = search.predict(X_train)

    row = {
        "config": config.name,
        "repeat": repeat + 1,
        "fold": fold,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_candidates": config.n_candidates,
        "best_params": json.dumps(search.best_params_, default=str),
        "inner_f1_macro": search.best_score_,
        **compute_metrics(y_val, y_pred),
        "train_f1_macro": f1_score(y_train, y_train_pred, average="macro", zero_division=0),
        **compute_metrics(y_val, y_base, prefix="base_"),
        "base_fit_time": base_fit_time,
        "tune_time": tune_time,
        "refit_time": search.refit_time_,
        "predict_time": predict_time,
    }
    predictions = pd.DataFrame({
        "config": config.name,
        "split": "oof",
        "repeat": repeat + 1,
        "fold": fold,
        "sample_id": id_dev[val_idx],
        "y_true": y_val,
        "y_pred": y_pred,
    })
    messages = [f"{config.name} [r{repeat + 1} f{fold}] {w.category.__name__}: {w.message}" for w in caught]
    return row, predictions, list(dict.fromkeys(messages))


def run_outer_cv(configs, X_dev, y_dev, id_dev, outer_splits, n_jobs, out_dir):
    # One task = one (config, outer split) pair; results come back in task order, so files are deterministic
    results = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_split)(config, X_dev, y_dev, id_dev, split_no, train_idx, val_idx)
        for config in configs
        for split_no, (train_idx, val_idx) in enumerate(outer_splits)
    )
    folds = pd.DataFrame([row for row, _, _ in results])
    predictions = pd.concat([preds for _, preds, _ in results], ignore_index=True)
    messages = [msg for _, _, task_messages in results for msg in task_messages]

    folds.to_csv(out_dir / "folds.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "warnings.txt").write_text("\n".join(messages) + "\n" if messages else "No warnings.\n")
    return folds, predictions, messages


def make_ranking(folds):
    metrics = [
        "f1_macro", "accuracy", "precision_macro", "recall_macro", "train_f1_macro",
        "base_f1_macro", "base_accuracy", "base_precision_macro", "base_recall_macro",
    ]
    grouped = folds.groupby("config")
    mean = grouped[metrics].mean().add_suffix("_mean")
    sd = grouped[metrics].std(ddof=1).add_suffix("_sd")
    ranking = pd.concat([grouped.size().rename("n_folds"), mean, sd], axis=1).reset_index()
    ranking.insert(3, "f1_macro_sd_pp", 100 * ranking["f1_macro_sd"])

    # Ranking rule: mean outer F1 macro, then mean accuracy (both descending), then name (alphabetical)
    ranking = ranking.sort_values(
        ["f1_macro_mean", "accuracy_mean", "config"], ascending=[False, False, True], ignore_index=True
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking


def parse_args():
    parser = argparse.ArgumentParser(description="Wine classifier tournament (nested CV)")
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="output directory")
    parser.add_argument("--smoke", action="store_true", help="quick installation check: only 2 outer splits")
    return parser.parse_args()


def main():
    args = parse_args()
    X, y, sample_id = load_data()
    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        X, y, sample_id, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    outer_splits = make_outer_splits(X_dev, y_dev)
    save_splits(y, id_dev, id_test, outer_splits, args.out)
    data_stats = compute_data_stats(X, y, X_dev, y_dev, y_test)
    data_stats.to_csv(args.out / "data_stats.csv", index=False)
    configs = make_configs()
    registry, config_table = save_registry(configs, args.out)

    start = time.perf_counter()
    splits_to_run = outer_splits[:2] if args.smoke else outer_splits
    folds, predictions, messages = run_outer_cv(configs, X_dev, y_dev, id_dev, splits_to_run, args.jobs, args.out)
    elapsed = time.perf_counter() - start
    ranking = make_ranking(folds)
    ranking.to_csv(args.out / "ranking.csv", index=False)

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
    print(
        f"CV{' (smoke)' if args.smoke else ''}: {len(folds)} wierszy folds.csv, {len(predictions)} predykcji OOF, "
        f"{len(messages)} ostrzeżeń, {elapsed:.1f} s (--jobs {args.jobs}) -> {args.out}/"
    )
    print("Ranking (top 10):")
    for r in ranking.head(10).itertuples():
        print(f"  {r.rank:2d}. {r.config:<32} F1 {100 * r.f1_macro_mean:5.1f} ± {r.f1_macro_sd_pp:4.1f} pp, "
              f"acc {100 * r.accuracy_mean:5.1f}%")


if __name__ == "__main__":
    main()
