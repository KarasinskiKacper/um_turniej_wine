import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import (
    LogisticRegression,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, RadiusNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.utils import all_estimators

# Protocol constants
RESULTS_DIR = Path("results")
OUTER_FOLDS = 5
OUTER_REPEATS = 2
OUTER_CV_SEED = 2026
INNER_FOLDS = 3
FINAL_FOLDS = 5
RANDOM_STATE = 42

# Test finalists, chosen before the test: top N of the CV ranking + reference models (simple model, baseline)
N_TOP_FINALISTS = 5
REFERENCE_FINALISTS = ["LogisticRegression", "DummyClassifier"]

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
    note: str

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


def ensemble_members():
    # Shared base models of StackingClassifier and VotingClassifier; scale-dependent ones carry their own Pipeline
    return [
        ("logreg", pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), StandardScaler())),
        ("knn", pipe(KNeighborsClassifier(n_neighbors=5), StandardScaler())),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
    ]


def make_configs():
    scaler = StandardScaler
    return [
        # Baseline
        Config("DummyClassifier",
               pipe(DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
               {"model__strategy": ["most_frequent", "stratified"]},
               "brak", "Punkt odniesienia."),

        # Linear models
        Config("LogisticRegression",
               pipe(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), scaler()),
               {"model__C": [0.01, 0.1, 1, 10]},
               "StandardScaler", "Prosty model liniowy; punkt odniesienia dla modeli złożonych."),
        Config("RidgeClassifier",
               pipe(RidgeClassifier(), scaler()),
               {"model__alpha": [0.1, 1, 10, 100]},
               "StandardScaler", "Liniowy z regularyzacją L2; zastępuje RidgeClassifierCV."),
        Config("LinearSVC",
               pipe(LinearSVC(max_iter=10000, random_state=RANDOM_STATE), scaler()),
               {"model__C": [0.01, 0.1, 1, 10]},
               "StandardScaler", "Liniowa SVM (hinge, jeden-przeciw-reszcie)."),
        Config("Perceptron",
               pipe(Perceptron(random_state=RANDOM_STATE), scaler()),
               {"model__penalty": [None, "l2", "l1"]},
               "StandardScaler", "Najprostszy klasyfikator liniowy uczony online."),
        Config("SGDClassifier",
               pipe(SGDClassifier(random_state=RANDOM_STATE), scaler()),
               {"model__loss": ["hinge", "log_loss"], "model__alpha": [1e-4, 1e-2]},
               "StandardScaler", "Model liniowy uczony SGD; funkcja straty w siatce."),
        Config("PassiveAggressiveClassifier",
               pipe(PassiveAggressiveClassifier(random_state=RANDOM_STATE), scaler()),
               {"model__C": [0.1, 1]},
               "StandardScaler", "Przestarzały w 1.8 (FutureWarning); zachowany dla kompletności."),

        # Support vector machines
        Config("SVC (linear)",
               pipe(SVC(kernel="linear"), scaler()),
               {"model__C": [0.01, 0.1, 1, 10]},
               "StandardScaler", "SVC z jądrem liniowym."),
        Config("SVC (rbf)",
               pipe(SVC(kernel="rbf", C=1, gamma="scale"), scaler()),
               {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
               "StandardScaler", "SVC z jądrem RBF; także w eksperymencie skalowania."),
        Config("SVC (poly)",
               pipe(SVC(kernel="poly", degree=3, coef0=1), scaler()),
               {"model__C": [0.1, 1, 10], "model__degree": [2, 3]},
               "StandardScaler", "SVC z jądrem wielomianowym."),
        Config("SVC (sigmoid)",
               pipe(SVC(kernel="sigmoid"), scaler()),
               {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
               "StandardScaler", "SVC z jądrem sigmoidalnym."),
        Config("NuSVC (linear)",
               pipe(NuSVC(kernel="linear", nu=0.5), scaler()),
               {"model__nu": [0.1, 0.3, 0.5]},
               "StandardScaler", "Wariant SVM z parametrem nu zamiast C; jądro liniowe."),
        Config("NuSVC (rbf)",
               pipe(NuSVC(kernel="rbf", nu=0.5), scaler()),
               {"model__nu": [0.1, 0.3, 0.5], "model__gamma": ["scale", 0.01]},
               "StandardScaler", "Wariant SVM z parametrem nu zamiast C; jądro RBF."),

        # Neighbours and prototypes
        Config("KNeighborsClassifier",
               pipe(KNeighborsClassifier(n_neighbors=5), scaler()),
               {"model__n_neighbors": [3, 5, 9], "model__weights": ["uniform", "distance"]},
               "StandardScaler", "Model odległościowy; także w eksperymencie skalowania."),
        Config("RadiusNeighborsClassifier",
               pipe(RadiusNeighborsClassifier(radius=3.5, outlier_label="most_frequent"), scaler()),
               {"model__radius": [2.5, 3.5, 5.0]},
               "StandardScaler", "Brak sąsiadów w promieniu: najczęstsza klasa treningowa."),
        Config("NearestCentroid",
               pipe(NearestCentroid(), scaler()),
               {"model__shrink_threshold": [None, 0.2, 0.5]},
               "StandardScaler", "Najbliższy środek klasy; bardzo prosty model odległościowy."),

        # Discriminant analysis and Naive Bayes
        Config("LinearDiscriminantAnalysis",
               pipe(LinearDiscriminantAnalysis(solver="lsqr")),
               {"model__shrinkage": [None, "auto", 0.1, 0.5]},
               "brak", "Wspólna macierz kowariancji; wynik nie zależy od skali cech."),
        Config("QuadraticDiscriminantAnalysis",
               pipe(QuadraticDiscriminantAnalysis(), scaler()),
               {"model__reg_param": [0.0, 0.1, 0.5]},
               "StandardScaler", "Osobna kowariancja dla klasy; reg_param zależy od skali."),
        Config("GaussianNB",
               pipe(GaussianNB()),
               {"model__var_smoothing": [1e-9, 1e-7, 1e-5]},
               "brak", "Niezależne cechy o rozkładzie normalnym w klasie."),
        Config("BernoulliNB",
               pipe(BernoulliNB(binarize=0.0), scaler()),
               {"model__alpha": [0.1, 1.0]},
               "StandardScaler + binaryzacja (próg 0)", "Cechy binaryzowane po standaryzacji; utrata informacji."),
        Config("MultinomialNB",
               pipe(MultinomialNB(), MinMaxScaler(clip=True)),
               {"model__alpha": [0.1, 1.0]},
               "MinMaxScaler(clip=True)", "MinMax [0, 1]; wariant dydaktyczny (model zliczeń)."),
        Config("ComplementNB",
               pipe(ComplementNB(), MinMaxScaler(clip=True)),
               {"model__alpha": [0.1, 1.0]},
               "MinMaxScaler(clip=True)", "MinMax [0, 1]; wariant dydaktyczny (model zliczeń)."),
        Config("CategoricalNB",
               pipe(CategoricalNB(min_categories=5),
                    KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile",
                                     quantile_method="averaged_inverted_cdf")),
               {"prep__n_bins": [3, 5]},
               "KBinsDiscretizer (kwantyle)", "Dyskretyzacja w Pipeline; wariant dydaktyczny."),

        # Trees
        Config("DecisionTreeClassifier",
               pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
               {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 3]},
               "brak", "Pojedyncze drzewo; podziały progowe nie wymagają skalowania."),
        Config("ExtraTreeClassifier",
               pipe(ExtraTreeClassifier(random_state=RANDOM_STATE)),
               {"model__max_depth": [4, None], "model__min_samples_leaf": [1, 3]},
               "brak", "Pojedyncze drzewo z losowymi progami."),

        # Ensembles
        Config("RandomForestClassifier",
               pipe(RandomForestClassifier(random_state=RANDOM_STATE)),
               {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 3]},
               "brak", "Bagging drzew z losowym podzbiorem cech."),
        Config("ExtraTreesClassifier",
               pipe(ExtraTreesClassifier(random_state=RANDOM_STATE)),
               {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 3]},
               "brak", "Las drzew z losowymi progami."),
        Config("BaggingClassifier",
               pipe(BaggingClassifier(random_state=RANDOM_STATE)),
               {"model__n_estimators": [10, 50], "model__max_samples": [0.5, 1.0]},
               "brak", "Bagging drzew decyzyjnych (wszystkie cechy)."),
        Config("AdaBoostClassifier",
               pipe(AdaBoostClassifier(random_state=RANDOM_STATE)),
               {"model__n_estimators": [50, 100], "model__learning_rate": [0.5, 1.0]},
               "brak", "Boosting pni decyzyjnych (drzewa głębokości 1)."),
        Config("GradientBoostingClassifier",
               pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
               {"model__n_estimators": [50, 100], "model__learning_rate": [0.05, 0.1]},
               "brak", "Boosting gradientowy drzew."),
        Config("HistGradientBoostingClassifier",
               pipe(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
               {"model__learning_rate": [0.05, 0.1], "model__min_samples_leaf": [5, 20]},
               "brak", "Boosting na histogramach cech; projektowany dla dużych zbiorów."),
        Config("StackingClassifier",
               pipe(StackingClassifier(ensemble_members(),
                                       final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))),
               {"model__final_estimator__C": [0.1, 1, 10]},
               "StandardScaler w Pipeline modeli bazowych", "LogReg + KNN + RF, metamodel LogReg."),
        Config("VotingClassifier",
               pipe(VotingClassifier(ensemble_members(), voting="soft")),
               {"model__voting": ["hard", "soft"]},
               "StandardScaler w Pipeline modeli bazowych", "LogReg + KNN + RF; głosowanie twarde i miękkie."),

        # Multiclass strategies (same base model, so only the decomposition differs)
        Config("OneVsRestClassifier",
               pipe(OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)), scaler()),
               {"model__estimator__C": [0.1, 1, 10]},
               "StandardScaler", "Jeden-przeciw-reszcie z regresją logistyczną."),
        Config("OneVsOneClassifier",
               pipe(OneVsOneClassifier(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)), scaler()),
               {"model__estimator__C": [0.1, 1, 10]},
               "StandardScaler", "Jeden-przeciw-jednemu z regresją logistyczną."),
        Config("OutputCodeClassifier",
               pipe(OutputCodeClassifier(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                                         code_size=2, random_state=RANDOM_STATE), scaler()),
               {"model__code_size": [1.5, 2, 3]},
               "StandardScaler", "Kody korekcyjne (ECOC) z regresją logistyczną."),
        Config("CalibratedClassifierCV",
               pipe(CalibratedClassifierCV(pipe(LinearSVC(max_iter=10000, random_state=RANDOM_STATE), scaler()),
                                           cv=3)),
               {"model__estimator__model__C": [0.1, 1, 10]},
               "StandardScaler w Pipeline wewnątrz kalibracji", "Kalibracja LinearSVC (sigmoid)."),

        # Semi-supervised (all labels available)
        Config("SelfTrainingClassifier",
               pipe(SelfTrainingClassifier(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)), scaler()),
               {"model__estimator__C": [0.1, 1, 10]},
               "StandardScaler", "Brak próbek bez etykiet; redukuje się do modelu bazowego."),
        Config("LabelPropagation",
               pipe(LabelPropagation(kernel="rbf", gamma=0.1, max_iter=2000), scaler()),
               {"model__gamma": [0.01, 0.1, 1]},
               "StandardScaler", "Wszystkie etykiety dostępne; graf podobieństwa RBF."),
        Config("LabelSpreading",
               pipe(LabelSpreading(kernel="rbf", gamma=0.1, alpha=0.2, max_iter=2000), scaler()),
               {"model__gamma": [0.01, 0.1, 1], "model__alpha": [0.2, 0.5]},
               "StandardScaler", "Wszystkie etykiety dostępne; regularyzowana propagacja etykiet."),

        # Gaussian process
        Config("GaussianProcessClassifier",
               pipe(GaussianProcessClassifier(ConstantKernel(1.0) * RBF(3.0), optimizer=None,
                                              random_state=RANDOM_STATE), scaler()),
               {"model__kernel": [ConstantKernel(1.0) * RBF(ls) for ls in (1.0, 3.0, 10.0)]},
               "StandardScaler", "Jądro RBF bez optymalizacji jądra; długość skali w siatce."),

        # Neural network
        Config("MLPClassifier",
               pipe(MLPClassifier(solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE), scaler()),
               {"model__hidden_layer_sizes": [(20,), (50,)], "model__alpha": [1e-4, 0.1]},
               "StandardScaler", "Sieć z jedną warstwą ukrytą; solver lbfgs dla małych danych."),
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
    missing = set(all_classes) - set(by_class) - set(EXCLUDED)
    assert not missing, f"Classes with no config and no exclusion: {missing}"
    assert len(set(c.name for c in configs)) == len(configs), "Duplicate config names"

    rows = []
    for cls in all_classes:
        if cls in EXCLUDED:
            rows.append((cls, "excluded", "", EXCLUDED[cls]))
        else:
            names = ", ".join(c.name for c in by_class[cls])
            notes = " ".join(dict.fromkeys(c.note for c in by_class[cls]))
            rows.append((cls, "tested", names, notes))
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
    tasks = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(evaluate_split)(config, X_dev, y_dev, id_dev, split_no, train_idx, val_idx)
        for config in configs
        for split_no, (train_idx, val_idx) in enumerate(outer_splits)
    )
    results = []
    start = time.perf_counter()
    for result in tasks:  # yields in task order, so a config is done after its last split
        results.append(result)
        if len(results) % len(outer_splits) == 0:
            config_rows = [row for row, _, _ in results[-len(outer_splits):]]
            f1 = np.mean([row["f1_macro"] for row in config_rows])
            n_done = len(results) // len(outer_splits)
            print(f"  [{n_done:2d}/{len(configs)}] {config_rows[0]['config']:<32} F1 {100 * f1:5.1f}%  "
                  f"({time.perf_counter() - start:5.1f} s)", flush=True)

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

    # Models that will be evaluated on the test set (in this rank order); frozen together with this file
    role = pd.Series("", index=ranking.index)
    role[ranking["config"].isin(REFERENCE_FINALISTS)] = "reference"
    role[ranking["rank"] <= N_TOP_FINALISTS] = "top"
    role[ranking["rank"] == 1] = "winner"
    ranking.insert(2, "test_role", role)
    return ranking


def run_scaling_experiment(X_dev, y_dev, outer_splits, out_dir):
    """Fixed models with and without StandardScaler on the same outer splits; no tuning."""
    n_features = X_dev.shape[1]
    models = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVC RBF (C=1, gamma='scale')": SVC(kernel="rbf", C=1, gamma="scale"),
        f"SVC RBF (C=1, gamma=1/{n_features})": SVC(kernel="rbf", C=1, gamma=1 / n_features),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }
    rows = []
    for name, model in models.items():
        for scaled in (False, True):
            for split_no, (train_idx, val_idx) in enumerate(outer_splits):
                repeat, fold = divmod(split_no, OUTER_FOLDS)
                X_train, y_train = X_dev.iloc[train_idx], y_dev[train_idx]
                pipeline = pipe(clone(model), StandardScaler() if scaled else None)
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_dev.iloc[val_idx])

                X_model = pipeline["prep"].transform(X_train) if scaled else X_train.to_numpy()
                rows.append({
                    "model": name,
                    "scaled": scaled,
                    "repeat": repeat + 1,
                    "fold": fold,
                    "f1_macro": f1_score(y_dev[val_idx], y_pred, average="macro", zero_division=0),
                    "accuracy": accuracy_score(y_dev[val_idx], y_pred),
                    "x_variance": X_model.var(),
                    "gamma_scale": 1 / (n_features * X_model.var()),  # definition of gamma='scale'
                })
    scaling = pd.DataFrame(rows)
    scaling.to_csv(out_dir / "scaling.csv", index=False)
    return scaling


def tune_final(config, X_dev, y_dev):
    """Final tuning of one config on the whole development set; test data is never passed here."""
    cv = StratifiedKFold(n_splits=FINAL_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(clone(config.base), config.grid, scoring="f1_macro", cv=cv, n_jobs=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        search.fit(X_dev, y_dev)  # all candidates x 5 folds, then refit of the best on all 142 samples
        tune_time = time.perf_counter() - start

    row = {
        "config": config.name,
        "n_candidates": config.n_candidates,
        "best_params": json.dumps(search.best_params_, default=str),
        "tuning_f1_macro": search.best_score_,
        "tune_time": tune_time,
        "refit_time": search.refit_time_,
    }
    messages = [f"{config.name} [final] {w.category.__name__}: {w.message}" for w in caught]
    return search.best_estimator_, row, list(dict.fromkeys(messages))


def run_final_tuning(configs, X_dev, y_dev, n_jobs, out_dir):
    results = Parallel(n_jobs=n_jobs)(delayed(tune_final)(config, X_dev, y_dev) for config in configs)
    models = {row["config"]: model for model, row, _ in results}
    messages = [msg for _, _, config_messages in results for msg in config_messages]

    final_params = pd.DataFrame([row for _, row, _ in results])
    with open(out_dir / "warnings.txt", "a") as file:  # run_outer_cv has already created this file
        file.writelines(msg + "\n" for msg in messages)
    return models, final_params


def measure_costs(models, X_dev, y_dev, n_repeats=5):
    """Median fit and predict time, one model at a time; times from parallel runs are inflated by the busy CPU."""
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the same fits are already recorded in warnings.txt
        for name, model in models.items():
            fit_times, predict_times = [], []
            for _ in range(n_repeats):
                fresh = clone(model)  # the models used on the test set stay untouched
                start = time.perf_counter()
                fresh.fit(X_dev, y_dev)
                fitted = time.perf_counter()
                fresh.predict(X_dev)
                fit_times.append(fitted - start)
                predict_times.append(time.perf_counter() - fitted)
            rows.append({
                "config": name,
                "fit_ms": 1000 * np.median(fit_times),
                "predict_ms": 1000 * np.median(predict_times),
            })
    return pd.DataFrame(rows)


def evaluate_on_test(models, ranking, X_test, y_test, id_test, out_dir):
    """The single final evaluation: only the frozen finalists, in CV rank order."""
    rows, predictions = [], []
    for finalist in ranking[ranking["test_role"] != ""].itertuples():
        start = time.perf_counter()
        y_pred = models[finalist.config].predict(X_test)
        predict_time = time.perf_counter() - start

        n_correct = int((y_pred == y_test).sum())
        wilson = binomtest(n_correct, len(y_test)).proportion_ci(confidence_level=0.95, method="wilson")
        rows.append({
            "rank": finalist.rank,
            "config": finalist.config,
            "test_role": finalist.test_role,
            "n_test": len(y_test),
            "n_errors": len(y_test) - n_correct,
            **compute_metrics(y_test, y_pred),
            "accuracy_ci_low": wilson.low,
            "accuracy_ci_high": wilson.high,
            "predict_time": predict_time,
        })
        predictions.append(pd.DataFrame({
            "config": finalist.config,
            "split": "test",
            "repeat": "",
            "fold": "",
            "sample_id": id_test,
            "y_true": y_test,
            "y_pred": y_pred,
        }))

    test_results = pd.DataFrame(rows)
    test_results.to_csv(out_dir / "test_results.csv", index=False)
    # Appended below the OOF rows written by run_outer_cv (same columns), so those rows stay unchanged
    pd.concat(predictions).to_csv(out_dir / "predictions.csv", mode="a", header=False, index=False)
    return test_results


def parse_args():
    parser = argparse.ArgumentParser(description="Wine classifier tournament (nested CV)")
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="output directory")
    parser.add_argument("--smoke", action="store_true", help="quick installation check: only 2 outer splits, real test set not used")
    return parser.parse_args()


def main():
    args = parse_args()

    # PassiveAggressiveClassifier warns on every construction, also when joblib unpickles a task in a worker
    # process (outside evaluate_split). It is already recorded per task in warnings.txt, so silence the
    # duplicates on the console; PYTHONWARNINGS passes the same filter to the worker processes.
    pa_filter = "ignore:Class PassiveAggressiveClassifier is deprecated:FutureWarning"
    os.environ["PYTHONWARNINGS"] = pa_filter
    warnings.filterwarnings("ignore", message="Class PassiveAggressiveClassifier is deprecated", category=FutureWarning)

    X, y, sample_id = load_data()
    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        X, y, sample_id, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Cały zbiór:  {X.shape[0]} próbek, {X.shape[1]} cech, klasy {np.bincount(y).tolist()}")
    print(f"Development: {len(y_dev)} próbek, klasy {np.bincount(y_dev).tolist()}")
    print(f"Test:        {len(y_test)} próbek, klasy {np.bincount(y_test).tolist()}")

    outer_splits = make_outer_splits(X_dev, y_dev)
    save_splits(y, id_dev, id_test, outer_splits, args.out)
    train_sizes = sorted({len(tr) for tr, _ in outer_splits})
    val_sizes = sorted({len(va) for _, va in outer_splits})
    print(f"Zewnętrzna CV: {len(outer_splits)} podziałów, trening {train_sizes}, walidacja {val_sizes}")
    print("[OK] splits.csv")

    data_stats = compute_data_stats(X, y, X_dev, y_dev, y_test)
    data_stats.to_csv(args.out / "data_stats.csv", index=False)
    print("[OK] data_stats.csv")

    configs = make_configs()
    registry, config_table = save_registry(configs, args.out)
    status = registry["status"].value_counts()
    print(
        f"Rejestr: {len(configs)} konfiguracji, {config_table['n_candidates'].sum()} kandydatów; klasy: "
        f"przetestowane {status.get('tested', 0)}, wykluczone {status.get('excluded', 0)} (razem {len(registry)})"
    )
    print("[OK] registry.csv, configs.csv")

    splits_to_run = outer_splits[:2] if args.smoke else outer_splits
    print(f"CV{' (smoke)' if args.smoke else ''}: {len(configs)} konfiguracji × {len(splits_to_run)} podziałów "
          f"= {len(configs) * len(splits_to_run)} zadań, --jobs {args.jobs}", flush=True)
    start = time.perf_counter()
    folds, predictions, messages = run_outer_cv(configs, X_dev, y_dev, id_dev, splits_to_run, args.jobs, args.out)
    print(
        f"[OK] folds.csv ({len(folds)} wierszy), predictions.csv ({len(predictions)} predykcji OOF), "
        f"warnings.txt ({len(messages)} ostrzeżeń) — {time.perf_counter() - start:.1f} s"
    )

    ranking = make_ranking(folds)
    ranking.to_csv(args.out / "ranking.csv", index=False)
    print(f"[OK] ranking.csv -> wszystkie pliki w {args.out}/")
    print("Ranking (top 10):")
    for r in ranking.head(10).itertuples():
        print(f"  {r.rank:2d}. {r.config:<32} F1 {100 * r.f1_macro_mean:5.1f} ± {r.f1_macro_sd_pp:4.1f} pp, "
              f"acc {100 * r.accuracy_mean:5.1f}%")
    finalists = ranking[ranking["test_role"] != ""]
    print("Finaliści na test (kolejność rankingu CV):")
    for r in finalists.itertuples():
        print(f"  {r.rank:2d}. {r.config:<32} [{r.test_role}]")

    # The ranking is already saved, so nothing below can change the choice of finalists
    scaling = run_scaling_experiment(X_dev, y_dev, splits_to_run, args.out)
    print(f"[OK] scaling.csv ({len(scaling)} wierszy), średnie F1 bez -> ze skalowaniem:")
    for name, rows in scaling.groupby("model", sort=False):
        f1 = 100 * rows.groupby("scaled")["f1_macro"].mean()
        print(f"  {name:<32} {f1[False]:5.1f}% -> {f1[True]:5.1f}%")

    if args.smoke:
        # The first outer split of dev plays the role of dev/test, so a smoke run never touches the real test set
        train_idx, val_idx = outer_splits[0]
        X_final, y_final = X_dev.iloc[train_idx], y_dev[train_idx]
        X_eval, y_eval, id_eval = X_dev.iloc[val_idx], y_dev[val_idx], id_dev[val_idx]
    else:
        X_final, y_final = X_dev, y_dev
        X_eval, y_eval, id_eval = X_test, y_test, id_test

    models, final_params = run_final_tuning(configs, X_final, y_final, args.jobs, args.out)
    final_params = final_params.merge(measure_costs(models, X_final, y_final), on="config")
    final_params.to_csv(args.out / "final_params.csv", index=False)
    print(f"[OK] final_params.csv ({len(final_params)} konfiguracji, strojenie na {len(y_final)} próbkach)")

    test_results = evaluate_on_test(models, ranking, X_eval, y_eval, id_eval, args.out)
    print("[OK] test_results.csv, predykcje dopisane do predictions.csv")
    print(f"{'Pseudo-test (smoke)' if args.smoke else 'Test'}, {len(y_eval)} próbek (kolejność rankingu CV):")
    for r in test_results.itertuples():
        print(f"  {r.rank:2d}. {r.config:<32} F1 {100 * r.f1_macro:5.1f}%, acc {100 * r.accuracy:5.1f}% "
              f"[{100 * r.accuracy_ci_low:.1f}; {100 * r.accuracy_ci_high:.1f}], błędy {r.n_errors}")


if __name__ == "__main__":
    main()
