import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import load_data

RESULTS_DIR = Path("results")
TABLES_DIR = Path("tables")
FIGURES_DIR = Path("figures")

# No titles inside figures - number and caption are added in the report
PLOT_STYLE = {
    "figure.figsize": (5.2, 3.4),
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
# Shared by all per-class plots; differs from the dev/test colors (tab:blue, tab:orange)
CLASS_COLORS = ["tab:green", "tab:red", "tab:purple"]
CLASS_MARKERS = ["o", "s", "^"]


def load_dev_data():
    X, y, sample_id = load_data()
    splits = pd.read_csv(RESULTS_DIR / "splits.csv")
    assert (splits["sample_id"].to_numpy() == sample_id).all()
    is_dev = (splits["split"] == "dev").to_numpy()
    return X[is_dev], y[is_dev]


def save_feature_stats_tables(data_stats, out_dir):
    stats = data_stats[(data_stats["scope"] == "dev") & ~data_stats["item"].str.startswith("class_")]
    # pivot sorts features alphabetically - restore the load_wine column order
    table = stats.pivot(index="item", columns="statistic", values="value").reindex(stats["item"].unique())
    table = table.rename_axis(index="feature", columns=None).reset_index()

    table = table.round(2)
    table[["feature", "mean", "std", "min", "max"]].to_csv(out_dir / "descriptive_stats.csv", index=False)
    table[["feature", "q1", "median", "q3"]].to_csv(out_dir / "quartiles.csv", index=False)


def plot_class_distribution(data_stats, out_dir):
    counts = data_stats[(data_stats["statistic"] == "count") & data_stats["scope"].isin(["dev", "test"])]
    counts = counts.pivot(index="item", columns="scope", values="value").astype(int)
    classes = np.arange(len(counts))
    width = 0.38

    fig, ax = plt.subplots()
    for offset, scope, name in [(-width / 2, "dev", "development"), (width / 2, "test", "test")]:
        values = counts[scope]
        bars = ax.bar(classes + offset, values, width, label=f"{name} (n = {values.sum()})")
        ax.bar_label(bars, labels=[f"{v} ({v / values.sum():.0%})" for v in values], padding=2, fontsize=9)

    ax.xaxis.grid(False)
    ax.set_xticks(classes, [item.removeprefix("class_") for item in counts.index])
    ax.set_xlabel("Klasa (odmiana winorośli)")
    ax.set_ylabel("Liczba próbek")
    ax.margins(y=0.1)
    ax.legend()
    fig.savefig(out_dir / "class_distribution.png")
    plt.close(fig)


def plot_feature_boxplots(X_dev, y_dev, out_dir):
    classes = np.unique(y_dev)
    fig, axes = plt.subplots(4, 4, figsize=(6.3, 6.3))

    for ax, feature in zip(axes.flat, X_dev.columns):
        boxes = ax.boxplot([X_dev.loc[y_dev == c, feature] for c in classes], tick_labels=classes,
                           patch_artist=True, medianprops={"color": "black"}, flierprops={"markersize": 3})
        for patch, color in zip(boxes["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(feature.replace("_of_diluted", "_of_\ndiluted"), fontsize=8)
        ax.tick_params(labelsize=8)
        ax.xaxis.grid(False)

    for ax in axes.flat[len(X_dev.columns):]:
        ax.set_visible(False)

    fig.supxlabel("Klasa", fontsize=10)
    fig.supylabel("Wartość cechy", fontsize=10)
    fig.savefig(out_dir / "feature_boxplots.png")
    plt.close(fig)


def plot_correlation_heatmap(corr, out_dir):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(6.3, 6.6))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            r = corr.iat[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(r) > 0.6 else "black")

    labels = [feature.replace("_of_diluted", "_of_\ndiluted") for feature in corr.columns]
    ax.set_xticks(range(n), labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("Cecha")
    ax.set_ylabel("Cecha")
    ax.grid(False)
    fig.savefig(out_dir / "correlation_heatmap.png")
    plt.close(fig)


def save_correlation_pairs(corr, out_dir):
    upper_triangle = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper_triangle).stack().reset_index()
    pairs.columns = ["feature_1", "feature_2", "r"]
    pairs = pairs.loc[pairs["r"].abs().sort_values(ascending=False).index]
    pairs.round(2).to_csv(out_dir / "correlation_pairs.csv", index=False)


def save_pca_outputs(X_dev, y_dev, figures_dir, tables_dir):
    # Visualization only - classifiers are trained on all 13 original features
    pca = make_pipeline(StandardScaler(), PCA())
    scores = pca.fit_transform(X_dev)
    ratio = pca[-1].explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    for c, color, marker in zip(np.unique(y_dev), CLASS_COLORS, CLASS_MARKERS):
        is_class = y_dev == c
        ax.scatter(scores[is_class, 0], scores[is_class, 1], color=color, marker=marker, alpha=0.75,
                   edgecolor="white", linewidth=0.5, label=f"klasa {c} (n = {is_class.sum()})")
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} wariancji)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} wariancji)")
    ax.legend()
    fig.savefig(figures_dir / "pca_2d.png")
    plt.close(fig)

    pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(ratio))],
        "explained_variance_pct": 100 * ratio,
        "cumulative_pct": 100 * ratio.cumsum(),
    }).round(1).to_csv(tables_dir / "pca_explained_variance.csv", index=False)


def save_registry_tables(results_dir, out_dir):
    registry = pd.read_csv(results_dir / "registry.csv", keep_default_na=False)
    registry["status"] = registry["status"].map({"tested": "przetestowana", "excluded": "poza rankingiem"})
    registry.to_csv(out_dir / "registry.csv", index=False)

    configs = pd.read_csv(results_dir / "configs.csv", keep_default_na=False)
    total = pd.DataFrame([{"name": "Razem", "n_candidates": configs["n_candidates"].sum()}])
    pd.concat([configs, total], ignore_index=True).to_csv(out_dir / "configs.csv", index=False)


def save_result_tables(ranking, test_results, out_dir):
    # One decimal place: smaller differences are far below the fold-to-fold SD (full precision is in results/)
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    cv = 100 * ranking[[f"{m}_mean" for m in metrics]]
    cv.insert(0, "config", ranking["config"])
    cv["f1_macro_sd_pp"] = ranking["f1_macro_sd_pp"]
    cv.round(1).to_csv(out_dir / "cv_results.csv", index=False)

    ci_low, ci_high = 100 * test_results["accuracy_ci_low"], 100 * test_results["accuracy_ci_high"]
    pd.DataFrame({
        "config": test_results["config"],
        "cv_rank": test_results["rank"],
        "accuracy": 100 * test_results["accuracy"],
        "accuracy_ci95": [f"{low:.1f}–{high:.1f}" for low, high in zip(ci_low, ci_high)],
        "f1_macro": 100 * test_results["f1_macro"],
        "n_errors": test_results["n_errors"],
    }).round(1).to_csv(out_dir / "test_results.csv", index=False)


def plot_cv_ranking(ranking, out_dir):
    mean, sd = 100 * ranking["f1_macro_mean"], ranking["f1_macro_sd_pp"]
    x_min = 78
    visible = mean > x_min  # DummyClassifier is far off the scale - annotated instead of squashing the other models
    finalist = ranking["test_role"].notna()

    fig, ax = plt.subplots(figsize=(6.3, 8))
    for rows, color, label in [(visible & finalist, "tab:blue", "wybrany do oceny na teście"),
                               (visible & ~finalist, "gray", "pozostałe konfiguracje")]:
        ax.errorbar(mean[rows], ranking["rank"][rows], xerr=sd[rows], fmt="o", color=color, markersize=5,
                    elinewidth=1.2, capsize=2, label=label)
    threshold = mean[0] - sd[0]
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1,
               label=f"zwycięzca − 1 SD ({threshold:.1f}%)")
    for r in ranking[~visible].itertuples():
        ax.annotate(f"poza skalą: {100 * r.f1_macro_mean:.1f} ± {r.f1_macro_sd_pp:.1f}", xy=(x_min, r.rank),
                    xytext=(x_min + 1.5, r.rank), va="center", fontsize=8, color="tab:blue",
                    arrowprops={"arrowstyle": "->", "color": "tab:blue"})

    ax.set_xlim(x_min, 101.5)
    ax.set_ylim(len(ranking) + 0.7, 0.3)  # rank 1 at the top
    ax.set_yticks(ranking["rank"], [f"{r.rank}. {r.config}" for r in ranking.itertuples()], fontsize=8)
    ax.yaxis.grid(False)
    ax.set_xlabel("F1 macro w zewnętrznej CV [%], średnia z 10 foldów ± 1 SD")
    ax.set_ylabel("Miejsce w rankingu CV i konfiguracja")
    ax.legend(loc="upper left")
    fig.savefig(out_dir / "cv_ranking.png")
    plt.close(fig)


def plot_test_results(test_results, out_dir):
    y_pos = np.arange(len(test_results))  # rows are already in the frozen CV rank order
    height = 0.38

    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    accuracy, f1 = 100 * test_results["accuracy"], 100 * test_results["f1_macro"]
    bars = ax.barh(y_pos - height / 2, accuracy, height, color="#1b6e7a", label="accuracy")
    ax.bar_label(bars, [f"{v:.1f} (błędy: {n})" for v, n in zip(accuracy, test_results["n_errors"])],
                 padding=3, fontsize=9)
    bars = ax.barh(y_pos + height / 2, f1, height, color="#8cc5cc", label="F1 macro")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)

    ax.set_xlim(0, 125)  # room for the labels
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(y_pos, [f"{r.rank}. {r.config}" for r in test_results.itertuples()])
    ax.invert_yaxis()
    ax.yaxis.grid(False)
    ax.set_xlabel(f"Wynik na teście [%], n = {test_results['n_test'].iloc[0]}")
    ax.set_ylabel("Miejsce w rankingu CV i model")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "test_results.png")
    plt.close(fig)


def save_tuning_tables(folds, ranking, out_dir):
    table = pd.DataFrame({
        "config": ranking["config"],
        "base_f1_macro": 100 * ranking["base_f1_macro_mean"],
        "tuned_f1_macro": 100 * ranking["f1_macro_mean"],
    })
    table["change_pp"] = table["tuned_f1_macro"] - table["base_f1_macro"]
    table = table.round(1).sort_values("change_pp", ascending=False, kind="stable")
    table["change_pp"] += 0.0  # turns -0.0 into 0.0
    table.to_csv(out_dir / "base_vs_tuned.csv", index=False)

    # Base and tuned model were evaluated on the same outer split, so they can be compared split by split
    folds = folds.assign(change_pp=(100 * (folds["f1_macro"] - folds["base_f1_macro"])).round(6))
    grouped = folds.groupby("config")
    details = pd.DataFrame({
        "change_sd_pp": grouped["change_pp"].std(ddof=1).round(1),
        "n_better": grouped["change_pp"].agg(lambda change: (change > 0).sum()),
        "n_same": grouped["change_pp"].agg(lambda change: (change == 0).sum()),
        "n_worse": grouped["change_pp"].agg(lambda change: (change < 0).sum()),
        "n_param_sets": grouped["best_params"].nunique(),
    })
    table[["config", "change_pp"]].merge(details, on="config").to_csv(out_dir / "tuning_details.csv", index=False)


def save_scaling_table(scaling, out_dir):
    f1 = 100 * scaling.pivot_table(index="model", columns="scaled", values="f1_macro", aggfunc="mean", sort=False)
    pd.DataFrame({
        "model": f1.index,
        "f1_unscaled": f1[False].to_numpy(),
        "f1_scaled": f1[True].to_numpy(),
        "change_pp": (f1[True] - f1[False]).to_numpy(),
    }).round(1).to_csv(out_dir / "scaling.csv", index=False)


def save_final_params_table(final_params, ranking, out_dir):
    def readable(best_params):
        # "model__C" -> "C": the first part is only the name of the Pipeline step
        return ", ".join(f"{key.split('__', 1)[1]}={value}" for key, value in json.loads(best_params).items())

    table = ranking[["config"]].merge(final_params, on="config")  # CV rank order, as in the other tables
    table["best_params"] = table["best_params"].map(readable)
    table[["config", "best_params", "fit_ms", "predict_ms"]].round(1).to_csv(out_dir / "final_params.csv", index=False)


def plot_scaling_effect(scaling, out_dir):
    models = scaling["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6.3, 3.5), sharey=True)

    for ax, model in zip(axes, models):
        f1 = 100 * scaling[scaling["model"] == model].pivot(
            index=["repeat", "fold"], columns="scaled", values="f1_macro")
        for i, (_, split) in enumerate(f1.iterrows()):
            ax.plot([0, 1], split, color="gray", alpha=0.5, linewidth=1,
                    label="pojedynczy podział" if i == 0 else None)
        mean = f1.mean()
        ax.plot([0, 1], mean, color="tab:blue", linewidth=2.5, marker="o", label="średnia z 10 podziałów")
        for x, side, align in [(0, -7, "right"), (1, 7, "left")]:
            ax.annotate(f"{mean.iloc[x]:.1f}", (x, mean.iloc[x]), xytext=(side, 0), textcoords="offset points",
                        ha=align, va="center", fontsize=9)
        ax.set_title(model.replace(" (", "\n("), fontsize=9)
        ax.set_xticks([0, 1], ["bez", "ze"])
        ax.set_xlim(-1, 2)  # room for the labels
        ax.xaxis.grid(False)

    axes[0].set_ylim(0, 103)
    axes[0].set_ylabel("F1 macro w zewnętrznej CV [%]")
    fig.supxlabel("StandardScaler", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    fig.savefig(out_dir / "scaling_effect.png")
    plt.close(fig)


def save_train_val_gap_table(ranking, out_dir):
    table = pd.DataFrame({
        "config": ranking["config"],
        "train_f1_macro": 100 * ranking["train_f1_macro_mean"],
        "val_f1_macro": 100 * ranking["f1_macro_mean"],
    })
    table["gap_pp"] = table["train_f1_macro"] - table["val_f1_macro"]
    table = table.sort_values("gap_pp", ascending=False, kind="stable")
    table.round(1).to_csv(out_dir / "train_val_gap.csv", index=False)


def plot_confusion_matrix(predictions, out_path):
    counts = confusion_matrix(predictions["y_true"], predictions["y_pred"])
    row_share = counts / counts.sum(axis=1, keepdims=True)  # diagonal = recall of each class
    classes = range(len(counts))

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for i in classes:
        for j in classes:
            ax.text(j, i, f"{counts[i, j]}\n({row_share[i, j]:.1%})", ha="center", va="center",
                    color="white" if row_share[i, j] > 0.5 else "black")

    ax.set_xticks(classes)
    ax.set_yticks(classes, [f"{c}\n(n = {n})" for c, n in zip(classes, counts.sum(axis=1))])
    ax.grid(False)
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa prawdziwa", labelpad=8)
    fig.savefig(out_path)
    plt.close(fig)


def save_test_per_class_table(predictions, test_results, out_dir):
    test = predictions[predictions["split"] == "test"]
    y_true = test.drop_duplicates("sample_id").set_index("sample_id")["y_true"].sort_index()
    y_pred = test.pivot(index="sample_id", columns="config", values="y_pred")  # also sorted by sample_id

    # Finalists with identical predictions share rows - their metrics are identical too
    groups = {}
    for config in test_results["config"]:
        groups.setdefault(tuple(y_pred[config]), []).append(config)

    rows = []
    for group_pred, configs in groups.items():
        precision, recall, f1, n_samples = precision_recall_fscore_support(y_true, group_pred)
        for c in range(len(n_samples)):
            rows.append({"config": ", ".join(configs), "class": c, "precision": 100 * precision[c],
                         "recall": 100 * recall[c], "f1": 100 * f1[c], "n_samples": n_samples[c]})
    pd.DataFrame(rows).round(1).to_csv(out_dir / "test_per_class.csv", index=False)


def save_error_tables(predictions, test_results, out_dir):
    # DummyClassifier guesses at random, so its errors say nothing about the samples
    predictions = predictions[predictions["config"] != "DummyClassifier"]
    errors = predictions[predictions["y_true"] != predictions["y_pred"]]

    def list_models(configs):
        # OOF has two predictions per model and sample (one per repeat), so the number of errors is 1 or 2
        counts = configs.value_counts()
        return ", ".join(f"{c} ({counts[c]})" for c in test_results["config"] if c in counts)

    finalist_errors = errors[errors["config"].isin(test_results["config"])]
    table = finalist_errors.groupby(["split", "sample_id", "y_true", "y_pred"])["config"].agg(list_models)
    table = table.rename("models").reset_index().sort_values("split", ascending=False, kind="stable")  # test first
    table.to_csv(out_dir / "error_list.csv", index=False)

    oof = predictions[predictions["split"] == "oof"]
    oof_errors = errors[errors["split"] == "oof"].groupby("sample_id")
    hard = pd.DataFrame({
        "y_true": oof_errors["y_true"].first(),
        "n_errors": oof_errors.size(),
        "n_predictions": oof.groupby("sample_id").size(),
        "n_models": oof_errors["config"].nunique(),
    }).dropna()  # samples that were never misclassified
    hard.astype(int).sort_values("n_errors", ascending=False, kind="stable").to_csv(out_dir / "hard_samples.csv")


def main():
    TABLES_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.rcParams.update(PLOT_STYLE)

    data_stats = pd.read_csv(RESULTS_DIR / "data_stats.csv")
    save_feature_stats_tables(data_stats, TABLES_DIR)
    plot_class_distribution(data_stats, FIGURES_DIR)

    X_dev, y_dev = load_dev_data()
    plot_feature_boxplots(X_dev, y_dev, FIGURES_DIR)

    corr = X_dev.corr()
    plot_correlation_heatmap(corr, FIGURES_DIR)
    save_correlation_pairs(corr, TABLES_DIR)

    save_pca_outputs(X_dev, y_dev, FIGURES_DIR, TABLES_DIR)

    save_registry_tables(RESULTS_DIR, TABLES_DIR)

    ranking = pd.read_csv(RESULTS_DIR / "ranking.csv")
    test_results = pd.read_csv(RESULTS_DIR / "test_results.csv")
    save_result_tables(ranking, test_results, TABLES_DIR)
    plot_cv_ranking(ranking, FIGURES_DIR)
    plot_test_results(test_results, FIGURES_DIR)

    folds = pd.read_csv(RESULTS_DIR / "folds.csv")
    save_tuning_tables(folds, ranking, TABLES_DIR)

    scaling = pd.read_csv(RESULTS_DIR / "scaling.csv")
    save_scaling_table(scaling, TABLES_DIR)
    plot_scaling_effect(scaling, FIGURES_DIR)

    final_params = pd.read_csv(RESULTS_DIR / "final_params.csv")
    save_final_params_table(final_params, ranking, TABLES_DIR)

    save_train_val_gap_table(ranking, TABLES_DIR)

    predictions = pd.read_csv(RESULTS_DIR / "predictions.csv")
    winner = predictions[predictions["config"] == ranking["config"].iloc[0]]
    plot_confusion_matrix(winner[winner["split"] == "oof"], FIGURES_DIR / "confusion_oof.png")
    plot_confusion_matrix(winner[winner["split"] == "test"], FIGURES_DIR / "confusion_test.png")
    save_test_per_class_table(predictions, test_results, TABLES_DIR)
    save_error_tables(predictions, test_results, TABLES_DIR)


if __name__ == "__main__":
    main()
