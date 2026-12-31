from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import load_data

RESULTS_DIR = Path("results")
TABLES_DIR = Path("tables")
FIGURES_DIR = Path("figures")

# No titles inside figures - number and caption are added in the report
PLOT_STYLE = {
    "figure.figsize": (7, 4.5),
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
# Shared by all per-class plots; differs from the dev/test colors (tab:blue, tab:orange)
CLASS_COLORS = ["tab:green", "tab:red", "tab:purple"]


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
    ax.legend()
    fig.savefig(out_dir / "class_distribution.png")
    plt.close(fig)


def plot_feature_boxplots(X_dev, y_dev, out_dir):
    classes = np.unique(y_dev)
    fig, axes = plt.subplots(5, 3, figsize=(9, 12))

    for ax, feature in zip(axes.flat, X_dev.columns):
        boxes = ax.boxplot([X_dev.loc[y_dev == c, feature] for c in classes], tick_labels=classes,
                           patch_artist=True, medianprops={"color": "black"})
        for patch, color in zip(boxes["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(feature, fontsize=10)
        ax.xaxis.grid(False)

    for ax in axes.flat[len(X_dev.columns):]:
        ax.set_visible(False)

    fig.supxlabel("Klasa (odmiana winorośli)")
    fig.supylabel("Wartość cechy (jednostki oryginalne)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_boxplots.png")
    plt.close(fig)


def plot_correlation_heatmap(corr, out_dir):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            r = corr.iat[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(r) > 0.6 else "black")

    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.columns)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Współczynnik korelacji Pearsona")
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

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for c, color in zip(np.unique(y_dev), CLASS_COLORS):
        is_class = y_dev == c
        ax.scatter(scores[is_class, 0], scores[is_class, 1], color=color, alpha=0.75,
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


if __name__ == "__main__":
    main()
