from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def save_feature_stats_tables(data_stats, out_dir):
    stats = data_stats[(data_stats["scope"] == "dev") & ~data_stats["item"].str.startswith("class_")]
    # pivot sorts features alphabetically - restore the load_wine column order
    table = stats.pivot(index="item", columns="statistic", values="value").reindex(stats["item"].unique())
    table.index.name = "feature"

    table[["mean", "std", "min", "max"]].round(2).to_csv(out_dir / "descriptive_stats.csv")
    table[["q1", "median", "q3"]].round(2).to_csv(out_dir / "quartiles.csv")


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


def main():
    TABLES_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.rcParams.update(PLOT_STYLE)

    data_stats = pd.read_csv(RESULTS_DIR / "data_stats.csv")
    save_feature_stats_tables(data_stats, TABLES_DIR)
    plot_class_distribution(data_stats, FIGURES_DIR)


if __name__ == "__main__":
    main()
