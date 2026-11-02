"""
What this script does
---------------------
1. Loads every pair of GADM level-1 regions from the DuckDB database built by
   `load_data.py`, and labels each pair as domestic or international.
2. Correlates "is the pair domestic?" (1 or 0) with log10(SCI), using
   point-biserial (Pearson) and Spearman correlation, and summarizes the SCI
   of each pair type.
3. For each region, computes its typical SCI with domestic regions and with
   foreign regions, and correlates the two across regions.
4. Saves two preliminary plots:
   - a scatter plot of each region's domestic vs. international SCI
   - histograms of log10(SCI) for domestic vs. international pairs


Outputs (all in the `results/` folder)
--------------------------------------
- region_domestic_vs_international.png : scatter plot, one point per region
- sci_by_pair_type_histogram.png       : SCI distribution by pair type
- region_sci_summary.csv               : the per-region values behind the scatter
- pair_type_summary.csv                : SCI statistics for each pair type
- correlations.csv                     : every correlation printed at the end
"""

from pathlib import Path

import duckdb
import matplotlib

# Use a non-interactive backend so the script works without a display
# (e.g. over SSH or when run from a terminal). It only saves image files.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "meta.duckdb"
RESULTS_DIR = PROJECT_DIR / "results"

SCI_TABLE = "sci_gadm1"

PAIR_TYPE_COLORS = {"domestic": "tab:blue", "international": "tab:orange"}


def load_region_pairs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return one row per pair of regions: region_a, region_b, sci, log_sci,
    is_domestic, pair_type.

    Rows are filtered so that:
    - each pair appears only once. SCI is symmetric (A->B equals B->A), so
      keeping both directions would count every pair twice. Keeping only
      region_a < region_b (alphabetically) keeps exactly one direction.
    - a region paired with itself is dropped, since it isn't a "pair".
    - SCI is positive, since log10(0) is undefined.

    SCI is very skewed (a few huge values, many small ones), so it is
    analyzed on a log scale.
    """
    query = f"""
        SELECT
            user_region                               AS region_a,
            friend_region                             AS region_b,
            scaled_sci                                AS sci,
            LOG10(scaled_sci)                         AS log_sci,
            (user_country = friend_country)::INTEGER  AS is_domestic
        FROM {SCI_TABLE}
        WHERE user_region < friend_region
          AND scaled_sci > 0
    """
    pairs = connection.execute(query).df()
    pairs["pair_type"] = np.where(pairs["is_domestic"] == 1, "domestic", "international")

    num_domestic = int(pairs["is_domestic"].sum())
    print(f"Loaded {len(pairs):,} region pairs "
          f"({num_domestic:,} domestic, {len(pairs) - num_domestic:,} international).")
    return pairs


def load_region_summary(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    query = f"""
        SELECT
            user_region   AS region,
            user_country  AS country,
            AVG(LOG10(scaled_sci)) FILTER (WHERE user_country =  friend_country)
                          AS mean_log_sci_domestic,
            AVG(LOG10(scaled_sci)) FILTER (WHERE user_country <> friend_country)
                          AS mean_log_sci_international,
            COUNT(*) FILTER (WHERE user_country = friend_country)
                          AS num_domestic_partners
        FROM {SCI_TABLE}
        WHERE user_region <> friend_region
          AND scaled_sci > 0
        GROUP BY user_region, user_country
    """
    region_summary = connection.execute(query).df()
    print(f"Summarized {len(region_summary):,} regions.")
    return region_summary


def correlate(x: pd.Series, y: pd.Series, description: str) -> dict:
    """Compute Pearson and Spearman correlation between two columns.

    - Pearson measures how well a straight line fits the points. When one of
      the variables is 0/1 (like is_domestic), Pearson is called the
      "point-biserial" correlation.
    - Spearman only looks at rank order, so it is robust to outliers and
      doesn't assume a straight-line relationship.

    Note: with millions of pairs, p-values will almost always be tiny. The
    correlation values themselves are the more informative numbers.
    """
    pearson_result = stats.pearsonr(x, y)
    spearman_result = stats.spearmanr(x, y)

    return {
        "comparison": description,
        "n": len(x),
        "pearson_r": pearson_result.statistic,
        "pearson_p_value": pearson_result.pvalue,
        "spearman_rho": spearman_result.statistic,
        "spearman_p_value": spearman_result.pvalue,
    }


def summarize_pair_types(pairs: pd.DataFrame) -> pd.DataFrame:
    """SCI statistics (count, median, mean of log10) for each pair type."""
    summary = (
        pairs.groupby("pair_type")
        .agg(
            num_pairs=("sci", "size"),
            median_sci=("sci", "median"),
            mean_log_sci=("log_sci", "mean"),
        )
        .reset_index()
    )
    return summary


def plot_region_scatter(regions: pd.DataFrame, correlation: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 6))

    # Points are small and semi-transparent because about 3,000 overlap.
    axes.scatter(
        regions["mean_log_sci_domestic"],
        regions["mean_log_sci_international"],
        s=8,
        alpha=0.4,
        color="tab:purple",
        label=f"regions (n = {len(regions):,})",
    )

    # Least-squares trend line through the points.
    slope, intercept = np.polyfit(
        regions["mean_log_sci_domestic"], regions["mean_log_sci_international"], deg=1
    )
    line_x = np.linspace(regions["mean_log_sci_domestic"].min(),
                         regions["mean_log_sci_domestic"].max(), 100)
    axes.plot(line_x, slope * line_x + intercept, color="black", linewidth=2,
              label=f"fit: slope = {slope:.2f}")

    # Reference line y = x, drawn across the full visible range.
    lower = min(axes.get_xlim()[0], axes.get_ylim()[0])
    upper = max(axes.get_xlim()[1], axes.get_ylim()[1])
    axes.plot([lower, upper], [lower, upper], color="gray", linestyle="--",
              linewidth=1, label="y = x (equal at home and abroad)")

    axes.set_title(
        "Per-region connectedness: domestic vs. international\n"
        f"Pearson r = {correlation['pearson_r']:.2f}, "
        f"Spearman rho = {correlation['spearman_rho']:.2f}"
    )
    axes.set_xlabel("mean log10(SCI) with regions in the SAME country")
    axes.set_ylabel("mean log10(SCI) with regions in OTHER countries")
    axes.legend(loc="upper left", markerscale=2)
    axes.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved scatter plot to {output_path}")


def plot_pair_type_histogram(pairs: pd.DataFrame, correlation: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 5))
    bins = np.linspace(pairs["log_sci"].min(), pairs["log_sci"].max(), 60)

    for pair_type, color in PAIR_TYPE_COLORS.items():
        group = pairs.loc[pairs["pair_type"] == pair_type, "log_sci"]
        axes.hist(group, bins=bins, density=True, alpha=0.5, color=color,
                  label=f"{pair_type} ({len(group):,} pairs)")

    axes.set_title(
        "SCI distribution: domestic vs. international region pairs\n"
        f"point-biserial r = {correlation['pearson_r']:.2f}, "
        f"Spearman rho = {correlation['spearman_rho']:.2f}"
    )
    axes.set_xlabel("log10(scaled SCI)")
    axes.set_ylabel("share of pairs (density)")
    axes.legend()
    axes.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved histogram to {output_path}")



def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # read_only so this script can never change the database.
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    pairs = load_region_pairs(connection)
    region_summary = load_region_summary(connection)
    connection.close()

    #Pair level: does sharing a country go with higher SCI?
    pair_types = summarize_pair_types(pairs)
    print("\nSCI by pair type:")
    print(pair_types.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))

    medians = pair_types.set_index("pair_type")["median_sci"]
    print(f"Median domestic SCI is {medians['domestic'] / medians['international']:,.0f}x "
          "the median international SCI.")

    pair_correlation = correlate(
        pairs["is_domestic"], pairs["log_sci"], "is_domestic vs log10(SCI), all region pairs"
    )

    # Region level: connected at home <-> connected abroad?
    regions = region_summary.dropna(subset=["mean_log_sci_domestic"])
    region_correlation = correlate(
        regions["mean_log_sci_domestic"],
        regions["mean_log_sci_international"],
        "region mean log10(SCI): domestic vs international",
    )

    correlations = pd.DataFrame([pair_correlation, region_correlation])
    print("\nCorrelations:")
    print(correlations.to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    print()

    plot_region_scatter(regions, region_correlation,
                        RESULTS_DIR / "region_domestic_vs_international.png")
    plot_pair_type_histogram(pairs, pair_correlation,
                             RESULTS_DIR / "sci_by_pair_type_histogram.png")

    regions.to_csv(RESULTS_DIR / "region_sci_summary.csv", index=False)
    pair_types.to_csv(RESULTS_DIR / "pair_type_summary.csv", index=False)
    correlations.to_csv(RESULTS_DIR / "correlations.csv", index=False)
    print(f"Saved summaries and correlations to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
