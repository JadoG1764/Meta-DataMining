"""
What this script does
---------------------
Treats the Social Connectedness Index as a matrix and asks how many
"directions" it takes to describe it.

1. Builds a 3,168 x 3,168 matrix with one row and one column per GADM level-1
   region. Cell (i, j) is log10(SCI) between region i and region j, so each
   row is a region's "friendship profile": how connected it is to every
   region in the world. (Every pair has a positive SCI, so the matrix is
   dense, and SCI is symmetric, so the matrix is too.)
2. Runs PCA (SVD of the column-centered matrix) and reports how much of the
   variance the first few components explain. If a handful of components
   explain most of it, global social ties are "low-rank": a few underlying
   factors (geography, language, migration) drive most of the pattern.
3. Interprets the leading components: which continents and regions sit at
   each end, and whether a component just measures how connected a region
   is to everywhere.
4. Measures how many components it takes to tell countries apart: for k
   components, the share of regions whose nearest neighbour (in those k
   dimensions) is in the same country.


Outputs (all in the `results/` folder)
--------------------------------------
- pca_variance_and_country_accuracy.png : variance explained and nearest-
                                          neighbour country accuracy vs k
- pca_scatter.png                       : regions on PC1/PC2 and PC3/PC4,
                                          coloured by continent
- pca_explained_variance.csv            : variance explained per component
- pca_region_scores.csv                 : each region's first 10 PC scores
- pca_component_extremes.csv            : regions at each end of PC1-PC5
- pca_continent_means.csv               : mean score of each continent on PC1-PC5
- pca_country_accuracy.csv              : same-country nearest-neighbour share at each k
"""

import re
from pathlib import Path

import duckdb
import geopandas as gpd
import matplotlib

# Use a non-interactive backend so the script works without a display
# (e.g. over SSH or when run from a terminal). It only saves image files.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "meta.duckdb"
RESULTS_DIR = PROJECT_DIR / "results"

SCI_TABLE = "sci_gadm1"

# Optional extras. If they are missing the script still runs: regions are
# shown by id instead of name, and continents are reported as "Unknown".
# community_map.py downloads both files.
BOUNDARIES_DIR = PROJECT_DIR / "data" / "gadm41_level1"
NATURAL_EARTH_PATH = PROJECT_DIR / "data" / "natural_earth" / "ne_50m_admin_0_countries.zip"

# Numbers of principal components to test when checking country separation.
DIMENSIONS_TO_TEST = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]

NUM_COMPONENTS_TO_INTERPRET = 5   # PC1-PC5 get extremes and continent means
NUM_SCORES_TO_SAVE = 10           # PC1-PC10 go into pca_region_scores.csv
NUM_EXTREME_REGIONS = 5           # regions listed at each end of a component
NUM_COUNTRIES_TO_LABEL = 10       # country labels per scatter panel
# Skip a country label if it would sit closer than this share of the plot's
# width/height to a label already placed, so labels don't pile up.
MIN_LABEL_GAP = 0.07

# One fixed colour per continent, in a fixed order, so a continent always
# has the same colour in every plot. These are the first six slots of a
# colour-blind-checked categorical palette.
CONTINENT_COLORS = {
    "Asia": "#257de0",           # blue
    "Europe": "#f47230",         # orange
    "Africa": "#00b894",         # aqua
    "North America": "#f2a600",  # yellow
    "South America": "#ee7fac",  # magenta
    "Oceania": "#008a17",        # green
    "Unknown": "#999999",
}
PCA_COLOR = "#257de0"
TEXT_COLOR = "#191919"


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------

def load_sci_matrix(connection: duckdb.DuckDBPyConnection) -> tuple[np.ndarray, list[str], list[str]]:
    """Return (matrix, regions, countries).

    matrix[i, j] is log10(SCI) between regions[i] and regions[j]; countries[i]
    is the ISO2 country code of regions[i]. Rows and columns use the same
    order (sorted by region id).

    The diagonal (a region with itself) is kept: it is part of a region's
    friendship profile, and dropping it would leave a hole in every row.
    """
    pairs = connection.execute(f"""
        SELECT user_region, friend_region, LOG10(scaled_sci) AS log_sci
        FROM {SCI_TABLE}
        WHERE scaled_sci > 0
    """).fetchnumpy()

    nodes = connection.execute(
        "SELECT region, country FROM sci_region_nodes ORDER BY region"
    ).fetchnumpy()
    regions = nodes["region"].tolist()
    countries = nodes["country"].tolist()

    # Turn region ids into row/column numbers, then fill the matrix in one go.
    position = {region: index for index, region in enumerate(regions)}
    rows = np.array([position[region] for region in pairs["user_region"].tolist()])
    columns = np.array([position[region] for region in pairs["friend_region"].tolist()])

    matrix = np.full((len(regions), len(regions)), np.nan)
    matrix[rows, columns] = pairs["log_sci"]

    num_missing = int(np.isnan(matrix).sum())
    if num_missing:
        # Not expected (every pair is in the data), but be safe: a missing
        # pair is treated as the weakest connection seen.
        print(f"Warning: {num_missing:,} region pairs have no SCI; filling with the minimum.")
        matrix[np.isnan(matrix)] = np.nanmin(matrix)

    print(f"Built a {matrix.shape[0]:,} x {matrix.shape[1]:,} log10(SCI) matrix "
          f"({len(set(countries))} countries).")
    return matrix, regions, countries


def load_region_names(regions: list[str]) -> dict[str, str]:
    """Return {region id: region name} from the GADM files, where available.

    Only the GID_1 and NAME_1 columns are read (no shapes), so this is quick.
    """
    if not BOUNDARIES_DIR.exists():
        print("GADM boundary files not found; regions will be shown by id.")
        return {}

    names = {}
    for path in sorted(BOUNDARIES_DIR.glob("gadm41_*_1.json.zip")):
        table = gpd.read_file(f"zip://{path.as_posix()}", columns=["GID_1", "NAME_1"],
                              ignore_geometry=True)
        names.update(zip(table["GID_1"], table["NAME_1"].map(add_spaces)))

    num_found = sum(region in names for region in regions)
    print(f"Found names for {num_found:,} of {len(regions):,} regions.")
    return names


def add_spaces(name: str) -> str:
    """Put back the spaces GADM's JSON files leave out of region names.

    GADM writes "NewYork" and "LaAltagracia"; a space goes before every capital
    letter that follows a lowercase one, giving "New York" and "La Altagracia".
    """
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


def load_country_info() -> pd.DataFrame:
    """Return one row per country: iso2, country_name, continent.

    Uses Natural Earth's CONTINENT column. ISO_A2_EH is used instead of
    ISO_A2 because ISO_A2 is "-99" for a few countries (e.g. France, Norway).
    """
    if not NATURAL_EARTH_PATH.exists():
        print("Natural Earth file not found; continents will be 'Unknown'.")
        return pd.DataFrame(columns=["iso2", "country_name", "continent"])

    countries = gpd.read_file(f"zip://{NATURAL_EARTH_PATH.as_posix()}",
                              columns=["ISO_A2_EH", "NAME", "CONTINENT"], ignore_geometry=True)
    countries = countries.rename(columns={"ISO_A2_EH": "iso2", "NAME": "country_name",
                                          "CONTINENT": "continent"})
    # Natural Earth puts a few small islands in "Seven seas"; fold them into
    # the nearest continent group used in the plots.
    countries["continent"] = countries["continent"].replace({"Seven seas (open ocean)": "Africa"})
    return countries[countries["iso2"] != "-99"].drop_duplicates("iso2")


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def run_pca(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, explained_variance_ratio) from PCA of the matrix.

    PCA = SVD of the column-centered matrix: X - mean = U S V^T.
    - scores = U S: each region's coordinates on the principal components.
    - The variance explained by component k is S_k^2 / sum(S^2).

    The matrix is only 3,168 x 3,168, so an exact SVD takes a few seconds.
    """
    centered = matrix - matrix.mean(axis=0)
    left_vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    scores = left_vectors * singular_values
    explained_variance_ratio = singular_values**2 / np.sum(singular_values**2)

    # The sign of each component is arbitrary. Flip each one so the region
    # with the largest absolute score is positive, which makes reruns stable.
    for component in range(scores.shape[1]):
        if scores[np.argmax(np.abs(scores[:, component])), component] < 0:
            scores[:, component] *= -1

    return scores, explained_variance_ratio


def components_needed(explained_variance_ratio: np.ndarray, share: float) -> int:
    """Smallest number of components that together explain `share` of the variance."""
    return int(np.searchsorted(np.cumsum(explained_variance_ratio), share) + 1)


def same_country_neighbour_share(points: np.ndarray, countries: np.ndarray) -> float:
    """Share of regions whose nearest other region (Euclidean) is in the same country.

    This is leave-one-out 1-nearest-neighbour classification of the country:
    a simple way to ask "do these coordinates still separate countries?"
    """
    # Ask for 2 neighbours: the first is the region itself (distance 0).
    finder = NearestNeighbors(n_neighbors=2).fit(points)
    _, neighbours = finder.kneighbors(points)
    return float(np.mean(countries[neighbours[:, 1]] == countries))


def country_accuracy_by_components(scores: np.ndarray, countries: np.ndarray) -> pd.DataFrame:
    """Return the same-country nearest-neighbour share for each k in
    DIMENSIONS_TO_TEST, using only the first k principal components.

    Columns: dimensions, same_country_neighbour_share.
    """
    rows = []
    for k in DIMENSIONS_TO_TEST:
        rows.append({
            "dimensions": k,
            "same_country_neighbour_share": same_country_neighbour_share(scores[:, :k], countries),
        })
    return pd.DataFrame(rows)


def describe_components(
    scores: np.ndarray,
    regions_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (extremes, continent_means) for the first few components.

    extremes: the regions with the highest and lowest score on each component.
    continent_means: the average score of each continent on each component,
    which is usually the quickest way to see what a component "means".
    """
    extremes = []
    for component in range(NUM_COMPONENTS_TO_INTERPRET):
        order = np.argsort(scores[:, component])
        for end, indices in [("high", order[::-1][:NUM_EXTREME_REGIONS]),
                             ("low", order[:NUM_EXTREME_REGIONS])]:
            for rank, index in enumerate(indices, start=1):
                row = regions_table.iloc[index]
                extremes.append({
                    "component": f"PC{component + 1}",
                    "end": end,
                    "rank": rank,
                    "region": row["region"],
                    "region_name": row["region_name"],
                    "country_name": row["country_name"],
                    "score": round(float(scores[index, component]), 2),
                })

    score_columns = [f"PC{k + 1}" for k in range(NUM_COMPONENTS_TO_INTERPRET)]
    with_scores = regions_table.assign(**{
        name: scores[:, k] for k, name in enumerate(score_columns)
    })
    continent_means = (
        with_scores.groupby("continent")[score_columns].mean().round(2)
        .assign(num_regions=with_scores.groupby("continent").size())
        .sort_values("num_regions", ascending=False)
    )
    return pd.DataFrame(extremes), continent_means


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_variance_and_accuracy(explained_variance_ratio: np.ndarray, accuracy: pd.DataFrame,
                               full_share: float, output_path: Path) -> None:
    """Two panels: cumulative variance explained, and same-country neighbour
    share, both against the number of PCA components (log scale)."""
    figure, (variance_axes, accuracy_axes) = plt.subplots(1, 2, figsize=(12, 4.5))

    num_components = np.arange(1, len(explained_variance_ratio) + 1)
    cumulative = np.cumsum(explained_variance_ratio)
    variance_axes.plot(num_components, cumulative * 100, color=PCA_COLOR, linewidth=2)
    for share in [0.5, 0.8, 0.9]:
        k = components_needed(explained_variance_ratio, share)
        # Mark the point on the curve itself: k components explain at least
        # `share`, so the curve is at cumulative[k - 1], not exactly at share.
        reached = cumulative[k - 1] * 100
        variance_axes.plot(k, reached, "o", color=PCA_COLOR, markersize=7)
        variance_axes.annotate(f"{k} PCs explain {reached:.0f}%", (k, reached),
                               xytext=(8, -12), textcoords="offset points", color=TEXT_COLOR)
    variance_axes.set_xscale("log")
    variance_axes.set_ylim(0, 100)
    variance_axes.set_xlabel("number of principal components")
    variance_axes.set_ylabel("variance explained (%)")
    variance_axes.set_title("Variance of log10(SCI) explained")

    accuracy_axes.plot(accuracy["dimensions"], accuracy["same_country_neighbour_share"] * 100,
                       "o-", color=PCA_COLOR, linewidth=2, markersize=6)
    accuracy_axes.axhline(full_share * 100, color="#666666", linestyle="--", linewidth=1)
    accuracy_axes.annotate(f"all {len(explained_variance_ratio):,} dimensions: {full_share:.1%}",
                           (accuracy["dimensions"].min(), full_share * 100),
                           xytext=(0, 6), textcoords="offset points", color="#666666")
    accuracy_axes.set_xscale("log")
    accuracy_axes.set_ylim(0, 105)
    accuracy_axes.set_xlabel("number of principal components")
    accuracy_axes.set_ylabel("regions whose nearest neighbour\nis in the same country (%)")
    accuracy_axes.set_title("How many components separate countries?")

    for axes in (variance_axes, accuracy_axes):
        axes.grid(alpha=0.3)
        axes.spines[["top", "right"]].set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved variance plot to {output_path}")


def plot_scatter_panel(axes, scores: np.ndarray, regions_table: pd.DataFrame,
                       x_component: int, y_component: int,
                       explained_variance_ratio: np.ndarray) -> None:
    """Scatter of regions on two components, coloured by continent, with the
    most extreme countries labelled at their median position."""
    x_values, y_values = scores[:, x_component], scores[:, y_component]

    for continent, color in CONTINENT_COLORS.items():
        in_continent = (regions_table["continent"] == continent).to_numpy()
        if in_continent.any():
            axes.scatter(x_values[in_continent], y_values[in_continent], s=8, alpha=0.6,
                         color=color, linewidths=0, label=f"{continent} ({in_continent.sum():,})")

    # Label the countries whose median position is furthest from the centre,
    # scaled by each axis's spread so neither axis dominates the choice.
    positions = (
        pd.DataFrame({"country_name": regions_table["country_name"], "x": x_values, "y": y_values})
        .groupby("country_name")[["x", "y"]].median()
    )
    spread = positions.std()
    distance = np.hypot(positions["x"] / spread["x"], positions["y"] / spread["y"])
    # Go from the most extreme country inwards, skipping any whose label
    # would land on top of one already placed (distances in plot fractions).
    x_range = x_values.max() - x_values.min()
    y_range = y_values.max() - y_values.min()
    placed = []
    for name in distance.sort_values(ascending=False).index:
        if len(placed) == NUM_COUNTRIES_TO_LABEL:
            break
        x, y = positions.loc[name, "x"], positions.loc[name, "y"]
        too_close = any(abs(x - other_x) / x_range < MIN_LABEL_GAP * 2
                        and abs(y - other_y) / y_range < MIN_LABEL_GAP
                        for other_x, other_y in placed)
        if too_close:
            continue
        placed.append((x, y))
        # A dark dot marks the country's median region; the label sits beside it.
        axes.plot(x, y, "o", color=TEXT_COLOR, markersize=3)
        axes.annotate(name, (x, y), fontsize=8, color=TEXT_COLOR,
                      xytext=(4, 4), textcoords="offset points",
                      bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                            "edgecolor": "none", "alpha": 0.7})

    axes.axhline(0, color="#cccccc", linewidth=0.8, zorder=0)
    axes.axvline(0, color="#cccccc", linewidth=0.8, zorder=0)
    axes.set_xlabel(f"PC{x_component + 1} ({explained_variance_ratio[x_component]:.1%} of variance)")
    axes.set_ylabel(f"PC{y_component + 1} ({explained_variance_ratio[y_component]:.1%} of variance)")
    axes.spines[["top", "right"]].set_visible(False)


def plot_scatter(scores: np.ndarray, regions_table: pd.DataFrame,
                 explained_variance_ratio: np.ndarray, output_path: Path) -> None:
    """Two panels: regions on PC1 vs PC2, and on PC3 vs PC4."""
    figure, (first_axes, second_axes) = plt.subplots(1, 2, figsize=(14, 6.5))
    plot_scatter_panel(first_axes, scores, regions_table, 0, 1, explained_variance_ratio)
    plot_scatter_panel(second_axes, scores, regions_table, 2, 3, explained_variance_ratio)
    first_axes.set_title("Regions on the first two principal components")
    second_axes.set_title("Regions on the third and fourth principal components")
    # One shared legend under both panels, so it never hides any points.
    handles, labels = first_axes.get_legend_handles_labels()
    figure.legend(handles, labels, title="continent (number of regions); "
                  "dark dot = a country's median region",
                  loc="lower center", ncol=len(labels), markerscale=2.5, frameon=False)

    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved PCA scatter plot to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # read_only so this script can never change the database.
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    matrix, regions, countries = load_sci_matrix(connection)
    connection.close()

    # One row per region with its names and continent, in matrix order.
    names = load_region_names(regions)
    country_info = load_country_info()
    regions_table = pd.DataFrame({"region": regions, "country": countries})
    regions_table["region_name"] = [names.get(region, region) for region in regions]
    regions_table = regions_table.merge(country_info, how="left", left_on="country", right_on="iso2")
    regions_table["country_name"] = regions_table["country_name"].fillna(regions_table["country"])
    regions_table["continent"] = regions_table["continent"].fillna("Unknown")
    regions_table = regions_table.drop(columns="iso2")
    country_array = regions_table["country"].to_numpy()

    print("\nRunning PCA ...")
    scores, explained_variance_ratio = run_pca(matrix)
    print("Variance explained by the first components:")
    for k in range(10):
        print(f"  PC{k + 1:<2} {explained_variance_ratio[k]:6.1%}   "
              f"(cumulative {explained_variance_ratio[:k + 1].sum():6.1%})")
    for share in [0.5, 0.8, 0.9, 0.95]:
        print(f"  {share:.0%} of the variance needs {components_needed(explained_variance_ratio, share)} "
              f"of {len(explained_variance_ratio):,} components.")

    # Is PC1 just "how connected is this region to everywhere"? Compare it
    # with each region's average log10(SCI) across all regions.
    average_log_sci = matrix.mean(axis=1)
    pc1_vs_average = np.corrcoef(scores[:, 0], average_log_sci)[0, 1]
    print(f"\nCorrelation of PC1 with a region's average log10(SCI): r = {pc1_vs_average:.2f}")

    extremes, continent_means = describe_components(scores, regions_table)
    print("\nMean score of each continent on PC1-PC5:")
    print(continent_means.to_string())
    print("\nRegions at each end of PC1-PC5:")
    for component, group in extremes.groupby("component", sort=False):
        for end in ["high", "low"]:
            rows = group[group["end"] == end]
            listed = ", ".join(f"{row.region_name} ({row.country_name})" for row in rows.itertuples())
            print(f"  {component} {end:>4}: {listed}")

    print("\nHow many components does it take to tell countries apart?")
    full_share = same_country_neighbour_share(matrix - matrix.mean(axis=0), country_array)
    accuracy = country_accuracy_by_components(scores, country_array)
    print(f"Using all {matrix.shape[1]:,} dimensions, {full_share:.1%} of regions have "
          f"a same-country nearest neighbour.")
    print(accuracy.round(3).to_string(index=False))

    plot_variance_and_accuracy(explained_variance_ratio, accuracy, full_share,
                               RESULTS_DIR / "pca_variance_and_country_accuracy.png")
    plot_scatter(scores, regions_table, explained_variance_ratio, RESULTS_DIR / "pca_scatter.png")

    variance_table = pd.DataFrame({
        "component": np.arange(1, len(explained_variance_ratio) + 1),
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_explained_variance": np.cumsum(explained_variance_ratio),
    })
    variance_table.to_csv(RESULTS_DIR / "pca_explained_variance.csv", index=False)

    score_table = regions_table.assign(**{
        f"PC{k + 1}": scores[:, k].round(4) for k in range(NUM_SCORES_TO_SAVE)
    })
    score_table.to_csv(RESULTS_DIR / "pca_region_scores.csv", index=False)
    extremes.to_csv(RESULTS_DIR / "pca_component_extremes.csv", index=False)
    continent_means.to_csv(RESULTS_DIR / "pca_continent_means.csv")
    accuracy.to_csv(RESULTS_DIR / "pca_country_accuracy.csv", index=False)
    print(f"Saved PCA tables to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
