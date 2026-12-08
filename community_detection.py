"""
What this script does
---------------------
1. Loads the full region graph (3,168 GADM level-1 regions, ~5 million
   edges weighted by scaled SCI) with `sci_graph.load_region_graph`.
2. Finds communities of regions with the Louvain method: groups of regions
   that are much more connected to each other than to the rest of the world.
3. Asks the project's main question at the community level: do the social
   communities follow national borders? Each community split is compared
   with the country labels using two standard scores:
   - NMI (normalized mutual information): 1 = communities are exactly the
     countries, 0 = knowing a region's community tells you nothing about
     its country.
   - ARI (adjusted Rand index): the share of region pairs that both
     labelings put together/apart, corrected for chance. 1 = identical,
     about 0 = no better than random.
4. Repeats the detection at several Louvain "resolutions". A low resolution
   favors a few big communities and a high one favors many small ones, so
   the sweep shows the scale at which borders start to appear.
5. For the main run (resolution 1.0), lists the communities that cross
   borders and the countries that are split across several communities.


Why raw scaled SCI is used as the edge weight
---------------------------------------------
Louvain maximizes modularity: the weight inside communities minus the weight
expected if each region's connections were spread at random. That already
corrects for regions that are well connected to everyone, so the raw scaled
SCI (relative probability of a friendship) can be used as-is.


Outputs (all in the `results/` folder)
--------------------------------------
- region_communities.csv          : the community of every region (resolution 1.0)
- community_summary.csv           : size and country makeup of each community
- country_community_splits.csv    : how many communities each country is split into
- community_resolution_sweep.csv  : scores for every resolution tried
- community_resolution_sweep.png  : NMI/ARI and number of communities vs. resolution
- community_composition.png       : the largest communities and their top countries

Running time: about 1-2 minutes per resolution, plus ~15 s to load the
graph (needs ~2 GB of RAM).
"""

import time
from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script works without a display
# (e.g. over SSH or when run from a terminal). It only saves image files.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from sci_graph import load_region_graph


PROJECT_DIR = Path(__file__).parent
RESULTS_DIR = PROJECT_DIR / "results"

# Louvain resolutions to try. 1.0 is the standard modularity and is the
# "main" run that the detailed outputs describe.
RESOLUTIONS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MAIN_RESOLUTION = 1.0

# Louvain visits regions in a random order, so fix the seed to make every
# run of this script give the same communities.
RANDOM_SEED = 0

# A community "crosses a border" if a second country holds at least this
# share of its regions (so one stray region doesn't count).
CROSS_BORDER_MIN_SHARE = 0.10

# How many communities to show in the composition plot.
NUM_COMMUNITIES_TO_PLOT = 15

BAR_COLOR = "tab:blue"


def detect_communities(graph: nx.Graph, resolution: float) -> dict[str, int]:
    """Run Louvain and return {region: community id}.

    Community ids are numbered by size, so community 1 is the largest. This
    makes the ids stable and readable across outputs (the raw Louvain output
    is an unordered list of sets).
    """
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=RANDOM_SEED
    )
    communities = sorted(communities, key=len, reverse=True)

    community_of_region = {}
    for community_id, regions in enumerate(communities, start=1):
        for region in regions:
            community_of_region[region] = community_id
    return community_of_region


def edge_arrays(graph: nx.Graph, regions: list[str]) -> dict[str, np.ndarray]:
    """Return the graph's edges as numpy arrays, for fast pair-level scores.

    Each edge becomes a position in three arrays: the index (in `regions`)
    of each end, and the edge weight. Building these once lets every
    resolution be scored with array operations instead of looping over
    5 million edges in Python each time.
    """
    index_of_region = {region: index for index, region in enumerate(regions)}
    num_edges = graph.number_of_edges()

    end_a = np.empty(num_edges, dtype=np.int32)
    end_b = np.empty(num_edges, dtype=np.int32)
    weight = np.empty(num_edges, dtype=np.float64)
    for position, (region_a, region_b, edge_weight) in enumerate(graph.edges(data="weight")):
        end_a[position] = index_of_region[region_a]
        end_b[position] = index_of_region[region_b]
        weight[position] = edge_weight

    return {"end_a": end_a, "end_b": end_b, "weight": weight}


def score_communities(
    graph: nx.Graph,
    community_of_region: dict[str, int],
    regions: list[str],
    countries: np.ndarray,
    edges: dict[str, np.ndarray],
    resolution: float,
) -> dict:
    """Compare one community split with the country borders.

    Returns one row of the resolution sweep:
    - num_communities, modularity (how good the split is as communities)
    - nmi_vs_country, ari_vs_country (how closely it matches the countries)
    - share_sci_within_communities: the share of all SCI weight that stays
      inside a community
    - share_domestic_pairs_together: of the pairs of regions in the SAME
      country, the share placed in the same community (1 = no country is
      split)
    - share_international_pairs_together: of the pairs in DIFFERENT
      countries, the share placed in the same community (0 = every
      community stays inside one country)
    """
    communities = np.array([community_of_region[region] for region in regions])

    # Modularity needs the communities as a list of sets of regions.
    regions_by_community = pd.Series(regions).groupby(communities).apply(set).tolist()
    modularity = nx.community.modularity(
        graph, regions_by_community, weight="weight", resolution=resolution
    )

    same_community = communities[edges["end_a"]] == communities[edges["end_b"]]
    same_country = countries[edges["end_a"]] == countries[edges["end_b"]]

    return {
        "resolution": resolution,
        "num_communities": len(regions_by_community),
        "modularity": modularity,
        "nmi_vs_country": normalized_mutual_info_score(countries, communities),
        "ari_vs_country": adjusted_rand_score(countries, communities),
        "share_sci_within_communities":
            edges["weight"][same_community].sum() / edges["weight"].sum(),
        "share_domestic_pairs_together": same_community[same_country].mean(),
        "share_international_pairs_together": same_community[~same_country].mean(),
    }


def summarize_communities(region_communities: pd.DataFrame) -> pd.DataFrame:
    """One row per community: its size and which countries it is made of.

    - top_countries: the up-to-5 countries with the most regions in the
      community, with their share of its regions, e.g. "SE 33%, NO 31%".
    - top_country_share: share of the community's regions in its largest
      country (1.0 = the community is entirely inside one country).
    - crosses_border: True if a second country holds at least
      CROSS_BORDER_MIN_SHARE of the community's regions.
    """
    rows = []
    for community_id, members in region_communities.groupby("community"):
        country_shares = members["country"].value_counts(normalize=True)
        second_share = country_shares.iloc[1] if len(country_shares) > 1 else 0.0
        rows.append({
            "community": community_id,
            "num_regions": len(members),
            "num_countries": len(country_shares),
            "top_country_share": country_shares.iloc[0],
            "crosses_border": second_share >= CROSS_BORDER_MIN_SHARE,
            "top_countries": ", ".join(
                f"{country} {share:.0%}" for country, share in country_shares.head(5).items()
            ),
        })
    return pd.DataFrame(rows).sort_values("community").reset_index(drop=True)


def summarize_country_splits(region_communities: pd.DataFrame) -> pd.DataFrame:
    """One row per country: how many communities its regions fall into.

    - num_communities: 1 means the whole country is in one community.
    - largest_community_share: share of the country's regions that are in
      its most common community.
    - largest_community: that community's id.
    """
    rows = []
    for country, members in region_communities.groupby("country"):
        community_shares = members["community"].value_counts(normalize=True)
        rows.append({
            "country": country,
            "num_regions": len(members),
            "num_communities": len(community_shares),
            "largest_community_share": community_shares.iloc[0],
            "largest_community": community_shares.index[0],
        })
    splits = pd.DataFrame(rows)
    return splits.sort_values(
        ["num_communities", "num_regions"], ascending=False
    ).reset_index(drop=True)


def plot_resolution_sweep(sweep: pd.DataFrame, output_path: Path) -> None:
    """Two side-by-side panels sharing the resolution axis.

    The scores (0 to 1) and the number of communities have very different
    scales, so they get separate panels instead of two y-axes on one plot.
    """
    figure, (score_axes, count_axes) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

    score_axes.plot(sweep["resolution"], sweep["nmi_vs_country"], marker="o",
                    linewidth=2, color="tab:blue", label="NMI")
    score_axes.plot(sweep["resolution"], sweep["ari_vs_country"], marker="s",
                    linewidth=2, color="tab:orange", label="ARI")
    score_axes.set_ylim(0, 1)
    score_axes.set_ylabel("agreement with country borders (1 = identical)")
    score_axes.set_title("How closely communities match countries")
    score_axes.legend(loc="upper left")

    count_axes.plot(sweep["resolution"], sweep["num_communities"], marker="o",
                    linewidth=2, color="tab:gray")
    # Reference line: the number of countries in the data.
    num_countries = sweep.attrs["num_countries"]
    count_axes.axhline(num_countries, color="black", linestyle="--", linewidth=1)
    count_axes.text(sweep["resolution"].min(), num_countries,
                    f" {num_countries} countries", va="bottom")
    count_axes.set_ylabel("number of communities")
    count_axes.set_title("Number of communities found")

    for axes in (score_axes, count_axes):
        # Resolutions double each step, so a log axis spaces them evenly.
        axes.set_xscale("log", base=2)
        axes.set_xticks(sweep["resolution"], [f"{value:g}" for value in sweep["resolution"]])
        axes.set_xlabel("Louvain resolution (higher = smaller communities)")
        axes.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved resolution sweep plot to {output_path}")


def plot_community_composition(summary: pd.DataFrame, output_path: Path) -> None:
    """Horizontal bars: the largest communities by number of regions,
    labeled with the countries they are made of."""
    largest = summary.head(NUM_COMMUNITIES_TO_PLOT).iloc[::-1]  # largest on top

    figure, axes = plt.subplots(figsize=(11, 0.45 * len(largest) + 1.5))
    axes.barh(
        [f"community {community}" for community in largest["community"]],
        largest["num_regions"],
        color=BAR_COLOR,
        height=0.7,
    )

    # Write each community's country makeup just past the end of its bar.
    for position, row in enumerate(largest.itertuples(index=False)):
        axes.text(row.num_regions, position, f"  {row.top_countries}",
                  va="center", fontsize=8)

    # Leave room on the right for the text labels.
    axes.set_xlim(0, largest["num_regions"].max() * 1.8)
    axes.set_xlabel("number of regions in the community")
    axes.set_title(
        f"The {len(largest)} largest SCI communities (Louvain, resolution {MAIN_RESOLUTION:g})\n"
        "label = top countries and their share of the community's regions"
    )
    axes.grid(axis="x", alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved community composition plot to {output_path}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading the region graph (~15 s, ~2 GB of RAM) ...")
    graph = load_region_graph()
    regions = list(graph.nodes)
    countries = np.array([graph.nodes[region]["country"] for region in regions])
    edges = edge_arrays(graph, regions)
    num_countries = len(set(countries))
    print(f"Loaded {len(regions):,} regions in {num_countries} countries, "
          f"{graph.number_of_edges():,} edges.\n")

    # Run Louvain at every resolution and score each split against borders.
    sweep_rows = []
    main_communities = None
    for resolution in RESOLUTIONS:
        start = time.time()
        community_of_region = detect_communities(graph, resolution)
        scores = score_communities(graph, community_of_region, regions, countries,
                                   edges, resolution)
        sweep_rows.append(scores)
        print(f"resolution {resolution:>5g}: {scores['num_communities']:>4} communities, "
              f"NMI = {scores['nmi_vs_country']:.3f}, ARI = {scores['ari_vs_country']:.3f}  "
              f"({time.time() - start:.0f} s)")
        if resolution == MAIN_RESOLUTION:
            main_communities = community_of_region

    sweep = pd.DataFrame(sweep_rows)
    sweep.attrs["num_countries"] = num_countries  # used by the plot's reference line
    print("\nResolution sweep:")
    print(sweep.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    # Detailed look at the main run.
    region_communities = pd.DataFrame({
        "region": regions,
        "country": countries,
        "community": [main_communities[region] for region in regions],
    })
    community_summary = summarize_communities(region_communities)
    country_splits = summarize_country_splits(region_communities)

    main_scores = sweep.set_index("resolution").loc[MAIN_RESOLUTION]
    print(f"\nAt resolution {MAIN_RESOLUTION:g}:")
    print(f"  {main_scores['share_sci_within_communities']:.1%} of all SCI weight "
          "stays inside a community.")
    print(f"  {main_scores['share_domestic_pairs_together']:.1%} of same-country region "
          "pairs are in the same community.")
    print(f"  {main_scores['share_international_pairs_together']:.1%} of different-country "
          "region pairs are in the same community.")

    cross_border = community_summary[community_summary["crosses_border"]]
    print(f"\n{len(cross_border)} of {len(community_summary)} communities cross a border "
          f"(a second country holds >= {CROSS_BORDER_MIN_SHARE:.0%} of the regions):")
    print(cross_border[["community", "num_regions", "num_countries", "top_countries"]]
          .to_string(index=False))

    split_countries = country_splits[country_splits["num_communities"] > 1]
    print(f"\n{len(split_countries)} of {len(country_splits)} countries are split across "
          "more than one community. Most split:")
    print(split_countries.head(15).to_string(
        index=False, float_format=lambda value: f"{value:.2f}"))
    print()

    plot_resolution_sweep(sweep, RESULTS_DIR / "community_resolution_sweep.png")
    plot_community_composition(community_summary, RESULTS_DIR / "community_composition.png")

    region_communities.to_csv(RESULTS_DIR / "region_communities.csv", index=False)
    community_summary.to_csv(RESULTS_DIR / "community_summary.csv", index=False)
    country_splits.to_csv(RESULTS_DIR / "country_community_splits.csv", index=False)
    sweep.to_csv(RESULTS_DIR / "community_resolution_sweep.csv", index=False)
    print(f"Saved community tables to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
