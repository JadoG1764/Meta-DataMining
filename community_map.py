"""
What this script does
---------------------
Draws the communities found by `community_detection.py` on a world map, so
you can see where they follow national borders and where they cross them.

1. Reads results/region_communities.csv (run `community_detection.py` first).
2. Downloads the GADM 4.1 level-1 boundaries for every country in the data,
   one small file per country, into data/gadm41_level1/. Files that are
   already there are not downloaded again. The SCI region ids (e.g.
   "USA.44_1") are GADM 4.1 GID_1 codes, so they join directly.
3. Colors every region by its community and saves:
   - a world map
   - a zoom on Europe, where many of the cross-border communities are
   Each community is also labeled with its number on the map, so the map
   can still be read where two communities have similar colors. A community
   split into separate areas (e.g. Canada and South Asia) gets its number on
   each big area, so you can see they are one community.


Outputs
-------
- results/community_map_world.png             : world map of the communities
- results/community_map_europe.png            : the same map zoomed on Europe
- results/region_communities_with_names.csv   : region_communities.csv plus each
                                                region's name from GADM

Light gray areas with a black outline are countries with no SCI data,
e.g. China and Iran, where Facebook is not widely used. Their outlines come
from Natural Earth (public domain, https://www.naturalearthdata.com), one
file downloaded into data/natural_earth/. Regions missing from the SCI data
inside countries that have it (e.g. Crimea, parts of the Central African
Republic) are gray too, without an outline. Kashmir is also gray: GADM files
its regions under separate "disputed area" codes, so the 3 SCI regions there
(2 in Pakistan, 1 in India) have no matching shape.

GADM data is free for academic, non-commercial use and may not be
redistributed (https://gadm.org/license.html), which is one more reason
data/ is gitignored.
"""

import urllib.error
import urllib.request
from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script works without a display
# (e.g. over SSH or when run from a terminal). It only saves image files.
matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycountry
import shapely
from matplotlib.patches import Patch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


PROJECT_DIR = Path(__file__).parent
RESULTS_DIR = PROJECT_DIR / "results"
BOUNDARIES_DIR = PROJECT_DIR / "data" / "gadm41_level1"

COMMUNITIES_PATH = RESULTS_DIR / "region_communities.csv"
COMMUNITY_SUMMARY_PATH = RESULTS_DIR / "community_summary.csv"

# One zipped GeoJSON of level-1 regions per country, named by ISO3 code.
GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_{iso3}_1.json.zip"

# Natural Earth country outlines (1:50 million scale), used to draw the
# countries that have no SCI data.
NATURAL_EARTH_URL = (
    "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"
)
NATURAL_EARTH_PATH = PROJECT_DIR / "data" / "natural_earth" / "ne_50m_admin_0_countries.zip"

# Countries left out of the no-data layer: Antarctica would be a huge gray
# band along the bottom of the world map.
NO_DATA_EXCLUDED = {"ATA"}

# India and Pakistan have SCI data, but GADM leaves Kashmir out of both, so
# their Natural Earth outlines (which include Kashmir) are drawn as gray fill
# underneath the data. That fills the hole in Kashmir without drawing a
# second set of borders.
FILL_GAPS_IN = {"IND", "PAK"}

NO_DATA_COLOR = "#e6e6e6"

# Country outlines are simplified to this tolerance (in degrees, ~2 km).
# Full-detail GADM coastlines are far finer than a world map can show and
# make plotting very slow.
SIMPLIFY_TOLERANCE_DEGREES = 0.02

# Equal Earth projection: keeps areas in proportion, so large northern
# countries are not blown up like they are on a flat lat/lon map.
MAP_PROJECTION = "EPSG:8857"

# Europe zoom window, in longitude/latitude.
EUROPE_BOUNDS = {"min_lon": -25, "max_lon": 45, "min_lat": 34, "max_lat": 72}

# How communities are numbered on each map. A community can cover several
# separate areas (e.g. Australia's west and Bhutan), and every area big
# enough gets its own number, so you can see which areas belong together.
# - min_regions:   communities with fewer regions get no number at all
#                  (mostly small islands, where a label would cover everything)
# - min_area_km2:  separate areas smaller than this get no number of their own
#                  (each community's largest area is always numbered)
# - merge_gap_km:  areas closer than this count as one (so a thin gap left by
#                  simplifying, or a narrow strait, doesn't add a label)
# - min_spacing_km: two numbers of the same community are never closer than
#                  this, so a cluster of islands gets one number, not ten
WORLD_LABELS = {"min_regions": 20, "min_area_km2": 250_000,
                "merge_gap_km": 30, "min_spacing_km": 1_500}
EUROPE_LABELS = {"min_regions": 1, "min_area_km2": 10_000,
                 "merge_gap_km": 5, "min_spacing_km": 300}

# Country names that are clearer (or only available) written by hand; see
# country_name. Everything else comes from pycountry.
SHORT_COUNTRY_NAMES = {
    "AE": "UAE",
    "BA": "Bosnia & Herzegovina",
    "BN": "Brunei",
    "CD": "DR Congo",
    "FM": "Micronesia",
    "RU": "Russia",
    "ST": "São Tomé & Príncipe",
    "TT": "Trinidad & Tobago",
    "VC": "St Vincent & Grenadines",
    "VN": "Vietnam",
    "XK": "Kosovo",
}

# A fixed list of distinct colors, given out in community order (community
# 1 gets the first color, and so on). 27 communities is more than any palette
# can keep fully distinct, which is why each community is also numbered on
# the map and listed in the legend.
COMMUNITY_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
    "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d",
    "#9edae5", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#fd8d3c",
]


def download_boundaries(iso3_codes: list[str]) -> None:
    """Download GADM level-1 boundaries for each country, skipping any file
    that is already in BOUNDARIES_DIR."""
    BOUNDARIES_DIR.mkdir(parents=True, exist_ok=True)
    missing = [code for code in iso3_codes if not boundary_path(code).exists()]
    if not missing:
        print(f"All {len(iso3_codes)} boundary files already downloaded.")
        return

    print(f"Downloading GADM boundaries for {len(missing)} countries "
          f"into {BOUNDARIES_DIR} ...")
    for number, code in enumerate(missing, start=1):
        url = GADM_URL.format(iso3=code)
        try:
            # Write to a temporary name first, so an interrupted download
            # doesn't leave a broken file that would be skipped next time.
            temporary_path = boundary_path(code).with_suffix(".part")
            urllib.request.urlretrieve(url, temporary_path)
            temporary_path.replace(boundary_path(code))
        except urllib.error.URLError as error:
            print(f"  could not download {code}: {error}")
        if number % 25 == 0:
            print(f"  {number}/{len(missing)} done")


def boundary_path(iso3: str) -> Path:
    """Where the boundary file for one country is stored."""
    return BOUNDARIES_DIR / f"gadm41_{iso3}_1.json.zip"


def load_boundaries(iso3_codes: list[str]) -> gpd.GeoDataFrame:
    """Read and simplify the level-1 boundaries of the given countries.

    Returns one row per GADM region with its id (GID_1), name, and shape.
    """
    countries = []
    for code in iso3_codes:
        path = boundary_path(code)
        if not path.exists():
            continue  # download failed; reported in download_boundaries
        shapes = gpd.read_file(f"zip://{path.as_posix()}", columns=["GID_1", "NAME_1"])
        shapes["geometry"] = simplify_regions(shapes.geometry)
        countries.append(shapes)

    boundaries = pd.concat(countries, ignore_index=True)
    return gpd.GeoDataFrame(boundaries, geometry="geometry", crs=countries[0].crs)


def load_no_data_countries(iso3_with_data: set[str]) -> gpd.GeoDataFrame:
    """Outlines of the countries that have no SCI data, from Natural Earth.

    Downloads the Natural Earth file the first time. A country counts as
    having data if any of its Natural Earth codes is one of the GADM codes
    in the SCI data (Natural Earth and GADM use different codes for a few
    places, e.g. South Sudan is "SDS" or "SSD"). Places that slip through,
    like Kosovo or Northern Cyprus, do no harm: this layer is drawn first,
    so the regions with data cover it.

    Returns columns NAME, geometry, and fill_only (True for the FILL_GAPS_IN
    countries, which are drawn as gray fill without an outline).
    """
    if not NATURAL_EARTH_PATH.exists():
        print(f"Downloading Natural Earth country outlines into {NATURAL_EARTH_PATH.parent} ...")
        NATURAL_EARTH_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = NATURAL_EARTH_PATH.with_suffix(".part")
        urllib.request.urlretrieve(NATURAL_EARTH_URL, temporary_path)
        temporary_path.replace(NATURAL_EARTH_PATH)

    countries = gpd.read_file(
        f"zip://{NATURAL_EARTH_PATH.as_posix()}",
        columns=["NAME", "ADM0_A3", "ISO_A3", "ISO_A3_EH"],
    )
    codes = countries[["ADM0_A3", "ISO_A3", "ISO_A3_EH"]]
    has_data = codes.isin(iso3_with_data).any(axis=1)
    excluded = codes.isin(NO_DATA_EXCLUDED).any(axis=1)
    fill_only = codes.isin(FILL_GAPS_IN).any(axis=1)

    no_data = countries[(~has_data & ~excluded) | fill_only].copy()
    no_data["fill_only"] = fill_only[no_data.index]
    no_data["geometry"] = no_data.geometry.make_valid()
    print(f"{int((~no_data['fill_only']).sum())} countries have no SCI data "
          "and are drawn in gray.")
    return no_data[["NAME", "fill_only", "geometry"]]


def regions_without_data(boundaries: gpd.GeoDataFrame, regions_with_data) -> gpd.GeoDataFrame:
    """GADM regions in countries that HAVE SCI data, but that are not in the
    SCI data themselves (about 230, e.g. parts of the Central African
    Republic, Crimea and eastern Ukraine, small islands).

    Returned in the same form as load_no_data_countries, with fill_only=True:
    they are drawn gray without an outline, since the country borders drawn
    from the regions with data already surround most of them.
    """
    missing = boundaries[~boundaries["GID_1"].isin(regions_with_data)]
    print(f"{len(missing)} GADM regions in countries with data have no SCI data "
          "of their own and are drawn in gray.")
    return gpd.GeoDataFrame(
        {"NAME": missing["NAME_1"], "fill_only": True, "geometry": missing.geometry},
        crs=boundaries.crs,
    )


def simplify_regions(shapes: gpd.GeoSeries) -> gpd.GeoSeries:
    """Simplify one country's regions without opening gaps between them.

    Simplifying each region on its own moves a shared border differently on
    its two sides, which leaves thin slivers between neighbors (they show
    up as broken lines when regions are merged into countries).
    simplify_coverage treats the regions as one connected patchwork and
    simplifies every shared border once, so neighbors still fit together.

    If a country's shapes overlap slightly (not a clean patchwork),
    simplify_coverage can fail; fall back to simplifying each region alone.
    make_valid then repairs any shape that simplifying made self-touching
    ("invalid"), which would otherwise break merging shapes later.
    """
    try:
        simplified = shapes.simplify_coverage(SIMPLIFY_TOLERANCE_DEGREES)
    except Exception:  # GEOS raises different error types for bad coverages
        simplified = shapes.simplify(SIMPLIFY_TOLERANCE_DEGREES, preserve_topology=True)
    return simplified.make_valid()


def iso3_of_region(region: str) -> str:
    """The ISO3 country code at the start of a GADM region id.

    Most ids look like "USA.44_1", but Ghana's are written "GHA2_2" with no
    dot, so take the first three characters instead of splitting on ".".
    """
    return region[:3]


def community_color(community: int) -> str:
    """Color of a community (community 1 gets the first color in the list)."""
    return COMMUNITY_COLORS[(community - 1) % len(COMMUNITY_COLORS)]


def label_points(shape, min_area_km2: float, merge_gap_km: float,
                 min_spacing_km: float) -> list:
    """Where to write a community's number: one point per separate area.

    `shape` is the whole community, in MAP_PROJECTION (units are meters).
    1. Group the community's pieces of land into separate areas: pieces
       less than about merge_gap_km apart count as one area (so a narrow
       strait or a thin gap left by simplifying doesn't add a label).
    2. Keep the area with the most land, plus every other area with at
       least min_area_km2 of land.
    3. Going from most to least land, drop an area if its label would sit
       within min_spacing_km of a label already placed.
    Each label goes inside the biggest piece of land in its area, so it
    never lands in the sea.
    """
    merge_gap_m = merge_gap_km * 1_000
    pieces = shapely.get_parts(shape)
    piece_points = shapely.point_on_surface(pieces)  # always inside the piece

    # Grow every piece by half the merge gap, so pieces that nearly touch
    # overlap. Each piece is grown on its own and roughly simplified first:
    # growing a community as one shape means merging thousands of islands
    # (e.g. Indonesia), which takes minutes. The grown shapes are only used
    # to decide which pieces belong together, so they can be approximate.
    grown = shapely.buffer(
        shapely.simplify(pieces, merge_gap_m / 4), merge_gap_m / 2, quad_segs=2
    )

    # Pieces whose grown shapes overlap are in the same area. Treat each
    # overlap as a link between two pieces; an area is then a group of
    # linked pieces (a "connected component").
    first, second = shapely.STRtree(grown).query(grown, predicate="intersects")
    links = coo_matrix((np.ones(len(first)), (first, second)),
                       shape=(len(pieces), len(pieces)))
    _, area_of_piece = connected_components(links, directed=False)

    # For each area: its total land, and the biggest piece (holds the label).
    land_by_area = {}
    for piece_index, area_index in enumerate(area_of_piece):
        piece = pieces[piece_index]
        total, biggest = land_by_area.get(area_index, (0.0, None))
        if biggest is None or piece.area > pieces[biggest].area:
            biggest = piece_index
        land_by_area[area_index] = (total + piece.area, biggest)

    ranked = sorted(land_by_area.values(), key=lambda entry: entry[0], reverse=True)
    points = []
    for rank, (land_area, biggest) in enumerate(ranked):
        if rank > 0 and land_area < min_area_km2 * 1_000_000:
            continue
        point = piece_points[biggest]
        if all(point.distance(placed) >= min_spacing_km * 1_000 for placed in points):
            points.append(point)
    return points


def label_communities(axes, regions_map: gpd.GeoDataFrame, settings: dict) -> None:
    """Write each community's number on the map (see WORLD_LABELS for the
    settings). A community split into separate areas gets a number on each
    big one, so it is easy to tell they belong to the same community."""
    region_counts = regions_map["community"].value_counts()
    merged = regions_map.dissolve(by="community")
    for community, shape in merged.geometry.items():
        if region_counts[community] < settings["min_regions"]:
            continue
        for point in label_points(shape, settings["min_area_km2"],
                                  settings["merge_gap_km"], settings["min_spacing_km"]):
            axes.annotate(
                str(community), (point.x, point.y), ha="center", va="center",
                fontsize=7, fontweight="bold", color="black",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.8},
            )


def community_legend(axes, summary: pd.DataFrame, columns: int) -> None:
    """Legend below the map: one entry per community with its top countries."""
    handles = [
        Patch(facecolor=community_color(row.community), edgecolor="none",
              label=f"{row.community}: {shorten_country_list(row.top_countries)}")
        for row in summary.itertuples(index=False)
    ]
    handles.append(Patch(facecolor=NO_DATA_COLOR, edgecolor="black", linewidth=0.5,
                         label="no SCI data"))
    axes.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                ncol=columns, fontsize=6.5, frameon=False, handlelength=1.2,
                columnspacing=1.0)


def shorten_country_list(top_countries: str, keep: int = 3) -> str:
    """Turn "PH 13%, TH 13%, VN 10%, JP 8%" into "Philippines 13%, Thailand
    13%, Vietnam 10%": keep only the first few entries (so legend labels stay
    short) and write each country's full name instead of its code."""
    entries = []
    for entry in top_countries.split(", ")[:keep]:
        code, share = entry.split(" ")
        entries.append(f"{country_name(code)} {share}")
    return ", ".join(entries)


def country_name(iso2: str) -> str:
    """Full English name of a country from its 2-letter code (e.g. "PH" ->
    "Philippines"), as used in the SCI data.

    Names come from pycountry (the ISO 3166 list), using its everyday
    "common name" where it has one (e.g. "Bolivia" rather than "Bolivia,
    Plurinational State of"). A few long official names are shortened by
    hand in SHORT_COUNTRY_NAMES, which also covers Kosovo ("XK"), a code
    that isn't in the ISO list.
    """
    if iso2 in SHORT_COUNTRY_NAMES:
        return SHORT_COUNTRY_NAMES[iso2]
    country = pycountry.countries.get(alpha_2=iso2)
    if country is None:
        return iso2  # unknown code: show it as-is rather than fail
    return getattr(country, "common_name", None) or country.name


def draw_map(
    regions_map: gpd.GeoDataFrame,
    no_data_map: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    title: str,
    output_path: Path,
    bounds: dict | None = None,
    label_settings: dict = WORLD_LABELS,
) -> None:
    """Draw the regions colored by community and save it as a PNG.

    no_data_map holds the countries without SCI data (from
    load_no_data_countries); they are drawn first, underneath the regions.

    bounds (optional) zooms the map to a longitude/latitude window. Only
    communities that appear in the window are labeled and listed.
    """
    if bounds is not None:
        lon = slice(bounds["min_lon"], bounds["max_lon"])
        lat = slice(bounds["min_lat"], bounds["max_lat"])
        regions_map = regions_map.cx[lon, lat]
        no_data_map = no_data_map.cx[lon, lat]
        summary = summary[summary["community"].isin(regions_map["community"])]

    # Project after cropping, so the zoom window can be given in degrees.
    # Projecting can also bend a few shapes into invalid ones; repair them.
    projected = regions_map.to_crs(MAP_PROJECTION)
    projected["geometry"] = projected.geometry.make_valid()

    figure, axes = plt.subplots(figsize=(14, 9.5))

    # Countries without data: light gray land with a black outline, so they
    # read as land, not sea. Gap fills (Kashmir) get no outline, because the
    # data regions drawn on top already show those countries' borders.
    no_data_projected = no_data_map.to_crs(MAP_PROJECTION)
    no_data_projected.plot(ax=axes, color=NO_DATA_COLOR, edgecolor="none")
    no_data_projected[~no_data_projected["fill_only"]].boundary.plot(
        ax=axes, color="black", linewidth=0.3
    )

    projected.plot(
        ax=axes,
        color=projected["community"].map(community_color),
        edgecolor="white",
        linewidth=0.1,
    )
    # Draw country borders on top, a little thicker, so you can see where a
    # community spans several countries.
    projected.dissolve(by="country").boundary.plot(ax=axes, color="black", linewidth=0.3)

    if bounds is not None:
        # Clip to the window (the cropped regions can stick out of it).
        window = gpd.GeoSeries.from_xy(
            [bounds["min_lon"], bounds["max_lon"]], [bounds["min_lat"], bounds["max_lat"]],
            crs="EPSG:4326",
        ).to_crs(MAP_PROJECTION)
        axes.set_xlim(window.x.min(), window.x.max())
        axes.set_ylim(window.y.min(), window.y.max())

    label_communities(axes, projected, label_settings)
    community_legend(axes, summary, columns=3)
    axes.set_title(title)
    axes.set_axis_off()

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved map to {output_path}")


def main() -> None:
    if not COMMUNITIES_PATH.exists():
        raise SystemExit(f"{COMMUNITIES_PATH} not found. Run community_detection.py first.")

    # keep_default_na=False: otherwise pandas reads Namibia's country code
    # "NA" as a missing value.
    region_communities = pd.read_csv(COMMUNITIES_PATH, keep_default_na=False)
    # The SCI data has one region whose id is just "?" (in Ukraine). It has
    # no shape, so drop ids that don't start with a 3-letter country code.
    region_communities = region_communities[
        region_communities["region"].str[:3].str.isalpha()
    ]
    summary = pd.read_csv(COMMUNITY_SUMMARY_PATH, keep_default_na=False)
    iso3_codes = sorted(region_communities["region"].map(iso3_of_region).unique())

    download_boundaries(iso3_codes)
    print("Reading and simplifying boundaries ...")
    boundaries = load_boundaries(iso3_codes)

    # Everything drawn gray: whole countries without data, plus the regions
    # without data inside countries that have it.
    no_data_map = pd.concat(
        [load_no_data_countries(set(iso3_codes)),
         regions_without_data(boundaries, region_communities["region"])],
        ignore_index=True,
    )

    # Join the communities onto the shapes by region id.
    regions_map = boundaries.merge(region_communities, left_on="GID_1", right_on="region")
    num_unmatched = len(region_communities) - len(regions_map)
    print(f"Matched {len(regions_map):,} of {len(region_communities):,} regions to a shape"
          + (f" ({num_unmatched} have no shape and are left off the map)."
             if num_unmatched else "."))

    draw_map(
        regions_map, no_data_map, summary,
        "Social Connectedness Index communities (Louvain, resolution 1)\n"
        "numbers = community, black lines = country borders, gray = no data",
        RESULTS_DIR / "community_map_world.png",
    )
    draw_map(
        regions_map, no_data_map, summary,
        "Social Connectedness Index communities in Europe (Louvain, resolution 1)",
        RESULTS_DIR / "community_map_europe.png",
        bounds=EUROPE_BOUNDS,
        label_settings=EUROPE_LABELS,
    )

    named = region_communities.merge(
        boundaries[["GID_1", "NAME_1"]].rename(columns={"GID_1": "region", "NAME_1": "region_name"}),
        on="region", how="left",
    )
    named.to_csv(RESULTS_DIR / "region_communities_with_names.csv", index=False)
    print(f"Saved region names to {RESULTS_DIR / 'region_communities_with_names.csv'}")


if __name__ == "__main__":
    main()
