# Meta-DataMining

Data Mining Final Project repo
This repo will datamine from the [Meta Social Connectedness Index (SCI)](https://ai.meta.com/ai-for-good/datasets/social-connectedness-index/) dataset.

We want to mine for patterns in how strongly geographic areas are socially connected to each other.
In particular, how much stronger connections are between regions of the same country (domestic) than between regions of different countries (international), using correlation analysis and graph-based mining.
The SCI data is stored as a weighted graph, with countries as nodes and SCI strength as edge weights, so it can be used for clustering and community detection.

## Database setup

The database is built locally at `data/meta.duckdb` from the Meta CSV files. The `data/` folder is gitignored, so each person builds their own copy.

1. Create a Python 3.14 virtual environment and install dependencies:
   ```
   py -3.14 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Download the data from the [Social Connectedness Index page](https://ai.meta.com/ai-for-good/datasets/social-connectedness-index/) and put this file in a `data` folder in the project:
   - `data/gadm1.csv`: the GADM level-1 file
3. Build the database:
   ```
   python load_data.py --local
   ```

## Using the database

```python
import duckdb

con = duckdb.connect("data/meta.duckdb")
con.sql("SELECT * FROM sci_gadm1 LIMIT 10").show()
```

Tables:
- `sci_gadm1`: Social Connectedness Index between GADM level-1 regions
- `sci_country_nodes`: one row per country (graph node), with `num_regions` and `domestic_sci` (average SCI between regions of that country)
- `sci_country_edges`: one row per pair of countries (graph edge), with `weight` = average SCI between their regions

- `sci_region_nodes`: one row per GADM level-1 region (graph node), with `country` and `self_sci` (SCI of the region with itself)
- `sci_region_edges`: one row per pair of regions (graph edge), with `weight` = scaled SCI and `is_domestic`. This is a view over `sci_gadm1`, not a copy.

To work with the graphs in networkx:

```python
from sci_graph import load_country_graph, load_region_graph

countries = load_country_graph()                     # 176 nodes, ~15k edges
countries["US"]["CA"]["weight"]

regions = load_region_graph()                        # 3,168 nodes, ~5M edges, ~2 GB RAM
regions = load_region_graph(min_weight=1000)         # only strong connections
regions = load_region_graph(countries=["US", "CA"])  # only these countries
```

Note: Meta labels US territories (Guam, American Samoa, US Virgin Islands, etc.) as country `US`, so their regions count as domestic US regions.

## Analysis scripts

Outputs go to the `results/` folder (gitignored).

- `python correlation_analysis.py`: correlates SCI with whether a pair of regions is in the same country, and plots each region's domestic vs. international SCI.
- `python community_detection.py`: finds communities of regions with Louvain (at several resolutions) and measures how closely they follow country borders (NMI/ARI), which communities cross borders, and which countries are split. Takes several minutes and ~2 GB of RAM.
- `python community_map.py`: draws the communities from `community_detection.py` on a world map and a Europe zoom. The first run downloads GADM 4.1 region boundaries (~200 small files) into `data/gadm41_level1/`, plus one Natural Earth file of country outlines (into `data/natural_earth/`) used to draw countries with no SCI data in gray.
- `python pca_analysis.py`: builds the 3,168 x 3,168 log10(SCI) region matrix, runs PCA (variance explained, what PC1-PC5 separate, how many components it takes to tell countries apart). Takes about a minute. Region names and continents come from the GADM and Natural Earth files that `community_map.py` downloads; without them it still runs, using region ids.
- `python sci_graph.py`: prints a summary of the country and region graphs and saves the country graph as `results/sci_country_graph.graphml` (opens in Gephi).
