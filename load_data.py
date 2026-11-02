"""Load the Meta Social Connectedness Index CSVs into DuckDB.

After the raw SCI table is loaded, derived tables are built that store the
data as weighted graphs at two levels of detail:
    sci_country_nodes  one row per country (node)
    sci_country_edges  one row per pair of countries (weighted edge)
    sci_region_nodes   one row per GADM level-1 region (node)
    sci_region_edges   one row per pair of regions (weighted edge; a view)

By default this loads into the shared MotherDuck database. It needs a
MotherDuck access token in the `motherduck_token` environment variable.

    python load_data.py            # load into MotherDuck (md:meta_datamining)
    python load_data.py --local    # load into data/meta.duckdb instead
    python load_data.py --tables sci_gadm1   # load only some tables
"""

import argparse
import os
import sys
from pathlib import Path

import duckdb

DATA_DIR = Path(__file__).parent / "data"
MOTHERDUCK_DB = "meta_datamining"
LOCAL_DB = DATA_DIR / "meta.duckdb"

# table name -> CSV file in data/
TABLES = {
    "sci_gadm1": "gadm1.csv",
}

SCI_COLUMNS = {
    "user_country": "VARCHAR",
    "friend_country": "VARCHAR",
    "user_region": "VARCHAR",
    "friend_region": "VARCHAR",
    "scaled_sci": "BIGINT",
}


def connect(local: bool) -> duckdb.DuckDBPyConnection:
    if local:
        LOCAL_DB.parent.mkdir(exist_ok=True)
        print(f"Connecting to local database {LOCAL_DB}")
        return duckdb.connect(str(LOCAL_DB))

    if not os.environ.get("motherduck_token"):
        sys.exit(
            "motherduck_token is not set. Create a token at "
            "https://app.motherduck.com (Settings -> Access Tokens) and set it "
            "as an environment variable, or run with --local."
        )
    print(f"Connecting to MotherDuck database md:{MOTHERDUCK_DB}")
    con = duckdb.connect("md:")
    con.execute(f"CREATE DATABASE IF NOT EXISTS {MOTHERDUCK_DB}")
    con.execute(f"USE {MOTHERDUCK_DB}")
    return con


def load_table(con: duckdb.DuckDBPyConnection, table: str, csv_name: str) -> bool:
    """Load one CSV into a table. Returns False if the CSV was not found."""
    csv_path = DATA_DIR / csv_name
    if not csv_path.exists():
        print(f"  skipping {table}: {csv_path} not found")
        return False

    print(f"  loading {csv_name} -> {table} ...")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {table} AS
        SELECT * FROM read_csv(?, header = true, columns = ?)
        """,
        [csv_path.as_posix(), SCI_COLUMNS],
    )
    rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    print(f"  {table}: {rows:,} rows")
    return True


def build_country_graph_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Store SCI as a weighted, undirected graph of countries.

    Nodes are countries and edges are the strength of the social connection
    between two countries. The raw data is between GADM level-1 regions, so it
    is rolled up to countries by AVERAGING the scaled SCI of every region pair
    between the two countries. (A population-weighted average would be more
    accurate, but the dataset has no population numbers.)

    SCI is symmetric (A->B equals B->A), so each country pair is stored once,
    with country_a < country_b alphabetically.

    Within-country connectedness would be a self-loop, so instead it is kept on
    the node as `domestic_sci` (average SCI between DIFFERENT regions of the
    same country; a region paired with itself is excluded).
    """
    print("  building sci_country_edges ...")
    con.execute(
        """
        CREATE OR REPLACE TABLE sci_country_edges AS
        SELECT
            user_country     AS country_a,
            friend_country   AS country_b,
            AVG(scaled_sci)  AS weight,
            COUNT(*)         AS num_region_pairs
        FROM sci_gadm1
        WHERE user_country < friend_country
        GROUP BY user_country, friend_country
        """
    )

    print("  building sci_country_nodes ...")
    con.execute(
        """
        CREATE OR REPLACE TABLE sci_country_nodes AS
        SELECT
            user_country                 AS country,
            COUNT(DISTINCT user_region)  AS num_regions,
            AVG(scaled_sci) FILTER (
                WHERE user_country = friend_country
                  AND user_region <> friend_region
            )                            AS domestic_sci
        FROM sci_gadm1
        GROUP BY user_country
        """
    )

    num_nodes = con.execute("SELECT count(*) FROM sci_country_nodes").fetchone()[0]
    num_edges = con.execute("SELECT count(*) FROM sci_country_edges").fetchone()[0]
    print(f"  country graph: {num_nodes:,} nodes, {num_edges:,} edges")


def build_region_graph_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Store SCI as a weighted, undirected graph of GADM level-1 regions.

    Nodes are regions (e.g. "USA.44_1") and edges are the scaled SCI between
    two regions. This is the full-detail version of the country graph built
    by build_country_graph_tables.

    sci_region_edges is a VIEW, not a table: it is just sci_gadm1 with each
    pair kept once (region_a < region_b, since SCI is symmetric) and a region
    paired with itself left out. A view avoids storing ~5 million rows twice.

    The SCI of a region with ITSELF would be a self-loop, so it is kept on the
    node as `self_sci` instead.
    """
    print("  building sci_region_edges (view) ...")
    con.execute(
        """
        CREATE OR REPLACE VIEW sci_region_edges AS
        SELECT
            user_region                       AS region_a,
            friend_region                     AS region_b,
            user_country                      AS country_a,
            friend_country                    AS country_b,
            scaled_sci                        AS weight,
            (user_country = friend_country)   AS is_domestic
        FROM sci_gadm1
        WHERE user_region < friend_region
        """
    )

    print("  building sci_region_nodes ...")
    con.execute(
        """
        CREATE OR REPLACE TABLE sci_region_nodes AS
        SELECT
            user_region                   AS region,
            ANY_VALUE(user_country)       AS country,
            MAX(scaled_sci) FILTER (WHERE user_region = friend_region)
                                          AS self_sci
        FROM sci_gadm1
        GROUP BY user_region
        """
    )

    num_nodes = con.execute("SELECT count(*) FROM sci_region_nodes").fetchone()[0]
    num_edges = con.execute("SELECT count(*) FROM sci_region_edges").fetchone()[0]
    print(f"  region graph: {num_nodes:,} nodes, {num_edges:,} edges")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="load into data/meta.duckdb instead of MotherDuck")
    parser.add_argument("--tables", nargs="+", choices=TABLES, default=list(TABLES), help="tables to load")
    args = parser.parse_args()

    con = connect(args.local)
    loaded_tables = [table for table in args.tables if load_table(con, table, TABLES[table])]

    # The graph tables are derived from sci_gadm1, so rebuild them whenever
    # it is (re)loaded.
    if "sci_gadm1" in loaded_tables:
        build_country_graph_tables(con)
        build_region_graph_tables(con)

    con.close()
    print("Done.")


if __name__ == "__main__":
    main()
