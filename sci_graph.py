"""Load the Social Connectedness Index as a weighted graph.

`load_data.py` stores the graph in DuckDB at two levels of detail:

    Country graph (176 nodes, ~15 thousand edges)
        sci_country_nodes  (country, num_regions, domestic_sci)
        sci_country_edges  (country_a, country_b, weight, num_region_pairs)

    Region graph (3,168 GADM level-1 regions, ~5 million edges)
        sci_region_nodes   (region, country, self_sci)
        sci_region_edges   (region_a, region_b, country_a, country_b,
                            weight, is_domestic)

This module turns those tables into networkx Graphs so graph-mining tools
(centrality, community detection, etc.) can be used on them.

    from sci_graph import load_country_graph, load_region_graph

    countries = load_country_graph()
    countries["US"]["CA"]["weight"]           # SCI between the US and Canada
    countries.nodes["US"]["domestic_sci"]     # SCI between US states

    regions = load_region_graph()             # full graph, ~2 GB of RAM
    regions = load_region_graph(min_weight=1000)          # strong edges only
    regions = load_region_graph(countries=["US", "CA"])   # just these countries

Running this file directly prints a short summary of both graphs and saves
the country graph as results/sci_country_graph.graphml (opens in Gephi). The
full region graph is too large for GraphML, so it is not exported.
"""

from pathlib import Path

import duckdb
import networkx as nx

PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "meta.duckdb"
RESULTS_DIR = PROJECT_DIR / "results"


def load_country_graph(database_path: Path = DATABASE_PATH) -> nx.Graph:

    # read_only so loading the graph can never change the database.
    connection = duckdb.connect(str(database_path), read_only=True)
    nodes = connection.execute("SELECT * FROM sci_country_nodes").df()
    edges = connection.execute("SELECT * FROM sci_country_edges").df()
    connection.close()

    graph = nx.Graph()
    for node in nodes.itertuples(index=False):
        # pandas stores missing numbers as NaN; GraphML and most tools
        # handle a missing attribute better, so leave it off instead.
        attributes = {"num_regions": int(node.num_regions)}
        if node.domestic_sci == node.domestic_sci:  # False only for NaN
            attributes["domestic_sci"] = float(node.domestic_sci)
        graph.add_node(node.country, **attributes)

    for edge in edges.itertuples(index=False):
        graph.add_edge(
            edge.country_a,
            edge.country_b,
            weight=float(edge.weight),
            num_region_pairs=int(edge.num_region_pairs),
        )

    return graph


def load_region_graph(
    database_path: Path = DATABASE_PATH,
    min_weight: float | None = None,
    countries: list[str] | None = None,
) -> nx.Graph:

    # Build the WHERE clauses and their parameters together so the filters
    # are passed to DuckDB safely instead of pasted into the SQL text.
    node_conditions, node_parameters = ["TRUE"], []
    edge_conditions, edge_parameters = ["TRUE"], []

    if countries is not None:
        node_conditions.append("list_contains(?, country)")
        node_parameters.append(list(countries))
        edge_conditions.append("list_contains(?, country_a) AND list_contains(?, country_b)")
        edge_parameters += [list(countries), list(countries)]

    if min_weight is not None:
        edge_conditions.append("weight >= ?")
        edge_parameters.append(min_weight)

    # read_only so loading the graph can never change the database.
    connection = duckdb.connect(str(database_path), read_only=True)
    nodes = connection.execute(
        f"SELECT * FROM sci_region_nodes WHERE {' AND '.join(node_conditions)}",
        node_parameters,
    ).df()
    # fetchnumpy() is much faster than .df() + itertuples for millions of rows.
    edges = connection.execute(
        f"""
        SELECT region_a, region_b, weight, is_domestic
        FROM sci_region_edges
        WHERE {' AND '.join(edge_conditions)}
        """,
        edge_parameters,
    ).fetchnumpy()
    connection.close()

    graph = nx.Graph()
    for node in nodes.itertuples(index=False):
        attributes = {"country": node.country}
        if node.self_sci == node.self_sci:  # False only for NaN
            attributes["self_sci"] = float(node.self_sci)
        graph.add_node(node.region, **attributes)

    # .tolist() converts numpy values to plain Python ints/bools, which
    # networkx and file exporters handle more reliably.
    graph.add_edges_from(
        (region_a, region_b, {"weight": weight, "is_domestic": is_domestic})
        for region_a, region_b, weight, is_domestic in zip(
            edges["region_a"].tolist(),
            edges["region_b"].tolist(),
            edges["weight"].tolist(),
            edges["is_domestic"].tolist(),
        )
    )

    return graph



def print_summary(graph: nx.Graph, node_label: str, top_n: int = 10) -> None:
    """Print size, density, and the strongest edges and nodes."""
    print(f"Nodes ({node_label}):".ljust(21) + f"{graph.number_of_nodes():,}")
    print(f"Edges (pairs):".ljust(21) + f"{graph.number_of_edges():,}")
    print(f"Density:".ljust(21) + f"{nx.density(graph):.3f}  (1.0 = every pair connected)")

    strongest_edges = sorted(
        graph.edges(data="weight"), key=lambda edge: edge[2], reverse=True
    )[:top_n]
    print(f"\nTop {top_n} most connected pairs (scaled SCI):")
    for node_a, node_b, weight in strongest_edges:
        print(f"  {node_a} - {node_b}".ljust(26) + f"{weight:>14,.0f}")

    # "Strength" is the weighted degree: the sum of a node's edge weights.
    strength = dict(graph.degree(weight="weight"))
    strongest_nodes = sorted(strength.items(), key=lambda item: item[1], reverse=True)[:top_n]
    print(f"\nTop {top_n} {node_label} by total connectedness (sum of edge weights):")
    for node, total in strongest_nodes:
        print(f"  {node}".ljust(26) + f"{total:>14,.0f}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    print("=== COUNTRY GRAPH ===")
    country_graph = load_country_graph()
    print_summary(country_graph, "countries")
    output_path = RESULTS_DIR / "sci_country_graph.graphml"
    nx.write_graphml(country_graph, output_path)
    print(f"\nSaved country graph to {output_path}")

    print("\n=== REGION GRAPH ===")
    region_graph = load_region_graph()
    print_summary(region_graph, "regions")
    num_domestic = sum(1 for _, _, domestic in region_graph.edges(data="is_domestic") if domestic)
    print(f"\nDomestic edges: {num_domestic:,} of {region_graph.number_of_edges():,}")


if __name__ == "__main__":
    main()
