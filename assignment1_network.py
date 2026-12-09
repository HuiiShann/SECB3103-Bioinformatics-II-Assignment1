"""
SECB3103 Assignment 1 - Task 3: Protein-Protein Interaction Network & Centralities
Builds a NetworkX graph from the STRING interaction DataFrame and computes the
five centrality measures described in Appendix B:
Degree, Betweenness, Closeness, Eigenvector, and PageRank.
"""

import networkx as nx
import pandas as pd


def generate_network(dataframe, all_proteins=None):
    """
    Build and return an undirected NetworkX graph from the STRING interaction DataFrame.
    Each node is a gene name; each edge stores the STRING combined score as 'weight'.
    """
    G = nx.Graph()
    if all_proteins:
        for p in all_proteins:
            G.add_node(p)

    if dataframe is None or dataframe.empty:
        return G

    for _, row in dataframe.iterrows():
        a = str(row.get("preferredName_A", "")).strip()
        b = str(row.get("preferredName_B", "")).strip()
        score = float(row.get("score", 0.0))
        if a and b and a != b:
            # If duplicate edge exists, keep the higher score
            if G.has_edge(a, b):
                G[a][b]["weight"] = max(G[a][b].get("weight", 0.0), score)
            else:
                G.add_edge(a, b, weight=score)
    return G


def get_centralities(network_graph):
    """
    Compute the five centrality measures (Appendix B) for every protein in network_graph:
    - Degree centrality
    - Betweenness centrality
    - Closeness centrality
    - Eigenvector centrality
    - PageRank
    Returns a pandas DataFrame with one row per protein.
    """
    if network_graph is None or network_graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=["Protein", "Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]
        )

    deg = nx.degree_centrality(network_graph)
    bet = nx.betweenness_centrality(network_graph)
    clo = nx.closeness_centrality(network_graph)
    try:
        eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = nx.eigenvector_centrality_numpy(network_graph)
    pr = nx.pagerank(network_graph)

    rows = []
    for node in sorted(network_graph.nodes()):
        rows.append({
            "Protein": node,
            "Degree_Count": network_graph.degree(node),
            "Degree": deg[node],
            "Betweenness": bet[node],
            "Closeness": clo[node],
            "Eigenvector": eig[node],
            "PageRank": pr[node],
        })

    df = pd.DataFrame(rows).sort_values(by="Degree", ascending=False).reset_index(drop=True)
    return df
