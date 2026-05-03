"""
graph_viz.py — Interactive graph visualization for Streamlit using pyvis.
"""
import networkx as nx
from pyvis.network import Network
import tempfile
import os


# Color scheme for entity types
TYPE_COLORS = {
    "DRUG": "#FF6B6B",        # coral red
    "DISEASE": "#4ECDC4",     # teal
    "GENE": "#FFE66D",        # yellow
    "PROTEIN": "#A8E6CF",     # mint
    "PATHWAY": "#DDA0DD",     # plum
    "SIDE_EFFECT": "#FF8C42", # orange
    "UNKNOWN": "#95A5A6",     # grey
}

TYPE_SHAPES = {
    "DRUG": "diamond",
    "DISEASE": "dot",
    "GENE": "triangle",
    "PROTEIN": "square",
    "PATHWAY": "star",
    "SIDE_EFFECT": "triangleDown",
    "UNKNOWN": "dot",
}


def create_subgraph_viz(
    G: nx.DiGraph,
    center_node: str = None,
    depth: int = 2,
    max_nodes: int = 60,
    height: str = "600px",
    width: str = "100%"
) -> str:
    """
    Create an interactive pyvis visualization of a subgraph.
    Returns HTML string for Streamlit.
    """
    # Get subgraph
    if center_node and center_node in G:
        # BFS to get neighborhood
        nodes_to_show = {center_node}
        frontier = {center_node}
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                for neighbor in nx.all_neighbors(G, n):
                    if len(nodes_to_show) < max_nodes:
                        nodes_to_show.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
        subG = G.subgraph(nodes_to_show)
    else:
        # Show most connected nodes
        centrality = nx.degree_centrality(G)
        top_nodes = sorted(centrality, key=centrality.get, reverse=True)[:max_nodes]
        subG = G.subgraph(top_nodes)

    # Create pyvis network
    net = Network(
        height=height, width=width,
        bgcolor="#0a0a0a",
        font_color="#ffffff",
        directed=True,
        notebook=False
    )

    # Physics settings for nice layout
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.05
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 100}
      },
      "nodes": {
        "font": {"size": 14, "face": "monospace"}
      },
      "edges": {
        "color": {"inherit": "from"},
        "smooth": {"type": "curvedCW", "roundness": 0.2},
        "font": {"size": 10, "align": "middle", "color": "#888888"}
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 200
      }
    }
    """)

    # Add nodes
    for node in subG.nodes():
        data = subG.nodes[node]
        ntype = data.get("type", "UNKNOWN")
        color = TYPE_COLORS.get(ntype, TYPE_COLORS["UNKNOWN"])
        shape = TYPE_SHAPES.get(ntype, "dot")

        # Size based on degree
        degree = subG.degree(node)
        size = 15 + degree * 3

        # Highlight center node
        border_width = 4 if node == center_node else 1
        border_color = "#ffffff" if node == center_node else color

        title = f"<b>{node}</b><br>Type: {ntype}<br>Connections: {degree}"
        aliases = data.get("aliases", [])
        if aliases:
            title += f"<br>Aliases: {', '.join(aliases[:3])}"

        net.add_node(
            node,
            label=node,
            title=title,
            color={"background": color, "border": border_color},
            shape=shape,
            size=size,
            borderWidth=border_width
        )

    # Add edges
    for u, v, data in subG.edges(data=True):
        relation = data.get("relation", "")
        confidence = data.get("confidence", 0.5)
        evidence = data.get("evidence", "")[:100]

        # Edge width based on confidence
        width = 1 + confidence * 3
        color = "#555555" if confidence < 0.5 else "#888888"

        title = f"{relation}<br>Confidence: {confidence:.2f}"
        if evidence:
            title += f"<br>Evidence: {evidence}"

        net.add_edge(u, v, title=title, label=relation, width=width, color=color)

    # Save to temp file and read HTML
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w")
    net.save_graph(tmp.name)
    tmp.close()

    with open(tmp.name, "r") as f:
        html = f.read()

    os.unlink(tmp.name)
    return html


def create_path_viz(
    G: nx.DiGraph,
    paths: list[dict],
    height: str = "400px"
) -> str:
    """
    Visualize drug repurposing paths or shared gene connections.
    """
    net = Network(
        height=height, width="100%",
        bgcolor="#0a0a0a", font_color="#ffffff",
        directed=True, notebook=False
    )

    net.set_options("""
    {
      "physics": {"enabled": false},
      "layout": {"hierarchical": {"direction": "LR", "sortMethod": "directed"}},
      "nodes": {"font": {"size": 16, "face": "monospace"}},
      "edges": {"font": {"size": 12, "color": "#aaaaaa"}, "smooth": true}
    }
    """)

    added_nodes = set()
    for path_info in paths[:10]:
        # Handle both path formats
        if "path" in path_info:
            # Drug repurposing: "Drug → Gene → Disease"
            parts = [p.strip() for p in path_info["path"].split("→")]
            types = ["DRUG", "GENE", "DISEASE"]
        elif "gene" in path_info:
            # Shared genes: gene connects diseases
            parts = [path_info["diseases"][0], path_info["gene"], path_info["diseases"][1]]
            types = ["DISEASE", "GENE", "DISEASE"]
        else:
            continue

        for i, part in enumerate(parts):
            if part not in added_nodes:
                ntype = types[i] if i < len(types) else "UNKNOWN"
                color = TYPE_COLORS.get(ntype, "#95A5A6")
                net.add_node(part, label=part, color=color,
                           shape=TYPE_SHAPES.get(ntype, "dot"), size=25)
                added_nodes.add(part)

        for i in range(len(parts) - 1):
            net.add_edge(parts[i], parts[i + 1], color="#666666", width=2)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w")
    net.save_graph(tmp.name)
    tmp.close()

    with open(tmp.name, "r") as f:
        html = f.read()

    os.unlink(tmp.name)
    return html
