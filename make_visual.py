import os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUTV = os.path.join(BASE, "optional_outputs_visuals")
os.makedirs(OUTV, exist_ok=True)

def load_graph(path, directed):
    G = nx.DiGraph() if directed else nx.Graph()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip() or line[0] in "#%": continue
            u,v = line.split()[:2]
            if u!=v: G.add_edge(u,v)
    return G

def largest_component(G):
    if G.is_directed():
        comp = max(nx.weakly_connected_components(G), key=len)
    else:
        comp = max(nx.connected_components(G), key=len)
    return G.subgraph(comp).copy()

def sample_graph(H, max_nodes=2000):
    if H.number_of_nodes() <= max_nodes:
        return H.copy()
    # keep top-k by degree
    deg = dict(H.degree())  # undirected view is fine
    keep = set(sorted(deg, key=deg.get, reverse=True)[:max_nodes])
    return H.subgraph(keep).copy()

def draw_svg(G, title, outsvg):
    # community colors
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        comms = list(greedy_modularity_communities(G.to_undirected()))
        color_map = {}
        for i,c in enumerate(comms):
            for n in c: color_map[n] = i
        colors = [color_map.get(n, 0) for n in G.nodes()]
    except Exception:
        colors = [0 for _ in G.nodes()]

    deg = np.array([d for _,d in G.degree()], dtype=float)
    sizes = 100 * (deg / (deg.max() if deg.max()>0 else 1))**0.5 + 10  # sqrt scale

    pos = nx.spring_layout(G.to_undirected(), k=1/np.sqrt(G.number_of_nodes()), iterations=200, seed=42)
    fig, ax = plt.subplots(figsize=(10,8))
    sc = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap="tab20", linewidths=0.2, ax=ax)
    nx.draw_networkx_edges(G, pos, width=0.2, alpha=0.3, ax=ax)
    ax.set_title(title)
    ax.axis("off")

    # legend
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=sc.cmap(sc.norm(i)), label=f"Comm {i}") for i in sorted(set(colors))[:10]]
    if patches:
        ax.legend(handles=patches, loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(outsvg, format="svg", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    nets = [
        dict(path=os.path.join(DATA,"p2p-Gnutella06.txt"), name="p2p-Gnutella06", directed=True),
        dict(path=os.path.join(DATA,"ca-GrQc.txt"),        name="ca-GrQc",        directed=False),
    ]
    for item in nets:
        G = load_graph(item["path"], item["directed"])
        H = largest_component(G)
        S = sample_graph(H, max_nodes=2000)
        outsvg = os.path.join(OUTV, f"{item['name']}_visual.svg")
        draw_svg(S.to_undirected(), f"{item['name']} (largest comp, top-degree subset)", outsvg)
        print("Wrote:", outsvg)
