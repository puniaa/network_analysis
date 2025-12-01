import os, numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT  = os.path.join(BASE, "outputs_task3")
os.makedirs(OUT, exist_ok=True)

DATASETS = [
    dict(path=os.path.join(DATA, "p2p-Gnutella06.txt"), name="Gnutella06", directed=True),
    dict(path=os.path.join(DATA, "ca-GrQc.txt"),        name="ca-GrQc",   directed=False),
]

# ---------------- IO ----------------
def read_edgelist(path, directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip() or line[0] in "#%":
                continue
            parts = line.replace(",", " ").split()
            if len(parts) >= 2:
                u, v = parts[0], parts[1]
                if u != v:
                    G.add_edge(u, v)
    return G

# ---------------- Model generators ----------------
def make_er_like(G_real, seed=42):
    n, m = G_real.number_of_nodes(), G_real.number_of_edges()
    if G_real.is_directed():
        p = m / (n * (n - 1))
        return nx.gnp_random_graph(n, p, directed=True, seed=seed)
    else:
        p = (2 * m) / (n * (n - 1))
        return nx.gnp_random_graph(n, p, seed=seed)

def make_ba_like(G_real, seed=42):
    # BA is undirected by definition
    n, m = G_real.number_of_nodes(), G_real.number_of_edges()
    return nx.barabasi_albert_graph(n, max(1, round(m / n)), seed=seed)

# ---------------- Component helpers ----------------
def largest_wcc_subgraph(G):
    #Directed: largest weakly connected component + fraction of all nodes.
    wccs = list(nx.weakly_connected_components(G))
    if not wccs:
        return G.copy(), 0, 0.0
    biggest = max(wccs, key=len)
    H = G.subgraph(biggest).copy()
    frac = len(biggest) / G.number_of_nodes() if G.number_of_nodes() else 0.0
    return H, len(biggest), frac

def largest_cc_subgraph(G):
    #Undirected: largest connected component + fraction of all nodes.
    ccs = list(nx.connected_components(G))
    if not ccs:
        return G.copy(), 0, 0.0
    biggest = max(ccs, key=len)
    H = G.subgraph(biggest).copy()
    frac = len(biggest) / G.number_of_nodes() if G.number_of_nodes() else 0.0
    return H, len(biggest), frac

# ---------------- Arrays for stats ----------------
def degree_arrays(G):
    if G.is_directed():
        indeg  = np.fromiter((d for _, d in G.in_degree()), dtype=float)
        outdeg = np.fromiter((d for _, d in G.out_degree()), dtype=float)
        return {"in": indeg, "out": outdeg, "total": indeg + outdeg}
    else:
        deg = np.fromiter((d for _, d in G.degree()), dtype=float)
        return {"total": deg}

def component_sizes(G):
    if G.is_directed():
        return np.array([len(c) for c in nx.weakly_connected_components(G)], dtype=float)
    else:
        return np.array([len(c) for c in nx.connected_components(G)], dtype=float)

# ---------------- Exact path metrics on WCC/LCC (UNDIRECTED VIEW) ----------------
def ecc_diam_radius_on_component(G):
    
    # For directed graphs: use largest WCC, then UNDIRECTED view for distances.
    # For undirected graphs: use largest CC directly.
    # Returns: ecc_vals (np.array), diameter (int), radius (int), avg_ecc (float),
    #          size (int), frac (float)
    
    if G.is_directed():
        H_dir, size, frac = largest_wcc_subgraph(G)
        H_paths = H_dir.to_undirected()
    else:
        H_undir, size, frac = largest_cc_subgraph(G)
        H_paths = H_undir

    if H_paths.number_of_nodes() == 0:
        return np.array([]), float("nan"), float("nan"), float("nan"), size, frac

    ecc_map = nx.eccentricity(H_paths)  # exact BFS-based
    ecc_vals = np.array(list(ecc_map.values()), dtype=float)
    diameter = int(np.max(ecc_vals)) if ecc_vals.size else float("nan")
    radius   = int(np.min(ecc_vals)) if ecc_vals.size else float("nan")
    avg_ecc  = float(np.mean(ecc_vals)) if ecc_vals.size else float("nan")
    return ecc_vals, diameter, radius, avg_ecc, size, frac

def clustering_on_component(G):
    #Clustering on the same UNDIRECTED component view used for path metrics.
    if G.is_directed():
        H_dir, _, _ = largest_wcc_subgraph(G)
        H = H_dir.to_undirected()
    else:
        H, _, _ = largest_cc_subgraph(G)
    c_map = nx.clustering(H)
    return np.array(list(c_map.values()), dtype=float)

# ---------------- Utilities ----------------
def mean_var(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    return float(np.mean(arr)), float(np.var(arr, ddof=1) if arr.size > 1 else 0.0)

def validate_radius_diameter(label, radius, diameter):
    msgs = []
    if not (isinstance(radius, (int, float)) and radius > 0):
        msgs.append("radius is not > 0")
    if not (isinstance(diameter, (int, float)) and diameter > 0):
        msgs.append("diameter is not > 0")
    if (isinstance(radius, (int, float)) and isinstance(diameter, (int, float))
        and radius > 0 and diameter > 0 and diameter > 2 * radius):
        msgs.append(f"diameter ({diameter}) > 2*radius ({2*radius})")
    if msgs:
        print(f"[WARN] {label}: " + "; ".join(msgs))

# ---------------- Plotting ----------------
def plot_counts(values, title, outpath, logx=False, logy=False):
    vals = np.asarray(values)
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    if vals.size == 0:
        ax.set_title(title); ax.set_xlabel("Value"); ax.set_ylabel("Count")
        fig.tight_layout(); fig.savefig(outpath); plt.close(fig); return
    c = Counter(vals)
    xs = np.array(sorted(c.keys()), dtype=float)
    ys = np.array([c[x] for x in xs], dtype=float)
    ax.scatter(xs, ys, s=12)
    if logx: ax.set_xscale("log")
    if logy: ax.set_yscale("log")
    ax.set_title(title); ax.set_xlabel("Value"); ax.set_ylabel("Count")
    # best-fit in matching space
    mask = (xs > 0) & (ys > 0)
    if mask.sum() >= 2:
        X = np.log10(xs[mask]) if logx else xs[mask]
        Y = np.log10(ys[mask]) if logy else ys[mask]
        a, b = np.polyfit(X, Y, 1)
        xline = np.linspace(X.min(), X.max(), 100)
        yline = a * xline + b
        if logx and logy: ax.plot(10**xline, 10**yline, lw=1)
        elif logx:        ax.plot(10**xline, yline, lw=1)
        elif logy:        ax.plot(xline, 10**yline, lw=1)
        else:             ax.plot(xline, yline, lw=1)
        ax.legend([f"Best-fit (a={a:.3f}, b={b:.3f})"], loc="best")
    fig.tight_layout(); fig.savefig(outpath); plt.close(fig)

def save_all_plots(G, label):
    # Degree & component sizes from original G
    d = degree_arrays(G)
    if G.is_directed():
        for key, suffix in [("total","deg_total"), ("in","deg_in"), ("out","deg_out")]:
            plot_counts(d[key], f"{label} — {key}-degree",
                        os.path.join(OUT, f"{label}_{suffix}.png"),
                        logx=True, logy=True)
    else:
        plot_counts(d["total"], f"{label} — degree",
                    os.path.join(OUT, f"{label}_deg.png"),
                    logx=True, logy=True)

    sizes = component_sizes(G)
    plot_counts(sizes, f"{label} — component sizes",
                os.path.join(OUT, f"{label}_comps.png"),
                logx=True, logy=True)

    # Eccentricity & clustering on UNDIRECTED WCC/LCC view
    ecc_vals, _, _, _, _, _ = ecc_diam_radius_on_component(G)
    plot_counts(ecc_vals, f"{label} — eccentricity (on WCC/LCC undirected view)",
                os.path.join(OUT, f"{label}_ecc.png"),
                logx=True, logy=True)

    cl = clustering_on_component(G)
    plot_counts(cl[cl > 0], f"{label} — clustering (on WCC/LCC undirected view)",
                os.path.join(OUT, f"{label}_clust.png"),
                logx=False, logy=True)

# ---------------- Global metrics----------------
def global_metrics(G, label_for_warnings):
    # Path metrics & clustering on WCC/LCC (undirected view)
    ecc_vals, diam, rad, avg_ecc, comp_size, comp_frac = ecc_diam_radius_on_component(G)
    validate_radius_diameter(label_for_warnings, rad, diam)
    cl_vals = clustering_on_component(G)

    # Components (weak/strong or undirected)
    if G.is_directed():
        num_weak = len(list(nx.weakly_connected_components(G)))
        num_strong = len(list(nx.strongly_connected_components(G)))
        max_weak = int(max((len(c) for c in nx.weakly_connected_components(G)), default=0))
        max_strong = int(max((len(c) for c in nx.strongly_connected_components(G)), default=0))
        comp_info = dict(num_weak=num_weak, max_weak=max_weak, num_strong=num_strong, max_strong=max_strong,
                         wcc_size=comp_size, wcc_frac=comp_frac)
    else:
        num_cc = len(list(nx.connected_components(G)))
        max_cc = int(max((len(c) for c in nx.connected_components(G)), default=0))
        comp_info = dict(num_cc=num_cc, max_cc=max_cc, lcc_size=comp_size, lcc_frac=comp_frac)

    # Degrees (original graph)
    d = degree_arrays(G)
    out = dict(
        n=G.number_of_nodes(), m=G.number_of_edges(),
        diameter=diam, radius=rad, avg_eccentricity=avg_ecc,
        mean_ecc=mean_var(ecc_vals)[0],   var_ecc=mean_var(ecc_vals)[1],
        mean_clust=mean_var(cl_vals)[0],  var_clust=mean_var(cl_vals)[1],
        mean_comp_size=mean_var(component_sizes(G))[0],
        var_comp_size=mean_var(component_sizes(G))[1],
    )
    out.update(comp_info)

    if G.is_directed():
        out["mean_in"], out["var_in"]       = mean_var(d["in"])
        out["mean_out"], out["var_out"]     = mean_var(d["out"])
        out["mean_total"], out["var_total"] = mean_var(d["total"])
    else:
        out["mean_degree"], out["var_degree"] = mean_var(d["total"])

    return out

def safe_write_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    if os.path.exists(path): os.remove(path)
    os.replace(tmp, path)

# ---------------- Task 2 Excel----------------
def build_task2_workbook(summary_csv_path, out_xlsx_path):
    df = pd.read_csv(summary_csv_path)

    def g(row, key, scale=1.0):
        return (row[key] * scale) if (key in row and pd.notna(row[key])) else np.nan

    # Gnutella06 sheet (DIRECTED)
    rows_g = []
    for variant in ["REAL","ER","BA"]:
        row = df[df["label"] == f"Gnutella06_{variant}"]
        row = row.iloc[0] if not row.empty else None
        if row is None:
            rows_g.append([variant] + [np.nan]*17); continue
        rows_g.append([
            variant,
            g(row,"n"), g(row,"m"),
            g(row,"diameter"), g(row,"radius"), g(row,"avg_eccentricity"),
            g(row,"num_weak"), g(row,"max_weak"), g(row,"num_strong"), g(row,"max_strong"),
            g(row,"mean_in"), g(row,"var_in"),
            g(row,"mean_out"), g(row,"var_out"),
            g(row,"mean_total"), g(row,"var_total"),
            g(row,"wcc_size"), g(row,"wcc_frac", 100.0)  # percent
        ])
    cols_directed = [
        "Variant","N","E","Diameter","Radius","Avg Eccentricity",
        "# Weak CC","Largest Weak CC","# Strong CC","Largest Strong CC",
        "Mean In","Var In","Mean Out","Var Out","Mean Total","Var Total",
        "WCC Size","WCC %"
    ]
    gnutella_sheet = pd.DataFrame(rows_g, columns=cols_directed)

    # ca-GrQc sheet (UNDIRECTED)
    rows_q = []
    for variant in ["REAL","ER","BA"]:
        row = df[df["label"] == f"ca-GrQc_{variant}"]
        row = row.iloc[0] if not row.empty else None
        if row is None:
            rows_q.append([variant] + [np.nan]*11); continue
        rows_q.append([
            variant,
            g(row,"n"), g(row,"m"),
            g(row,"diameter"), g(row,"radius"), g(row,"avg_eccentricity"),
            g(row,"num_cc"), g(row,"max_cc"),
            g(row,"mean_degree"), g(row,"var_degree"),
            g(row,"lcc_size"), g(row,"lcc_frac", 100.0)  # percent
        ])
    cols_undirected = [
        "Variant","N","E","Diameter","Radius","Avg Eccentricity",
        "# CC","Largest CC","Mean Degree","Var Degree",
        "LCC Size","LCC %"
    ]
    grqc_sheet = pd.DataFrame(rows_q, columns=cols_undirected)

    # README sheet
    readme = pd.DataFrame({
        "Instructions":[
            "These are Task 2 tables assembled from outputs_task3_exact/summary_metrics.csv.",
            "Path metrics & clustering: undirected view of largest WCC (Gnutella06) / LCC (ca-GrQc).",
            "Directed stats (in/out/total degree, WCC/SCC) come from the original directed graph.",
            "Include WCC/LCC size and percentage in your write-up as requested."
        ]
    })

    # Write Excel
    try:
        with pd.ExcelWriter(out_xlsx_path, engine="xlsxwriter") as xw:
            gnutella_sheet.to_excel(xw, sheet_name="Task2_Gnutella06", index=False)
            grqc_sheet.to_excel(xw, sheet_name="Task2_ca-GrQc", index=False)
            readme.to_excel(xw, sheet_name="README", index=False)
    except Exception:
        # Fallback to default engine if xlsxwriter is not installed
        with pd.ExcelWriter(out_xlsx_path) as xw:
            gnutella_sheet.to_excel(xw, sheet_name="Task2_Gnutella06", index=False)
            grqc_sheet.to_excel(xw, sheet_name="Task2_ca-GrQc", index=False)
            readme.to_excel(xw, sheet_name="README", index=False)

# ---------------- Runner ----------------
def run_all():
    rows = []
    for item in DATASETS:
        G_real = read_edgelist(item["path"], directed=item["directed"])
        base = item["name"]

        lbl = f"{base}_REAL"
        print(f"[{lbl}] N={G_real.number_of_nodes()} E={G_real.number_of_edges()} directed={item['directed']}")
        rows.append({"label": lbl, **global_metrics(G_real, lbl)})
        save_all_plots(G_real, lbl)

        G_er = make_er_like(G_real)
        lbl = f"{base}_ER"
        print(f"  ER: N={G_er.number_of_nodes()} E={G_er.number_of_edges()} directed={G_er.is_directed()}")
        rows.append({"label": lbl, **global_metrics(G_er, lbl)})
        save_all_plots(G_er, lbl)

        G_ba = make_ba_like(G_real)
        lbl = f"{base}_BA"
        print(f"  BA: N={G_ba.number_of_nodes()} E={G_ba.number_of_edges()} directed={G_ba.is_directed()}")
        rows.append({"label": lbl, **global_metrics(G_ba, lbl)})
        save_all_plots(G_ba, lbl)

    df = pd.DataFrame(rows)
    summary_csv = os.path.join(OUT, "summary_metrics.csv")
    safe_write_csv(df, summary_csv)
    print("Saved:", summary_csv)

    #Task 2
    xlsx_path = os.path.join(BASE, "Task2_stats.xlsx")
    build_task2_workbook(summary_csv, xlsx_path)
    print("Saved:", xlsx_path)

    print("All done. See:", OUT)

if __name__ == "__main__":
    run_all()
