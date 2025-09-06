# bim_extended_study.py  (SAFE v2)
import networkx as nx
import numpy as np
from scipy.spatial.distance import euclidean
from scipy.stats import spearmanr, kendalltau
import matplotlib.pyplot as plt
import csv, os, random
from tqdm import tqdm

np.random.seed(42)
random.seed(42)

# ---------- Utilities ----------
EPS = 1e-12

def normalize(x):
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    s = x.sum()
    if s <= 0 or not np.isfinite(s):
        x = np.ones_like(x) / len(x)
    else:
        x = x / s
    # keep unit L2 for distances used later
    nrm = np.linalg.norm(x)
    return x / nrm if nrm > 0 else x

def prob_normalize(x):
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    x = np.clip(x, 0.0, None)
    s = x.sum()
    if s <= 0:
        x = np.ones_like(x) / len(x)
    else:
        x = x / s
    return x

def spearman_kendall(a, b):
    rho = spearmanr(a, b).correlation
    tau = kendalltau(a, b).correlation
    return float(rho if rho is not None else np.nan), float(tau if tau is not None else np.nan)

def safe_softmax(x):
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    m = np.max(x)
    z = np.exp(np.clip(x - m, -60, 60))
    s = z.sum()
    if s <= 0 or not np.isfinite(s):
        return np.ones_like(x) / len(x)
    return z / s

# ---------- Centralities (reference) ----------
def centrality_vector_from_dict(G, d):
    return np.array([d[n] for n in G.nodes()])

def eigenvector_centrality_vec(G):
    if nx.is_directed(G):
        A = nx.to_numpy_array(G).T
    else:
        A = nx.to_numpy_array(G)
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(np.real(vals))
    v = np.real(vecs[:, k])
    if np.sum(v) < 0: v = -v
    return normalize(v)

def katz_centrality_vec(G, alpha=0.1, beta=1.0):
    try:
        d = nx.katz_centrality(G, alpha=alpha, beta=beta, max_iter=1000, tol=1e-6)
        return normalize(centrality_vector_from_dict(G, d))
    except:
        return normalize(np.ones(G.number_of_nodes()))

def harmonic_centrality_vec(G):
    d = nx.harmonic_centrality(G)
    return normalize(centrality_vector_from_dict(G, d))

def percolation_centrality_vec(G):
    states = {n: np.random.random() for n in G.nodes()}
    try:
        d = nx.percolation_centrality(G, states=states)
        return normalize(centrality_vector_from_dict(G, d))
    except:
        return normalize(np.ones(G.number_of_nodes()))

def betweenness_centrality_vec(G):
    d = nx.betweenness_centrality(G)
    return normalize(centrality_vector_from_dict(G, d))

def closeness_centrality_vec(G):
    d = nx.closeness_centrality(G)
    return normalize(centrality_vector_from_dict(G, d))

REFERENCE_CENTRALITIES = {
    "katz": katz_centrality_vec,
    "harmonic": harmonic_centrality_vec,
    "percolation": percolation_centrality_vec,
    "betweenness": betweenness_centrality_vec,
    "closeness": closeness_centrality_vec,
    "eigenvector": eigenvector_centrality_vec,
}

# ---------- Matrix helpers ----------
def col_stochastic(mat):
    """Make columns sum to 1; if a column sums ~0, replace with uniform."""
    M = np.asarray(mat, dtype=float)
    M = np.where(np.isfinite(M), M, 0.0)
    col_sums = M.sum(axis=0)
    C = M.copy()
    for j, s in enumerate(col_sums):
        if s > EPS and np.isfinite(s):
            C[:, j] /= s
        else:
            C[:, j] = 1.0 / C.shape[0]
    return C

def compute_in_out_mats(G):
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {u:i for i,u in enumerate(nodes)}
    A_in = np.zeros((n,n), dtype=float)
    A_out = np.zeros((n,n), dtype=float)
    indeg = dict(G.in_degree())
    outdeg = dict(G.out_degree())

    # Inflow: normalize by sum of indegrees of successors (row-wise building)
    for u in nodes:
        uidx = idx[u]
        nbrs = list(G.successors(u))
        denom = sum(indeg[v] for v in nbrs)
        if denom > 0:
            for v in nbrs:
                vidx = idx[v]
                A_in[uidx, vidx] = indeg[v] / denom

    # Outflow: normalize by sum of outdegrees of predecessors
    for u in nodes:
        uidx = idx[u]
        preds = list(G.predecessors(u))
        denom = sum(outdeg[v] for v in preds)
        if denom > 0:
            for v in preds:
                vidx = idx[v]
                A_out[uidx, vidx] = outdeg[v] / denom

    # Enforce column-stochasticity robustly
    A_in = col_stochastic(A_in)
    A_out = col_stochastic(A_out)
    return A_in, A_out, nodes

# ---------- Transitions ----------
def transition(x, kind):
    # Clip to [0,1] ahead of nonlinearities that assume that domain
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    if kind == "linear":
        y = x
    elif kind == "softmax":
        y = safe_softmax(x)
    elif kind == "smoothstep":
        xc = np.clip(x, 0.0, 1.0)
        y = (3.0 - 2.0*xc) * (xc**2)
    elif kind == "inverted_smoothstep":
        xc = np.clip(x, 0.0, 1.0)
        # x * (2x^2 - 3x + 2)   (all within [0,1] now)
        y = xc * (2.0*xc*xc - 3.0*xc + 2.0)
    else:
        y = x
    # Sanitize and renormalize to a probability vector
    y = np.where(np.isfinite(y), y, 0.0)
    y = np.clip(y, 0.0, None)
    return prob_normalize(y)

# ---------- BIM ----------
def bim(G, gamma=0.1, alpha=0.85, tf="linear", max_iter=200, tol=1e-8):
    A_in, A_out, nodes = compute_in_out_mats(G)
    A = gamma * A_in + (1-gamma) * A_out
    A = col_stochastic(A)  # extra guard

    n = G.number_of_nodes()
    M = np.ones(n) / n
    teleport = (1 - alpha) / n

    for _ in range(max_iter):
        # PageRank-like step
        M_new = alpha * (A.T @ M) + teleport
        # sanitize before transition
        M_new = np.where(np.isfinite(M_new), M_new, 0.0)
        M_new = np.clip(M_new, 0.0, 1.0)
        M_next = transition(M_new, tf)  # includes normalization
        # convergence in L1 (probability space)
        if np.linalg.norm(M_next - M, ord=1) < tol:
            M = M_next
            break
        M = M_next

    # Return L2-normalized vector for fair euclidean comparisons
    return normalize(M)

# ---------- Graph suite ----------
def build_graphs():
    graphs = [
        nx.karate_club_graph(),
        nx.davis_southern_women_graph(),
        nx.florentine_families_graph(),
        nx.les_miserables_graph(),
        nx.windmill_graph(4, 5),
        nx.erdos_renyi_graph(50, 0.3),
        nx.barabasi_albert_graph(50, 2),
        nx.watts_strogatz_graph(50, 4, 0.3),
        nx.random_lobster(50, 0.7, 0.7),
        nx.erdos_renyi_graph(60, 0.25),
        nx.barabasi_albert_graph(60, 3),
        nx.watts_strogatz_graph(60, 5, 0.2),
        nx.random_regular_graph(3, 50),
        nx.random_geometric_graph(50, 0.3),
        nx.dorogovtsev_goltsev_mendes_graph(4),
        nx.gnm_random_graph(40, 60),
        nx.erdos_renyi_graph(70, 0.2),
        nx.barabasi_albert_graph(70, 4),
        nx.watts_strogatz_graph(70, 6, 0.1),
        nx.random_regular_graph(4, 60),
        nx.random_geometric_graph(60, 0.25),
        nx.erdos_renyi_graph(80, 0.15),
        nx.barabasi_albert_graph(80, 5),
        nx.watts_strogatz_graph(80, 7, 0.05),
        nx.random_regular_graph(5, 70),
        nx.random_geometric_graph(70, 0.2),
        nx.erdos_renyi_graph(90, 0.1),
        nx.barabasi_albert_graph(90, 6),
        nx.watts_strogatz_graph(90, 8, 0.01),
        nx.random_regular_graph(6, 80),
        nx.random_geometric_graph(80, 0.15),
    ]
    graphs = [G.to_directed() if not nx.is_directed(G) else G for G in graphs]
    return graphs

# ---------- Edge perturbation ----------
def rewire_edges(G, p=0.05):
    H = G.copy()
    m = H.number_of_edges()
    to_rewire = int(p * m)
    edges = list(H.edges())
    nodes = list(H.nodes())
    # Remove random edges
    if len(edges) == 0: return H
    remove_idx = np.random.choice(len(edges), size=min(to_rewire, len(edges)), replace=False)
    for i in remove_idx:
        u,v = edges[i]
        if H.has_edge(u,v):
            H.remove_edge(u,v)
    # Add same number of random edges
    added = 0
    tries = 0
    target = len(remove_idx)
    while added < target and tries < 10*target + 1000:
        tries += 1
        u = random.choice(nodes); v = random.choice(nodes)
        if u != v and not H.has_edge(u,v):
            H.add_edge(u,v); added += 1
    return H

# ---------- Main pipeline ----------
def ensure_dir(d):
    if not os.path.exists(d): os.makedirs(d)

def run():
    outdir = "bim_out"
    ensure_dir(outdir)
    graphs = build_graphs()
    gamma_grid = np.linspace(0, 1, 21)  # 0.0 ... 1.0
    alphas = [0.70, 0.85, 0.95]
    tfs = ["linear", "softmax", "smoothstep", "inverted_smoothstep"]

    # For the centrality comparison (linear, alpha=0.85), also compute rank correlations
    with open(os.path.join(outdir, "summary_linear_a085.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["centrality","best_gamma","avg_l2","avg_spearman","avg_kendall"])
        for cname, cfun in REFERENCE_CENTRALITIES.items():
            l2s, rhos, taus, best_gs = [], [], [], []
            for G in tqdm(graphs, desc=f"Ref={cname}"):
                ref = cfun(G)
                best_l2 = 1e9; best_g = None; best_bim = None
                for g in gamma_grid:
                    M = bim(G, gamma=g, alpha=0.85, tf="linear")
                    d = euclidean(ref, M)
                    if d < best_l2:
                        best_l2, best_g, best_bim = d, g, M
                rho, tau = spearman_kendall(ref, best_bim)
                l2s.append(best_l2); rhos.append(rho); taus.append(tau); best_gs.append(best_g)
            w.writerow([cname, np.mean(best_gs), np.mean(l2s), np.nanmean(rhos), np.nanmean(taus)])

    # Transition-function ablation at alpha=0.85; gamma chosen per tf to minimize L2
    with open(os.path.join(outdir, "tf_ablation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["centrality","tf","avg_best_gamma","avg_l2","avg_spearman","avg_kendall"])
        for cname, cfun in REFERENCE_CENTRALITIES.items():
            for tf in tfs:
                l2s, rhos, taus, best_gs = [], [], [], []
                for G in tqdm(graphs, desc=f"TF={tf} vs {cname}"):
                    ref = cfun(G)
                    best_l2 = 1e9; best_g = None; best_bim = None
                    for g in gamma_grid:
                        M = bim(G, gamma=g, alpha=0.85, tf=tf)
                        d = euclidean(ref, M)
                        if d < best_l2:
                            best_l2, best_g, best_bim = d, g, M
                    rho, tau = spearman_kendall(ref, best_bim)
                    l2s.append(best_l2); rhos.append(rho); taus.append(tau); best_gs.append(best_g)
                w.writerow([cname, tf, np.mean(best_gs), np.mean(l2s), np.nanmean(rhos), np.nanmean(taus)])

    # Sensitivity over (gamma, alpha) for eigenvector
    cname = "eigenvector"
    cfun = REFERENCE_CENTRALITIES[cname]
    gamma_grid = np.linspace(0, 1, 21)
    heat = np.zeros((len(alphas), len(gamma_grid)))  # avg Spearman rho
    for i,a in enumerate(alphas):
        for j,g in enumerate(gamma_grid):
            rhos = []
            for G in graphs:
                ref = cfun(G)
                M = bim(G, gamma=g, alpha=a, tf="linear")
                rho, _ = spearman_kendall(ref, M)
                if not np.isnan(rho): rhos.append(rho)
            heat[i,j] = np.mean(rhos) if rhos else np.nan
    np.save(os.path.join(outdir, "sensitivity_heat.npy"), heat)

    # Robustness at best gamma per graph (eigenvector, linear, alpha=0.85)
    best_gammas = []
    for G in graphs:
        ref = cfun(G)
        best_l2 = 1e9; best_g = None
        for g in gamma_grid:
            M = bim(G, gamma=g, alpha=0.85, tf="linear")
            d = euclidean(ref, M)
            if d < best_l2: best_l2, best_g = d, g
        best_gammas.append(best_g if best_g is not None else 0.1)

    ps = [0.01, 0.05, 0.10]
    with open(os.path.join(outdir, "robustness.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["p","avg_spearman","avg_kendall"])
        for p in ps:
            rhos, taus = [], []
            for (G, gbest) in zip(graphs, best_gammas):
                M0 = bim(G, gamma=gbest, alpha=0.85, tf="linear")
                Gp = rewire_edges(G, p=p)
                M1 = bim(Gp, gamma=gbest, alpha=0.85, tf="linear")
                rho, tau = spearman_kendall(M0, M1)
                if not np.isnan(rho): rhos.append(rho)
                if not np.isnan(tau): taus.append(tau)
            w.writerow([p, np.mean(rhos), np.mean(taus)])

    # --------- Plots ----------
    # Sensitivity heatmap
    plt.figure(figsize=(6,3))
    im = plt.imshow(heat, aspect='auto', origin='lower',
                    extent=[gamma_grid[0], gamma_grid[-1], alphas[0], alphas[-1]])
    plt.colorbar(im, label="Avg Spearman ρ vs eigenvector")
    plt.xlabel("gamma"); plt.ylabel("alpha")
    plt.title("Sensitivity Heatmap (eigenvector)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "sensitivity_heatmap.png"), dpi=300)

    # Robustness curve
    import pandas as pd
    df_r = pd.read_csv(os.path.join(outdir, "robustness.csv"))
    plt.figure(figsize=(5,3))
    plt.plot(df_r["p"], df_r["avg_spearman"], marker="o", label="Spearman ρ")
    plt.plot(df_r["p"], df_r["avg_kendall"], marker="s", label="Kendall τ")
    plt.xlabel("Edge rewiring rate p"); plt.ylabel("Correlation")
    plt.title("BIM Rank Robustness")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "robustness_curves.png"), dpi=300)

    # Transition-function ablation bars
    df_tf = pd.read_csv(os.path.join(outdir, "tf_ablation.csv"))
    df_tf_mean = df_tf.groupby("tf").agg({
        "avg_l2":"mean", "avg_spearman":"mean", "avg_kendall":"mean"
    }).reset_index()
    plt.figure(figsize=(6,3))
    x = np.arange(len(df_tf_mean))
    plt.bar(x-0.2, df_tf_mean["avg_l2"], width=0.4, label="L2 (lower=better)")
    plt.bar(x+0.2, 1-df_tf_mean["avg_spearman"], width=0.4, label="1-ρ (lower=better)")
    plt.xticks(x, df_tf_mean["tf"])
    plt.ylabel("Score")
    plt.title("Transition Function Ablation (avg across centralities)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "tf_ablation_radar.png"), dpi=300)

if __name__ == "__main__":
    run()
    print("Done. Outputs in ./bim_out")
