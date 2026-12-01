"""
Helper functions for graph calculations and visualizations
"""

import numpy as np
import pandas as pd
import networkx as nx
import seaborn as sns
import matplotlib.pyplot as plt

def binarize_adjacency_df(A, threshold):
    """
    Convert adjacency A into a symmetric (undirected) binary pandas DataFrame.
    Steps:
      - Ensure A is a DataFrame
      - Symmetrize: A_undir = A + A.T
      - Threshold: 1 if >= threshold else 0
      - Zero out diagonal to remove self-loops
    """

    # Ensure we have a DataFrame with labels
    if isinstance(A, pd.DataFrame):
        A_df = A.copy()
    else:
        A_df = pd.DataFrame(A)

    # Symmetrize
    A_sym = A_df.values + A_df.values.T

    # Threshold and binarize
    A_bin = (A_sym >= threshold).astype(int)

    # Remove self-loops (optional, but matches your graph version)
    np.fill_diagonal(A_bin, 0)

    # Back to DataFrame with original labels
    A_bin_df = pd.DataFrame(A_bin, index=A_df.index, columns=A_df.columns)

    return A_bin_df

def plot_binary_adj_heatmap(A_bin, threshold=None, title="Binary Adjacency Matrix"):
    """
    Visualize a binary adjacency matrix as a heatmap.
    
    Parameters
    ----------
    A_bin : pandas DataFrame
        Binary adjacency matrix.
    threshold : int or float, optional
        Threshold used to create the binary matrix.
        If provided, it is appended to the title.
    title : str
        Base title for the plot.
    """

    # If threshold is supplied, append it to the title
    if threshold is not None:
        full_title = f"{title} (threshold = {threshold})"
    else:
        full_title = title

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        A_bin,
        cmap="Blues",
        linewidths=0.5,
        linecolor='gray',
        cbar=True,
        square=True,
        annot=False,
        fmt="d"
    )

    plt.title(full_title, fontsize=16)
    plt.xlabel("Target Category")
    plt.ylabel("Source Category")
    plt.tight_layout()
    plt.show()

    
def cluster_vs_threshold_plot(adj, thresholds):    
    
    cc_df = None  # will hold clustering for all nodes across densities
    
    for thr in thresholds:
        # 1) threshold + symmetrize + binarize → binary undirected adjacency (DataFrame)
        A_bin = binarize_adjacency_df(adj, threshold=thr)
    
        # 2) build an undirected graph from the binary adjacency
        G = nx.from_pandas_adjacency(A_bin)
    
        # skip if graph has no edges
        if G.number_of_edges() == 0:
            continue
    
        # 3) compute edge density (undirected)
        dens = nx.density(G)  # = 2m / (n*(n-1))
    
        # 4) local clustering coefficient for each node
        cl = nx.clustering(G)         # dict: node -> C_i
        s = pd.Series(cl, name=dens)  # use density as column name
    
        # 5) collect in a dataframe: rows = nodes, cols = densities
        if cc_df is None:
            cc_df = s.to_frame()
        else:
            cc_df = cc_df.join(s, how="outer")
    
    # sort columns by increasing edge density
    cc_df = cc_df.sort_index(axis=1)
    
    # ---- plot: clustering per node as function of edge density ----
    plt.figure(figsize=(8, 6))
    for node in cc_df.index:
        plt.plot(cc_df.columns, cc_df.loc[node], alpha=0.3)
    
    plt.xlabel("Edge density")
    plt.ylabel("Clustering coefficient")
    plt.title("Node-wise clustering coefficient vs edge density")
    plt.tight_layout()
    plt.show()

def ComputeC(adj1):
    """
    adj1: numpy array OR pandas DataFrame (binary, undirected adjacency)
    returns: numpy array of clustering coefficients (node order = matrix order)
    """
    if isinstance(adj1, pd.DataFrame):
        A = adj1.to_numpy().astype(int)
    else:
        A = np.asarray(adj1).astype(int)

    G = nx.convert_matrix.from_numpy_array(A)  # undirected graph
    clcoefs = nx.algorithms.cluster.clustering(G)
    return np.asarray(list(clcoefs.values()))

def real_vs_random_clustering(adj, thresholds, ComputeC, 
                                      n_random=20, verbose=True):
    """
    Compare clustering of real thresholded graphs vs random graphs.
    
    Parameters
    ----------
    adj : pandas DataFrame
        Weighted adjacency matrix (pre-symmetrized or not).
    thresholds : list of int
        Thresholds for binarizing the adjacency.
    ComputeC : function
        Function that computes clustering per node from adjacency matrix.
        Should return a 1D array of length N.
    n_random : int
        Number of random ER graphs to sample for each threshold.
    verbose : bool
        Print progress.
        
    Output
    ------
    Produces two plots:
        (1) Normalized clustering (real / random)
        (2) Random clustering vs density
    """
    
    N = adj.shape[0]
    T = len(thresholds)

    # Storage
    rho = np.zeros(T)          # edge density
    c_real = np.zeros((T, N))  # clustering of real graph
    c_rand = np.zeros((T, N))  # clustering of random graphs (mean)

    for ti, thr in enumerate(thresholds):


        # 1) Binarize adjacency using your helper
        A_bin = binarize_adjacency_df(adj, threshold=thr)
        G_real = nx.from_pandas_adjacency(A_bin)

        # skip empty graphs
        if G_real.number_of_edges() == 0:
            if verbose:
                print("  Skipping: graph has no edges")
            continue

        # edge density of real graph
        rho[ti] = nx.density(G_real)

        # adjacency matrix for ComputeC
        A_real = nx.to_numpy_array(G_real)
        c_real[ti, :] = ComputeC(A_real)

        # 2) Random graphs with same N and density
        c_rand_samples = np.zeros((n_random, N))
        for r in range(n_random):
            G_rand = nx.erdos_renyi_graph(N, rho[ti])
            A_rand = nx.to_numpy_array(G_rand)
            c_rand_samples[r, :] = ComputeC(A_rand)

        c_rand[ti, :] = c_rand_samples.mean(axis=0)

    # -------- NORMALIZED CLUSTERING (REAL / RANDOM) --------
    ratio = np.divide(c_real, c_rand, out=np.zeros_like(c_real), where=c_rand != 0)

    # -------- PLOT 1: NORMALIZED CLUSTERING VS EDGE DENSITY --------
    plt.figure(figsize=(8, 6))
    for node in range(N):
        plt.plot(rho, ratio[:, node], alpha=0.4)

    plt.axhline(1.0, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Edge Density")
    plt.ylabel("C_real / C_random")
    plt.title("Normalized Clustering Coefficient (Real / Random)")
    plt.tight_layout()
    plt.show()

    # -------- PLOT 2: RANDOM CLUSTERING VS EDGE DENSITY --------
    plt.figure(figsize=(8, 6))
    for node in range(N):
        plt.plot(rho, c_rand[:, node], alpha=0.4)

    plt.xlabel("Edge Density")
    plt.ylabel("Clustering Coefficient")
    plt.title("Clustering Coefficient for Random Graphs")
    plt.tight_layout()
    plt.show()

    return {
        "rho": rho,
        "c_real": c_real,
        "c_rand": c_rand,
        "ratio": ratio
    }

def node_removal_clustering(adj, threshold, ComputeC,
                            title_prefix="Category network"):
    """
    Study robustness of clustering under node removal.

    Parameters
    ----------
    adj : pandas DataFrame
        Weighted adjacency (e.g., hyperlink counts).
    threshold : int or float
        Threshold passed to `binarize_adjacency_df` to create a binary graph.
    ComputeC : function
        Function that takes a (k x k) numpy adjacency matrix and returns
        a 1D array of clustering values for each node.
    title_prefix : str
        Prefix for the plot title.

    Returns
    -------
    results : dict
        {
          "x": x,                          # number of removed nodes (1..N-1)
          "c_rem": c_rem,                  # random removal curve
          "c_rem_targ": c_rem_targ,        # targeted removal curve
          "threshold": threshold
        }
    """

    # --- 1. Build a single binarized undirected graph from your category adjacency ---
    A_bin_df = binarize_adjacency_df(adj, threshold=threshold)
    A0 = A_bin_df.to_numpy().astype(int)   # initial binary adjacency (N x N)
    N = A0.shape[0]

    # --- 2. Arrays to store node-averaged clustering as nodes are removed ---
    c_rem = np.zeros(N - 1)        # random node removal
    c_rem_targ = np.zeros(N - 1)   # targeted (highest-degree) node removal

    # Work on copies so we don't destroy A0
    adj_rand = A0.copy()
    adj_targ = A0.copy()

    # --- 3. Node removal loop ---
    for counter in range(1, N):  # after removing 1,2,...,N-1 nodes

        # ----- RANDOM NODE REMOVAL -----
        node = np.random.randint(0, adj_rand.shape[0])
        adj_rand = np.delete(adj_rand, node, axis=0)
        adj_rand = np.delete(adj_rand, node, axis=1)
        c_rem[counter - 1] = np.mean(ComputeC(adj_rand))

        # ----- TARGETED REMOVAL (HIGHEST DEGREE) -----
        # degree = sum of row (or column) in adjacency
        deg = adj_targ.sum(axis=0)
        node_t = np.argmax(deg)
        adj_targ = np.delete(adj_targ, node_t, axis=0)
        adj_targ = np.delete(adj_targ, node_t, axis=1)
        c_rem_targ[counter - 1] = np.mean(ComputeC(adj_targ))

    # --- 4. Plot results ---
    plt.figure(figsize=(8, 6))
    x = np.arange(1, N)  # number of removed nodes

    plt.plot(x, c_rem, label="Random removal")
    plt.plot(x, c_rem_targ, label="Targeted removal")

    plt.xlabel("Number of removed nodes", fontsize=12)
    plt.ylabel("Average clustering coefficient", fontsize=12)
    plt.title(
        f"Effect of node removal on clustering ({title_prefix}, thr={threshold})",
        fontsize=13,
    )
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "x": x,
        "c_rem": c_rem,
        "c_rem_targ": c_rem_targ,
        "threshold": threshold,
    }

import numpy as np

def node_removal_clustering(adj, threshold, ComputeC):
    """
    Perform random and targeted node-removal analysis on a binarized adjacency graph.
    This version returns all values so the user can generate their own plots.

    Parameters
    ----------
    adj : pandas DataFrame
        Weighted adjacency matrix.
    threshold : int or float
        Threshold for binarization.
    ComputeC : function
        Function that returns clustering coefficient per node for adjacency matrix.

    Returns
    -------
    results : dict
        {
          "x": number of removed nodes (array of length N-1),
          "c_random": clustering after random removal (length N-1),
          "c_targeted": clustering after targeted removal (length N-1),
          "threshold": threshold,
          "N": original number of nodes
        }
    """

    # --- 1. Create binary adjacency matrix ---
    A_bin_df = binarize_adjacency_df(adj, threshold=threshold)
    A0 = A_bin_df.to_numpy().astype(int)
    N = A0.shape[0]

    # --- 2. Storage arrays ---
    c_random = np.zeros(N - 1)
    c_targeted = np.zeros(N - 1)

    # Work on copies
    adj_rand = A0.copy()
    adj_targ = A0.copy()

    # --- 3. Node removal loop ---
    for i in range(1, N):     # remove 1,2,...,N-1 nodes

        # --- RANDOM REMOVAL ---
        node = np.random.randint(0, adj_rand.shape[0])
        adj_rand = np.delete(adj_rand, node, axis=0)
        adj_rand = np.delete(adj_rand, node, axis=1)
        c_random[i - 1] = np.mean(ComputeC(adj_rand))

        # --- TARGETED REMOVAL (HIGHEST DEGREE) ---
        deg = adj_targ.sum(axis=0)   # degree from adjacency
        node_t = np.argmax(deg)
        adj_targ = np.delete(adj_targ, node_t, axis=0)
        adj_targ = np.delete(adj_targ, node_t, axis=1)
        c_targeted[i - 1] = np.mean(ComputeC(adj_targ))

    # --- Return values for plotting ---
    return {
        "x": np.arange(1, N),
        "c_random": c_random,
        "c_targeted": c_targeted,
        "threshold": threshold,
        "N": N
    }

    import numpy as np
import networkx as nx
import pandas as pd

def prepare_node_removal_interactive(adj, threshold, ComputeC, rng_seed=0):
    """
    Prepare data for interactive node-removal visualization:
    - build graph from adj + threshold
    - compute targeted and random removal orders
    - precompute subgraphs at each removal step
    - compute clustering-vs-removal curves

    Parameters
    ----------
    adj : pandas DataFrame
        Weighted adjacency matrix.
    threshold : int or float
        Threshold for binarization.
    ComputeC : function
        Takes a numpy adjacency matrix and returns 1D array of clustering per node.
    rng_seed : int
        Seed for reproducible random removal order.

    Returns
    -------
    data : dict
        {
          "G": original graph,
          "nodes": list of node labels,
          "N": number of nodes,
          "pos": layout positions (dict),
          "subgraphs": {
              "targeted": [H_0, H_1, ..., H_{N-1}],
              "random":   [H_0, H_1, ..., H_{N-1}],
          },
          "x_vals": np.array of 0..N-1 removed nodes,
          "c_curve": {
              "targeted": np.array of length N,
              "random":   np.array of length N,
          }
        }
    """

    # 1) Build binary adjacency + graph
    A_bin_df = binarize_adjacency_df(adj, threshold=threshold)
    G = nx.from_pandas_adjacency(A_bin_df)
    nodes = list(G.nodes())
    N = len(nodes)

    # layout (fixed so nodes don't jump around)
    pos = nx.spring_layout(G, seed=0, k=5, iterations=200)

    # 2) Removal orders
    # Targeted: highest-degree first (on original G)
    deg = dict(G.degree())
    target_order = [n for n, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)]

    # Random: one random permutation of nodes
    rng = np.random.default_rng(rng_seed)
    random_order = nodes.copy()
    rng.shuffle(random_order)

    orders = {
        "targeted": target_order,
        "random": random_order,
    }

    # 3) Precompute subgraphs at each step
    subgraphs = {mode: [] for mode in orders.keys()}
    for mode, order in orders.items():
        for k in range(N):  # remove k nodes
            to_remove = set(order[:k])
            remaining = [n for n in nodes if n not in to_remove]
            H = G.subgraph(remaining).copy()
            subgraphs[mode].append(H)

    # 4) Clustering curves
    def avg_clustering(H):
        if H.number_of_nodes() == 0:
            return 0.0
        A = nx.to_numpy_array(H).astype(int)
        return ComputeC(A).mean()

    x_vals = np.arange(N)  # 0..N-1 removed nodes
    c_curve = {mode: np.zeros(N) for mode in orders.keys()}
    for mode in orders.keys():
        for k in range(N):
            H = subgraphs[mode][k]
            c_curve[mode][k] = avg_clustering(H)

    return {
        "G": G,
        "nodes": nodes,
        "N": N,
        "pos": pos,
        "subgraphs": subgraphs,
        "x_vals": x_vals,
        "c_curve": c_curve,
    }
