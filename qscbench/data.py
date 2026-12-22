"""Loading an .h5ad file, binarising genes, picking genes, splitting cells."""
import numpy as np


def load(path, cells, hvg, sub_seed=0):
    """read an AnnData file -> (log-normalised expression (cells, genes) float32, cell-type labels, label source).

    Raw counts are normalised to 10^4 per cell and log1p-transformed; only the `hvg` most variable genes are kept;
    `cells` cells are drawn at random with `sub_seed` (all cells if `cells` >= the number of cells).
    Labels come from the first of cell_type / celltype / cell_types / louvain / leiden, else from k-means;
    types with fewer than 20 cells are merged into "other"."""
    import anndata as ad
    import scipy.sparse as sp

    a = ad.read_h5ad(path)
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    if X.min() < 0 and a.raw is not None:                                    # scaled .X: take the log values in .raw
        X = a.raw.X.toarray() if sp.issparse(a.raw.X) else np.asarray(a.raw.X)
    X = X.astype(np.float64)
    head = X[: min(200, len(X))]
    if np.allclose(head, np.round(head)) and X.max() > 30:                    # raw counts
        X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
    if X.shape[1] > hvg:
        X = X[:, np.argsort(-X.var(0))[:hvg]]
    rng = np.random.default_rng(sub_seed)
    idx = np.sort(rng.choice(len(X), min(cells, len(X)), replace=False))
    X = X[idx]
    lab = None
    for col in ("cell_type", "celltype", "cell_types", "louvain", "leiden"):
        if col in a.obs.columns:
            lab, src = a.obs[col].astype(str).to_numpy()[idx], f"column '{col}'"
            break
    if lab is None:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA

        P = PCA(min(30, X.shape[1] - 1), random_state=0).fit_transform(X - X.mean(0))
        lab, src = KMeans(8, n_init=10, random_state=0).fit_predict(P).astype(str), "k-means (8 clusters; no cell type column)"
    names, cnt = np.unique(lab, return_counts=True)
    rare = set(names[cnt < 20])
    lab = np.array([("other" if l in rare else l) for l in lab])
    return X.astype(np.float32), lab, src


def splits(n, seed=0):
    """30 % held out; the rest split in half (fit / other: e.g. autoencoder vs prior, or PCA vs generator)"""
    held = np.random.default_rng(seed).random(n) < 0.3
    fit = ~held & (np.random.default_rng(seed + 1).random(n) < 0.5)
    return held, fit, ~held & ~fit


def match(lab, held, pool_mask, seed):
    """one pool cell with the same label per held-out cell, no cell twice while the pool lasts"""
    r = np.random.default_rng(seed + 3)
    hl = lab[held]
    out = np.empty(len(hl), np.int64)
    for l in np.unique(hl):
        pool = r.permutation(np.flatnonzero(pool_mask & (lab == l)))
        want = np.flatnonzero(hl == l)
        out[want] = np.resize(pool, len(want))
    return out


def pick_genes(Xb, c, mask, n_genes, how="markers", weights=None):
    """choose the genes that become qubits, using only the cells in `mask`.
    markers: detection rate differs most between cell types (weighted between-type variance), detected in 5-95 % of cells.
    entropy: most uncertain on/off genes."""
    p = Xb[mask].mean(0)
    if how == "entropy":
        score = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    else:
        k = int(c.max()) + 1
        pc = np.stack([Xb[mask & (c == j)].mean(0) if (mask & (c == j)).any() else p for j in range(k)])
        wt = np.bincount(c[mask], minlength=k) / mask.sum() if weights is None else weights
        score = (wt[:, None] * (pc - p) ** 2).sum(0) * ((p > 0.05) & (p < 0.95))
    return np.sort(np.argsort(-score)[:n_genes])
