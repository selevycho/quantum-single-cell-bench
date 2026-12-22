"""Shared behaviour of models whose full distribution over the 2^n gene on/off profiles can be written down."""
import numpy as np
import torch
import torch.nn as nn

from ..sim import fwht, index_of, table


class Exact:
    """mixin for models with `probs()` -> (k, 2^n): one distribution per cell type (k = 1: not told the type)"""

    k = 1

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    def logp(self, X, c=None):
        c = torch.zeros(len(X), dtype=torch.long) if c is None else c
        with torch.no_grad():
            return self.probs()[c, index_of(X)].log()

    @torch.no_grad()
    def sample(self, c, gen):
        P = self.probs()
        out = torch.empty(len(c), dtype=torch.long)
        for j in range(P.shape[0]):
            m = c == j
            if m.any():
                out[m] = torch.multinomial(P[j], int(m.sum()), replacement=True, generator=gen)
        return table(self.n)[0][out]

    def zexp(self, A):
        """<Z_a> per type for every operator a in A: exact, so no estimation variance"""
        with torch.no_grad():
            return fwht(self.probs())[:, index_of(A)], None


def type_rates(X, c, k):
    """smoothed detection rate of every gene per cell type, (k, n)"""
    return torch.stack([((X[c == j].sum(0) + 0.5) / ((c == j).sum() + 1.0)).clamp(0.01, 0.99) for j in range(k)])


def kmeans_bits(X, L, seed=0):
    """cluster 0/1 profiles into L groups: the common starting point of every mixture model (classical and quantum),
    so that mixtures differ only in what they learn on top of it. Returns rates (L', n) and log weights (L',)."""
    from sklearn.cluster import KMeans

    L = max(1, min(L, len(X)))
    lab = KMeans(L, n_init=4, random_state=seed).fit_predict(X.numpy())
    P = torch.stack([(X[torch.tensor(lab == l)].sum(0) + 0.5) / ((lab == l).sum() + 1.0) for l in range(L)]).clamp(0.01, 0.99)
    w = torch.tensor(np.bincount(lab, minlength=L) + 1.0, dtype=torch.float32)
    return P, (w / w.sum()).log()


def gate_matrix(n, pairs):
    """IQP generators: one row per gate, 1 on the genes it acts on (every single gene, then every pair)"""
    I, J = torch.tensor(pairs[:, 0]), torch.tensor(pairs[:, 1])
    G = torch.zeros(n + len(pairs), n)
    G[torch.arange(n), torch.arange(n)] = 1
    G[n + torch.arange(len(pairs)), I] = 1
    G[n + torch.arange(len(pairs)), J] = 1
    return G, I, J


def pair_energy(S, I, J, theta):
    """sum_{(i,j)} theta_ij s_i s_j for every spin row of S (N, n) -> (N,)"""
    n = S.shape[1]
    Th = torch.zeros(n, n)
    Th[I, J] = theta
    return ((S @ Th) * S).sum(-1)


def all_pairs(n):
    return np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64)


def pick_pairs(X, n, all_max, per_gene):
    """every gene pair up to `all_max` genes; above that, each gene's `per_gene` most correlated partners"""
    if n <= all_max:
        return all_pairs(n)
    C = np.nan_to_num(np.corrcoef(X.numpy().T))
    np.fill_diagonal(C, 0)
    top = np.argsort(-np.abs(C), 1)[:, :per_gene]
    return np.array(sorted({(min(i, j), max(i, j)) for i in range(n) for j in top[i]}), dtype=np.int64)


class Module(Exact, nn.Module):
    pass
