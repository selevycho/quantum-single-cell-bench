"""Unconditional mixtures over gene on/off profiles: the hidden-register experiments.

Every quantum variant has a classical twin with the same structure:

    hidden register         quantum                classical twin
    incoherent (plain)      Mix("iqp")             Mix("bern"), Mix("ising")
    hierarchical            Mix("iqp", parent)     Mix("bern"/"ising", parent)
    coherent                Coherent(Mix("iqp"))   Coherent(Mix("bern"/"ising"))  = squared ("subtractive") mixtures

A note on the coherent case. Rotating only the hidden register and then ignoring it cannot change the gene
distribution: tracing out a register undoes any unitary applied to it alone (tests/test_physics.py checks this).
Branches can only interfere if some hidden outcomes are kept and the rest discarded (post-selection), which is what
`Coherent` models: p(x) = sum_k |sum_l M_kl a_l(x)|^2 / Z.
"""
import numpy as np
import torch
import torch.nn as nn

from ..sim import index_of, iqp_amplitudes, table
from .base import Module, all_pairs, kmeans_bits, pair_energy


class Mix(Module):
    """p(x) = sum_l pi_l p_l(x) with branch kind bern (independent genes) | ising (pair couplings) | iqp (IQP circuit).
    parent: optional lineage of every branch -> single-gene parameters = lineage + small branch offset (hierarchy),
    with an L2 pull `delta_l2` of each branch towards its lineage and optionally one coupling set per lineage."""

    def __init__(self, kind, n, L, parent=None, per_lineage_pairs=False, delta_l2=0.0):
        super().__init__()
        self.kind, self.n, self.L = kind, n, L
        self.parent = None if parent is None else torch.tensor(parent)
        if parent is None:
            self.th1 = nn.Parameter(torch.zeros(L, n))
        else:
            self.base = nn.Parameter(torch.zeros(int(max(parent)) + 1, n))
            self.delta = nn.Parameter(torch.zeros(L, n))
        self.delta_l2 = delta_l2
        pr = all_pairs(n)
        self.register_buffer("I", torch.tensor(pr[:, 0]))
        self.register_buffer("J", torch.tensor(pr[:, 1]))
        self.group = torch.zeros(L, dtype=torch.long) if not per_lineage_pairs or parent is None else torch.tensor(parent)
        self.thp = nn.Parameter(torch.zeros(int(self.group.max()) + 1, len(pr))) if kind != "bern" else None
        self.mix = nn.Parameter(torch.zeros(L))

    def singles(self):
        return self.th1 if self.parent is None else self.base[self.parent] + self.delta

    def penalty(self):
        return self.delta_l2 * (self.delta ** 2).sum() if self.parent is not None else 0.0

    def to_param(self, P):
        """single-gene parameter that gives detection rate P on its own"""
        if self.kind == "bern":
            return torch.log(P / (1 - P))
        if self.kind == "ising":
            return torch.atanh((1 - 2 * P).clamp(-0.98, 0.98))
        return torch.arccos(1 - 2 * P) / 2

    def init_from(self, X, c=None):
        """k-means start = a mixture of independent genes (two-level k-means for the hierarchy)"""
        with torch.no_grad():
            self.mix.fill_(-30.0)
            if self.parent is None:
                P, w = kmeans_bits(X, self.L)
                self.th1[: len(P)] = self.to_param(P)
                self.mix[: len(P)] = w
            else:
                from sklearn.cluster import KMeans

                L1 = int(self.parent.max()) + 1
                top = KMeans(L1, n_init=4, random_state=0).fit_predict(X.numpy())
                for a in range(L1):
                    Xa = X[torch.tensor(top == a)]
                    self.base[a] = self.to_param(((Xa.sum(0) + 0.5) / (len(Xa) + 1.0)).clamp(0.01, 0.99)[None])[0]
                    kids = torch.nonzero(self.parent == a)[:, 0]
                    P, w = kmeans_bits(Xa, len(kids))
                    for j, l in enumerate(kids[: len(P)]):
                        self.delta[l] = self.to_param(P[j:j + 1])[0] - self.base[a]
                        self.mix[l] = w[j] + np.log(len(Xa) / len(X))
            if self.thp is not None:
                self.thp.normal_(0, 0.01)

    def pair_phase(self):
        S = table(self.n)[1]
        return torch.stack([pair_energy(S, self.I, self.J, t) for t in self.thp])[self.group]     # (L, N)

    def branch_logp(self):
        T, S, _ = table(self.n)
        th = self.singles()
        if self.kind == "bern":
            return nn.functional.logsigmoid(th) @ T.T + nn.functional.logsigmoid(-th) @ (1 - T).T
        if self.kind == "ising":
            E = th @ S.T + self.pair_phase()
            return E - torch.logsumexp(E, 1, keepdim=True)
        return (self.branch_amp().abs() ** 2).clamp_min(1e-30).log()

    def branch_amp(self):
        """amplitudes of every branch: complex IQP amplitudes, or the square root of a classical branch distribution"""
        if self.kind == "iqp":
            return iqp_amplitudes(self.singles() @ table(self.n)[1].T + self.pair_phase())
        return (0.5 * self.branch_logp()).exp()

    def weights(self):
        return torch.softmax(self.mix, 0)

    def probs(self):
        return torch.logsumexp(self.branch_logp() + torch.log_softmax(self.mix, 0)[:, None], 0).exp()[None].clamp_min(1e-30)

    def post(self, X, w=None):
        """branch responsibilities of cells: which hidden-register outcome explains each cell"""
        lp = self.branch_logp()[:, index_of(X)] + (torch.log_softmax(self.mix, 0) if w is None else w.log())[:, None]
        return torch.softmax(lp, 0).T


class Coherent(Module):
    """p(x) = sum_k | sum_l M_kl a_l(x) |^2 / Z.
    iqp base: a_l = complex IQP amplitudes, M complex = branches prepared coherently on the hidden register, a rotation
    of the hidden register, and post-selection on its outcomes. bern / ising base (classical twin): a_l = sqrt of the
    branch distribution, M real = a squared mixture with signed weights (Loconte et al. 2024).
    Both start at M = diag(sqrt(pi)), which is exactly the plain mixture."""

    def __init__(self, base):
        super().__init__()
        self.b, self.n, self.L = base, base.n, base.L
        self.Mr = nn.Parameter(torch.zeros(base.L, base.L))
        self.Mi = nn.Parameter(torch.zeros(base.L, base.L)) if base.kind == "iqp" else None

    def nparams(self):
        return super().nparams() - self.b.mix.numel()                               # the base weights are not used

    def init_from(self, X, c=None):
        self.b.init_from(X)
        with torch.no_grad():
            self.Mr.copy_(torch.diag(self.b.weights().sqrt()))

    def mixed(self):
        a = self.b.branch_amp()                                                      # (L, N)
        return (torch.complex(self.Mr, self.Mi) if self.Mi is not None else self.Mr) @ a

    def probs(self):
        p = (self.mixed().abs() ** 2).sum(0)
        return (p / p.sum())[None].clamp_min(1e-30)

    def post(self, X):
        q = (self.mixed().abs() ** 2)[:, index_of(X)]
        return (q / q.sum(0, keepdim=True).clamp_min(1e-30)).T
