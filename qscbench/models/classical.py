"""Classical models: baselines and the classical twins of every quantum model."""
import time

import numpy as np
import torch
import torch.nn as nn

from ..sim import table
from .base import Exact, Module, kmeans_bits, pair_energy, type_rates


class Bern(Exact):
    """independent on/off per gene and cell type: no correlations, the lower bar"""

    def __init__(self, n, k):
        self.n, self.k = n, k

    def fit(self, X, c):
        self.p = torch.stack([(X[c == j].sum(0) + 0.5) / ((c == j).sum() + 1.0) for j in range(self.k)])

    def nparams(self):
        return self.k * self.n

    def parameters(self):
        return []

    def logp(self, X, c):
        p = self.p[c]
        return (X * p.log() + (1 - X) * (1 - p).log()).sum(1)

    def sample(self, c, gen):
        return (torch.rand(len(c), self.n, generator=gen) < self.p[c]).float()

    def zexp(self, A):
        return _product_zexp(1 - 2 * self.p, A), None


def _product_zexp(m, A):
    """<Z_a> of independent genes with <Z_i> = m_i: the product over the genes in a, (k, ops); works for any n"""
    neg = torch.remainder(A @ (m < 0).float().T, 2)
    mag = torch.exp(A @ m.abs().clamp_min(1e-12).log().T)
    return ((1 - 2 * neg) * mag).T


class AR(nn.Module):
    """MADE: autoregressive network, one masked hidden layer + optional direct masked connections, conditioned on the
    cell type. Starts exactly at the independent model (same start as the circuits)."""

    def __init__(self, n, k, hidden, direct=True):
        super().__init__()
        self.n, self.k, self.direct = n, k, direct
        rng = np.random.default_rng(0)
        deg_h = rng.integers(1, max(2, n), hidden)
        deg_in = np.arange(1, n + 1)
        self.register_buffer("m1", torch.tensor((deg_h[:, None] >= deg_in[None, :]).astype(np.float32)))
        self.register_buffer("m2", torch.tensor((deg_in[:, None] > deg_h[None, :]).astype(np.float32)))
        self.register_buffer("md", torch.tril(torch.ones(n, n), -1))
        self.w1, self.w2 = nn.Linear(n, hidden), nn.Linear(hidden, n)
        self.wd = nn.Linear(n, n, bias=False)
        self.emb_h, self.emb_o = nn.Embedding(k, hidden), nn.Embedding(k, n)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def init_from(self, X, c):
        with torch.no_grad():
            p = type_rates(X, c, self.k)
            self.emb_o.weight.copy_(torch.log(p / (1 - p)))

    def nparams(self):
        """masked-out weights do not count"""
        return int(self.m1.sum() + self.n + self.m2.sum() + self.w1.out_features + (self.md.sum() if self.direct else 0)
                   + self.emb_h.weight.numel() + self.emb_o.weight.numel())

    def logits(self, X, c):
        h = nn.functional.silu(nn.functional.linear(X, self.w1.weight * self.m1, self.w1.bias) + self.emb_h(c))
        out = nn.functional.linear(h, self.w2.weight * self.m2, self.w2.bias) + self.emb_o(c)
        return out + nn.functional.linear(X, self.wd.weight * self.md) if self.direct else out

    def logp(self, X, c):
        with torch.no_grad():
            return -nn.functional.binary_cross_entropy_with_logits(self.logits(X, c), X, reduction="none").sum(1)

    def fit(self, X, c, steps, lr, val=(None, None)):
        from ..train import Keeper

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator().manual_seed(0)
        keep = Keeper(self, *val)
        t0 = time.time()
        for s in range(steps):
            i = torch.randint(0, len(X), (256,), generator=g)
            loss = nn.functional.binary_cross_entropy_with_logits(self.logits(X[i], c[i]), X[i], reduction="none").sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            keep.check(s)
        keep.restore()
        return time.time() - t0

    @torch.no_grad()
    def sample(self, c, gen):
        X = torch.zeros(len(c), self.n)
        for i in range(self.n):
            X[:, i] = (torch.rand(len(c), generator=gen) < torch.sigmoid(self.logits(X, c)[:, i])).float()
        return X

    def zexp(self, A):
        return None, None                                                            # estimated from samples


def ar_for(n, k, target):
    """hidden width (and whether to keep direct connections) so that the masked network has ~target parameters"""
    direct = n * (n - 1) / 2 < target / 2
    rest = target - n - k * n - (n * (n - 1) / 2 if direct else 0)
    return max(2, int(round(rest / (n + 1 + k)))), direct            # a masked hidden unit keeps ~n/2 in + n/2 out weights


class MoB(Exact):
    """mixture of L independent-gene components per cell type (latent class model): the classical twin of the
    incoherent hidden register. Likelihood, sampling and parities in closed form, so it works for any n."""

    def __init__(self, n, k, L):
        self.n, self.k, self.L = n, k, L

    def init_from(self, X, c):
        lg, mx = [], []
        for j in range(self.k):
            P, w = kmeans_bits(X[c == j], self.L)
            P = torch.cat([P, P[:1].expand(self.L - len(P), -1)]) if len(P) < self.L else P
            w = torch.cat([w, torch.full((self.L - len(w),), -30.0)]) if len(w) < self.L else w
            lg.append(torch.log(P / (1 - P)))
            mx.append(w)
        self.logit = torch.stack(lg).requires_grad_(True)                           # (k, L, n)
        self.mix = torch.stack(mx).requires_grad_(True)                             # (k, L)

    def nparams(self):
        return self.k * self.L * (self.n + 1)

    def parameters(self):
        return [self.logit, self.mix]

    def probs(self):
        T, out = table(self.n)[0], []
        for j in range(self.k):
            lp = T @ nn.functional.logsigmoid(self.logit[j]).T + (1 - T) @ nn.functional.logsigmoid(-self.logit[j]).T   # (N, L)
            out.append(torch.logsumexp(lp + torch.log_softmax(self.mix[j], 0), 1).exp())
        return torch.stack(out).clamp_min(1e-30)

    def _logp(self, X, c):
        lp = -nn.functional.binary_cross_entropy_with_logits(self.logit[c], X[:, None, :].expand(-1, self.L, -1),
                                                             reduction="none").sum(-1)
        return torch.logsumexp(lp + torch.log_softmax(self.mix[c], -1), -1)

    def fit(self, X, c, steps, lr, val=(None, None)):
        from ..train import Keeper

        opt = torch.optim.Adam([self.logit, self.mix], lr=lr)
        keep = Keeper(self, *val)
        t0 = time.time()
        for s in range(steps):
            loss = -self._logp(X, c).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            keep.check(s)
        keep.restore()
        return time.time() - t0

    def logp(self, X, c):
        with torch.no_grad():
            return self._logp(X, c)

    @torch.no_grad()
    def sample(self, c, gen):
        comp = torch.multinomial(torch.softmax(self.mix[c], -1), 1, generator=gen)[:, 0]
        return (torch.rand(len(c), self.n, generator=gen) < torch.sigmoid(self.logit[c, comp])).float()

    def zexp(self, A):
        with torch.no_grad():
            m = 1 - 2 * torch.sigmoid(self.logit)                                    # (k, L, n)
            return torch.stack([_product_zexp(m[j], A).T @ torch.softmax(self.mix[j], 0) for j in range(self.k)]), None


class MixIsing(Module):
    """mixture of L Ising (Boltzmann) models with shared couplings: the classical twin of the mixture IQP with the same
    structure and parameter count. p(x) = sum_l pi_l exp(h_l.s + sum_{i<j} J_ij s_i s_j) / Z_l, s = 1 - 2x.
    Normalised exactly by enumerating all 2^n profiles."""

    def __init__(self, n, k, L, pairs):
        super().__init__()
        self.n, self.k, self.L = n, k, L
        self.register_buffer("I", torch.tensor(pairs[:, 0]))
        self.register_buffer("J", torch.tensor(pairs[:, 1]))
        self.h = nn.Parameter(torch.zeros(k, L, n))
        self.Jp = nn.Parameter(torch.zeros(len(pairs)))
        self.mix = nn.Parameter(torch.zeros(k, L))

    def init_from(self, X, c):
        with torch.no_grad():
            for j in range(self.k):
                P, w = kmeans_bits(X[c == j], self.L)
                self.h[j, : len(P)] = torch.atanh((1 - 2 * P).clamp(-0.98, 0.98))
                self.mix[j] = -30.0
                self.mix[j, : len(P)] = w
            self.Jp.normal_(0, 0.01)

    def probs(self):
        S = table(self.n)[1]
        pair = pair_energy(S, self.I, self.J, self.Jp)
        out = []
        for j in range(self.k):
            E = self.h[j] @ S.T + pair                                               # (L, N) log-weights
            logp = E - torch.logsumexp(E, 1, keepdim=True)
            out.append(torch.logsumexp(logp + torch.log_softmax(self.mix[j], 0)[:, None], 0).exp())
        return torch.stack(out).clamp_min(1e-30)


class MPS(Module):
    """matrix-product-state Born machine with bond dimension D: trained classically, but it compiles to a sequential
    quantum circuit with log2(D) ancilla qubits. p(x) = (A1[x1] ... An[xn])^2 / Z, one left boundary vector per type."""

    def __init__(self, n, k, D):
        super().__init__()
        self.n, self.k, self.D = n, k, D
        dims = [D] * (n - 1) + [1]
        g = torch.Generator().manual_seed(0)
        self.A = nn.ParameterList([nn.Parameter(torch.randn(D, 2, dims[i], generator=g) * 0.1 + torch.eye(D, dims[i])[:, None, :])
                                   for i in range(n)])
        self.left = nn.Parameter(torch.randn(k, D, generator=g))

    def init_from(self, X, c):
        pass

    def probs(self):
        v = self.left[:, None, :]                                                    # (k, 1, D)
        for i in range(self.n):
            v = torch.einsum("kmd,dxe->kmxe", v, self.A[i]).reshape(self.k, -1, self.A[i].shape[2])
            v = v / v.norm(dim=(1, 2), keepdim=True)                                 # keep numbers finite (Born rule is scale-free)
        p = v[..., 0] ** 2
        return (p / p.sum(1, keepdim=True)).clamp_min(1e-30)


def mps_bond_for(n, k, target):
    D = 1
    while (n - 2) * 2 * (D + 1) ** 2 + 2 * (D + 1) + k * (D + 1) <= target:
        D += 1
    return D


class RBM(Module):
    """restricted Boltzmann machine with m hidden units: the classical twin of the gene-program IQP
    (visible-hidden couplings only). Exact likelihood by enumerating the visible profiles."""

    def __init__(self, n, m):
        super().__init__()
        self.n, self.m = n, m
        self.a = nn.Parameter(torch.zeros(n))
        self.bh = nn.Parameter(torch.zeros(m))
        self.W = nn.Parameter(torch.zeros(n, m))

    def init_from(self, X, c=None):
        with torch.no_grad():
            p = ((X.sum(0) + 0.5) / (len(X) + 1.0)).clamp(0.01, 0.99)
            self.a.copy_(torch.log(p / (1 - p)))
            self.W.normal_(0, 0.1)

    def free(self, T):
        """log of the unnormalised visible probability (hidden units summed out)"""
        return T @ self.a + nn.functional.softplus(self.bh + T @ self.W).sum(1) - self.m * np.log(2.0)

    def probs(self):
        return torch.softmax(self.free(table(self.n)[0]), 0)[None].clamp_min(1e-30)

    def post(self, X):
        """distribution over the 2^m hidden configurations for each cell (hidden units independent given x)"""
        T = table(self.m)[0]
        h = torch.sigmoid(self.bh + X @ self.W)
        return (T[None] * h[:, None].clamp_min(1e-12).log() + (1 - T[None]) * (1 - h[:, None]).clamp_min(1e-12).log()).sum(-1).exp()
