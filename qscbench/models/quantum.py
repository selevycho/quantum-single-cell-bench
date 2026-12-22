"""Quantum circuit models (Born machines): each qubit is one gene, measuring 1 = the gene is detected in the cell.

IQP circuits are products of commuting X-rotations, prod_g exp(i theta_g X_g)|0>. Their exact probabilities take one
Walsh-Hadamard transform (n up to ~20 on a laptop), and their parity expectations <Z_a> have a Monte-Carlo formula that
never builds the state (Van den Nest 2011), which is what makes MMD training scale to many qubits
(Recio-Armengol et al. 2025, "train on classical, deploy on quantum"):
    <Z_a> = E_{z ~ uniform{0,1}^n} cos( sum_g 2 theta_g [g.a odd] (-1)^{g.z} ).
"""
import numpy as np
import torch
import torch.nn as nn

from ..sim import Sim, index_of, iqp_amplitudes, ry, table
from .base import Exact, Module, gate_matrix, kmeans_bits, pair_energy, type_rates


def _mc_cos(G, A, thetas, nz, gen):
    """Monte-Carlo IQP formula for several parameter vectors at once: list of (gates,) -> list of (nz, ops)"""
    odd = torch.remainder(G @ A.T, 2)                                                # (gates, ops)
    Z = (torch.rand(nz, G.shape[1], generator=gen) < 0.5).float()
    sg = 1 - 2 * torch.remainder(Z @ G.T, 2)                                         # (nz, gates)
    return [torch.cos(sg @ (2 * th[:, None] * odd)) for th in thetas]


class IQP(Module):
    """|psi_c> = prod_g exp(i theta_{c,g} X_g)|0>; gates: every single gene + gene pairs; theta_c = shared + type offset.
    Exact probabilities for n <= exact_max, the Monte-Carlo <Z_a> formula for any n."""

    def __init__(self, n, k, pairs, exact):
        super().__init__()
        self.n, self.k, self.exact = n, k, exact
        G, I, J = gate_matrix(n, pairs)
        self.register_buffer("G", G)
        self.register_buffer("I", I)
        self.register_buffer("J", J)
        self.th = nn.Parameter(torch.zeros(len(G)))
        self.dth = nn.Parameter(torch.zeros(k, len(G)))

    def init_from(self, X, c):
        """start exactly at the independent model: <Z_i> = cos(2 theta_i) = 1 - 2 p_i, couplings 0"""
        with torch.no_grad():
            base = torch.arccos(1 - 2 * ((X.sum(0) + 0.5) / (len(X) + 1)).clamp(0.01, 0.99)) / 2
            self.th[: self.n] = base
            self.dth[:, : self.n] = torch.arccos(1 - 2 * type_rates(X, c, self.k)) / 2 - base

    def theta(self):
        return self.th[None] + self.dth                                              # (k, gates)

    def probs(self):
        S, n, th = table(self.n)[1], self.n, self.theta()
        phase = torch.stack([th[j, :n] @ S.T + pair_energy(S, self.I, self.J, th[j, n:]) for j in range(self.k)])
        return (iqp_amplitudes(phase).abs() ** 2).clamp_min(1e-30)

    def zexp_mc(self, A, nz, gen, var=False):
        cs = _mc_cos(self.G, A, list(self.theta()), nz, gen)
        m = torch.stack([x.mean(0) for x in cs])
        return (m, torch.stack([x.var(0) / nz for x in cs])) if var else m

    def zexp(self, A, nz=8192):
        if self.exact:
            return Exact.zexp(self, A)
        with torch.no_grad():
            return self.zexp_mc(A, nz, torch.Generator().manual_seed(123), var=True)


class QCBM(Module):
    """generic layered Born machine: L layers of RY on every qubit + a CZ ring, a final RY layer;
    the first layer gets an angle offset per cell type"""

    def __init__(self, n, k, layers):
        super().__init__()
        self.n, self.k, self.L = n, k, layers
        self.sim = Sim(n)
        self.th = nn.Parameter(torch.randn(layers + 1, n) * 0.05)
        self.dth = nn.Parameter(torch.zeros(k, n))

    def init_from(self, X, c):
        with torch.no_grad():
            self.dth.copy_(2 * torch.arcsin(type_rates(X, c, self.k).sqrt()))
            self.th[0] = 0

    def probs(self):
        s = torch.zeros(self.k, self.sim.N)
        s[:, 0] = 1
        for l in range(self.L + 1):
            ang = self.th[l][None].expand(self.k, -1) + (self.dth if l == 0 else 0)
            for q in range(self.n):
                s = self.sim.u1(s, ry(ang[:, q]), q)
            if l < self.L:
                s = s * self.sim.cz
        return (s ** 2).clamp_min(1e-30)


class MixIQP(Module):
    """IQP circuit with hidden qubits: log2(L) extra qubits select one of L IQP branches and are then ignored, so the
    gene distribution is a mixture of L IQP distributions (an "incoherent" hidden register). Each branch has its own
    single-gene rotations; gene-pair couplings are shared (or one set per branch with own_pairs).
    Starts exactly at the classical mixture of independent genes found by k-means, then learns couplings."""

    def __init__(self, n, k, L, pairs, exact, own_pairs=False):
        super().__init__()
        self.n, self.k, self.L, self.exact = n, k, L, exact
        G, I, J = gate_matrix(n, pairs)
        self.register_buffer("G", G)
        self.register_buffer("I", I)
        self.register_buffer("J", J)
        self.th1 = nn.Parameter(torch.zeros(k, L, n))
        self.thp = nn.Parameter(torch.zeros(L if own_pairs else 1, len(pairs)))
        self.mix = nn.Parameter(torch.zeros(k, L))

    def init_from(self, X, c):
        with torch.no_grad():
            for j in range(self.k):
                P, w = kmeans_bits(X[c == j], self.L)
                self.th1[j, : len(P)] = torch.arccos(1 - 2 * P) / 2
                self.mix[j] = -30.0
                self.mix[j, : len(P)] = w
            self.thp.normal_(0, 0.01)

    def branch_theta(self, j, l):
        return torch.cat([self.th1[j, l], self.thp[l if len(self.thp) > 1 else 0]])

    def probs(self):
        S = table(self.n)[1]
        pair = torch.stack([pair_energy(S, self.I, self.J, t) for t in self.thp])    # (1 or L, N)
        pair = pair.expand(self.L, -1) if len(pair) == 1 else pair
        out = [torch.softmax(self.mix[j], 0) @ (iqp_amplitudes(self.th1[j] @ S.T + pair).abs() ** 2) for j in range(self.k)]
        return torch.stack(out).clamp_min(1e-30)

    def zexp_mc(self, A, nz, gen, var=False):
        odd = torch.remainder(self.G @ A.T, 2)
        Z = (torch.rand(nz, self.n, generator=gen) < 0.5).float()
        sg = 1 - 2 * torch.remainder(Z @ self.G.T, 2)
        ms, vs = [], []
        for j in range(self.k):
            wl = torch.softmax(self.mix[j], 0)
            cs = sum(wl[l] * torch.cos(sg @ (2 * self.branch_theta(j, l)[:, None] * odd)) for l in range(self.L))
            ms.append(cs.mean(0))
            vs.append(cs.var(0) / nz)
        return (torch.stack(ms), torch.stack(vs)) if var else torch.stack(ms)

    zexp = IQP.zexp


class ProgramIQP(Module):
    """IQP on n visible + m hidden qubits; gates: every single qubit + every visible-hidden pair (bipartite, like an RBM).
    The hidden qubits are measured and dropped: p(x) = sum_h |<x,h|psi>|^2. One hidden qubit = one "gene program".
    Simulates n + m qubits."""

    def __init__(self, n, m):
        super().__init__()
        self.n, self.m = n, m
        self.t1 = nn.Parameter(torch.zeros(n + m))
        self.W = nn.Parameter(torch.zeros(n, m))

    def init_from(self, X, c=None):
        with torch.no_grad():
            p = ((X.sum(0) + 0.5) / (len(X) + 1.0)).clamp(0.01, 0.99)
            self.t1[: self.n] = torch.arccos(1 - 2 * p) / 2
            self.t1[self.n:] = np.pi / 4
            self.W.normal_(0, 0.1)

    def joint(self):
        S = table(self.n + self.m)[1]
        ph = S @ self.t1 + ((S[:, : self.n] @ self.W) * S[:, self.n:]).sum(1)
        return (iqp_amplitudes(ph[None])[0].abs() ** 2).reshape(2 ** self.n, 2 ** self.m)

    def probs(self):
        return self.joint().sum(1)[None].clamp_min(1e-30)

    def post(self, X):
        J = self.joint()[index_of(X)]
        return J / J.sum(1, keepdim=True).clamp_min(1e-30)

