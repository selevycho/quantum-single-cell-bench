"""Exact simulation tools in plain torch.

Everything here is exact (no shot noise) and small enough for a laptop: memory grows as 2^n.
Bit order follows PennyLane: wire 0 is the most significant bit of a basis index.
The state-vector simulator is checked against PennyLane in tests/test_sim.py.
"""
import numpy as np
import torch


def bits_table(n):
    """(2^n, n) table of 0/1: row i is the bit string of basis index i (wire 0 = most significant bit)."""
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int64)


_TABLES = {}


def table(n):
    """cached (T, S, w) for n bits: T = bits_table as float, S = 1 - 2T (spins), w = powers of two (bits -> index)."""
    if n not in _TABLES:
        T = torch.tensor(bits_table(n), dtype=torch.float32)
        _TABLES[n] = (T, 1 - 2 * T, torch.tensor(1 << (n - 1 - np.arange(n)), dtype=torch.float32))
    return _TABLES[n]


def index_of(X):
    """basis index of every 0/1 row of X (cells, n)"""
    return (X @ table(X.shape[1])[2]).long()


def fwht(x):
    """unnormalised fast Walsh-Hadamard transform along the last axis of a (B, 2^n) tensor (real or complex).
    For a distribution p over bit strings, fwht(p)[:, index_of(a)] = sum_x p(x) (-1)^{a.x} = <Z_a>."""
    B, N = x.shape
    h = 1
    while h < N:
        v = x.view(B, N // (2 * h), 2, h)
        x = torch.stack((v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]), 2).reshape(B, N)
        h *= 2
    return x


def parity(Xb, A):
    """(-1)^{x.a} for 0/1 matrices: (cells, n) x (ops, n) -> (cells, ops)"""
    return 1 - 2 * torch.remainder(Xb @ A.T, 2)


def draw_ops(n, w, n_ops, gen):
    """random parity operators (gene subsets): every gene enters with probability min(1/2, w/n), so ~w genes each"""
    return (torch.rand(n_ops, n, generator=gen) < min(0.5, w / n)).float()


class Sim:
    """batched state vector on n qubits: states are (B, 2^n) tensors"""

    def __init__(self, n):
        self.n, self.N = n, 2 ** n
        self.T = bits_table(n)
        self.zsign = torch.tensor(1 - 2 * self.T, dtype=torch.float32)                  # (N, n): <Z_i> = probs @ zsign
        self.zz = self.zsign * torch.roll(self.zsign, -1, 1)                             # ring Z_i Z_{i+1}
        self.cz = torch.tensor(np.where((self.T * np.roll(self.T, -1, 1)).sum(1) % 2 == 1, -1.0, 1.0),
                               dtype=torch.float32)                                     # diagonal of a CZ ring
        self._perm = {}

    def zero(self, B, dtype=torch.complex64):
        s = torch.zeros(B, self.N, dtype=dtype)
        s[:, 0] = 1
        return s

    def cnot(self, s, c, t):
        if (c, t) not in self._perm:
            T = self.T.copy()
            T[:, t] ^= T[:, c]
            self._perm[(c, t)] = torch.tensor((T * (1 << (self.n - 1 - np.arange(self.n)))).sum(1))
        return s[:, self._perm[(c, t)]]

    def u1(self, s, U, q):
        """apply a 2x2 gate U, shared (2, 2) or one per batch row (B, 2, 2), on wire q"""
        B = s.shape[0]
        v = s.view(B, 2 ** q, 2, 2 ** (self.n - q - 1))
        v = torch.einsum("bij,bajc->baic", U, v) if U.dim() == 3 else torch.einsum("ij,bajc->baic", U, v)
        return v.reshape(B, self.N)


def ry(th):
    c, s = torch.cos(th / 2), torch.sin(th / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rz(ph):
    e = torch.exp(torch.complex(torch.zeros_like(ph), -ph / 2))
    o = torch.zeros_like(e)
    return torch.stack([torch.stack([e, o], -1), torch.stack([o, e.conj()], -1)], -2)


def rot(phi, th, om):
    """PennyLane's Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)"""
    return rz(om) @ ry(th).to(torch.complex64) @ rz(phi)


def iqp_amplitudes(phase):
    """IQP circuit prod_g exp(i theta_g X_g)|0>: with phi(z) = sum_g theta_g (-1)^{g.z} (shape (B, 2^n)),
    the amplitudes are psi(x) = 2^{-n} sum_z (-1)^{x.z} exp(i phi(z)), i.e. one Walsh-Hadamard transform."""
    return fwht(torch.exp(torch.complex(torch.zeros_like(phase), phase))) / phase.shape[-1]
