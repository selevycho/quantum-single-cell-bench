"""Velocity networks for flow matching in a small PCA latent (the first experiment): a quantum circuit and its twins."""
import numpy as np
import torch
import torch.nn as nn

from ..sim import Sim, rot, ry


class MLP(nn.Module):
    def __init__(self, d, k, hidden):
        super().__init__()
        layers, w = [], d + 1 + k
        for h in hidden:
            layers += [nn.Linear(w, h), nn.SiLU()]
            w = h
        self.net = nn.Sequential(*layers, nn.Linear(w, d))

    def forward(self, z, t, c):
        return self.net(torch.cat([z, t[:, None], c], 1))


class Fourier(nn.Module):
    """classical twin of a data re-uploading circuit (such circuits compute truncated Fourier series of their inputs):
    trainable frequencies -> sin, cos -> linear"""

    def __init__(self, d, k, F):
        super().__init__()
        self.W = nn.Linear(d + 1 + k, F)
        self.out = nn.Linear(2 * F, d)

    def forward(self, z, t, c):
        u = self.W(torch.cat([z, t[:, None], c], 1))
        return self.out(torch.cat([torch.sin(u), torch.cos(u)], 1))


class QFlow(nn.Module):
    """linear -> angles -> [per-layer trainable scale/shift, RY re-uploading, Rot on each qubit, CNOT ring] x L
    -> <Z_i> and <Z_i Z_i+1> -> linear. entangle=False drops the CNOTs: a product state, classically trivial.
    Gate layout as PennyLane's AngleEmbedding(rotation="Y") + StronglyEntanglingLayers (checked in tests)."""

    def __init__(self, d, k, L, entangle=True, zz=True):
        super().__init__()
        self.d, self.L, self.ent, self.zzr = d, L, entangle, zz
        self.sim = Sim(d)
        self.pre = nn.Linear(d + 1 + k, d)
        self.scale = nn.Parameter(torch.ones(L, d))
        self.shift = nn.Parameter(torch.zeros(L, d))
        self.w = nn.Parameter(torch.randn(L, d, 3) * 0.1)
        self.post = nn.Linear(2 * d if zz else d, d)

    def forward(self, z, t, c):
        a = torch.tanh(self.pre(torch.cat([z, t[:, None], c], 1))) * np.pi
        s = self.sim.zero(len(z))
        for l in range(self.L):
            ang = a * self.scale[l] + self.shift[l]
            for q in range(self.d):                                                  # Rot(w) . RY(angle) as one 2x2 gate
                U = rot(self.w[l, q, 0], self.w[l, q, 1], self.w[l, q, 2]) @ ry(ang[:, q]).to(torch.complex64)
                s = self.sim.u1(s, U, q)
            if self.ent:
                r = l % max(1, self.d - 1) + 1
                for q in range(self.d):
                    s = self.sim.cnot(s, q, (q + r) % self.d)
        p = s.abs() ** 2
        f = [p @ self.sim.zsign] + ([p @ self.sim.zz] if self.zzr else [])
        return self.post(torch.cat(f, 1))
