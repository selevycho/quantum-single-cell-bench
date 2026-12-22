"""Experiment `prior`: a binary code of the whole cell + a quantum prior over the code + a classical decoder.

A classical autoencoder squeezes each cell (2,000 genes) into --nbits on/off bits (plus the cell type). The models of
the `bits` experiment learn the distribution of these codes; the shared decoder turns sampled codes back into cells.
The only thing that differs between arms is the prior over the code.
Scores: code nll and code mmd, plus c2st in gene space reported as gap = c2st - floor (floor = real vs real cells).
"""
import time

import numpy as np
import torch
import torch.nn as nn

from ..data import load, match, splits
from ..metrics import c2st
from .bits import add_binary_args, run_binary
from .common import save, summarize

DEFAULT_ARMS = ["train", "bern", "ar_match", "ar", "iqp_nll", "iqp_mmd", "qcbm"]


def add_args(p):
    p.add_argument("--nbits", type=int, default=14, help="code length = qubits")
    p.add_argument("--steps-ae", type=int, default=4000)
    add_binary_args(p)


class BinAE(nn.Module):
    """autoencoder with a binary bottleneck (straight-through estimator) and a type-conditioned decoder"""

    def __init__(self, g, k, nb, h=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(g, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, nb))
        self.dec = nn.Sequential(nn.Linear(nb + k, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, g))
        self.k = k

    def code(self, x, noise=0.0):
        z = self.enc(x)
        if noise:
            z = z + noise * torch.randn_like(z)
        soft = torch.sigmoid(z)
        return (soft > 0.5).float() + soft - soft.detach()

    def decode(self, b, c):
        return self.dec(torch.cat([b, nn.functional.one_hot(c, self.k).float()], 1))


def run(a):
    from sklearn.decomposition import PCA

    rows = []
    for cells in a.cells:
        X, lab, src = load(a.data, cells, a.hvg)
        held, fit, other = splits(len(X))
        names = np.unique(lab[fit | other])
        k = len(names)
        c = torch.tensor(np.searchsorted(names, lab))
        mu = X[fit].mean(0)
        Xt = torch.tensor(X - mu)
        print(f"\n=== prior: {len(X):,} cells ({fit.sum():,} to train the autoencoder, {other.sum():,} to train the priors, "
              f"{held.sum():,} held out), {X.shape[1]:,} genes, {k} types from {src}; code of {a.nbits} bits (= qubits)")
        torch.manual_seed(0)
        ae = BinAE(X.shape[1], k, a.nbits)
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
        fi = torch.tensor(np.flatnonzero(fit))
        g = torch.Generator().manual_seed(0)
        t0 = time.time()
        for s in range(a.steps_ae):
            i = fi[torch.randint(0, len(fi), (256,), generator=g)]
            loss = ((ae.decode(ae.code(Xt[i], noise=1.0), c[i]) - Xt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (s + 1) % max(1, a.steps_ae // 4) == 0:
                print(f"      autoencoder step {s + 1:>5}/{a.steps_ae}  reconstruction mse {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
        oi, ho = torch.tensor(np.flatnonzero(other)), torch.tensor(np.flatnonzero(held))
        with torch.no_grad():
            B = ae.code(Xt).detach()
            resid_sd = (Xt[oi] - ae.decode(B[oi], c[oi])).std(0)
        print(f"      share of cells with each bit on: {np.round(B[oi].mean(0).numpy(), 2).tolist()}")
        ruler = PCA(min(30, X.shape[1] - 1), random_state=0).fit(X[fit] - mu)
        Hx = ruler.transform(X[held] - mu)

        def decode_cells(b, cc, seed):
            gg = torch.Generator().manual_seed(seed + 7)
            with torch.no_grad():
                return (ae.decode(b, cc) + torch.randn(len(b), X.shape[1], generator=gg) * resid_sd).numpy()

        for seed in a.seeds:
            m = match(lab, held, other, seed)
            floor = c2st(Hx, ruler.transform(X[m] - mu), seed)
            boot = c2st(Hx, ruler.transform(decode_cells(B[m], c[m], seed)), seed)
            print(f"   seed {seed}: genes floor {floor:.3f}, boot (real codes + decoder) {boot:.3f}  -> boot gap {boot - floor:+.3f}")

            def extra(arm, S, sd):
                if S is None:
                    return {"gap_genes": np.nan}
                return {"gap_genes": c2st(Hx, ruler.transform(decode_cells(S, c[ho], sd)), sd) - floor}

            for r in run_binary(a.arms, B[oi], c[oi], B[ho], c[ho], k, a, seed, f"{len(X)}c", extra):
                r.update(cells=len(X), boot_gap_genes=boot - floor)
                rows.append(r)
        summarize(rows, ["params", "train_s", "nll", "mmd_w1", "mmd_w2", "mmd_w4", "gap_genes"], ("cells", len(X)), f"{len(X):,} cells, ")
    save(rows, a)
