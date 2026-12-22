"""Experiment `flow` (the starting point): flow matching in a small PCA latent with a quantum velocity network.

The latent has as many dimensions as the circuit has qubits. Fair version: param-matched classical twins (an MLP and a
Fourier-feature network, which is what a re-uploading circuit computes), a no-entanglement circuit, an optional
learning-rate grid per arm. Score: c2st gap = c2st(held-out vs generated) - c2st(held-out vs real), in latent and genes.
"""
import numpy as np
import torch

from ..data import load, match, splits
from ..metrics import c2st
from ..models import MLP, Fourier, QFlow
from ..train import flow_sample, flow_val_loss, train_flow
from .common import save, summarize

DEFAULT_ARMS = ["gauss", "mlp_small", "mlp_match", "fourier", "quantum", "quantum_noent", "mlp"]


def add_args(p):
    p.add_argument("--qubits", type=int, default=8, help="latent dimension = qubits")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--sample-steps", type=int, default=40)
    p.add_argument("--lr-grid", type=float, nargs="*", default=None, help="try these learning rates on a short run, keep the best per arm")


def run(a):
    from sklearn.decomposition import PCA

    rows, d = [], a.qubits
    for cells in a.cells:
        X, lab, src = load(a.data, cells, a.hvg)
        held, fit, other = splits(len(X))
        names = np.unique(lab[fit | other])
        k = len(names)
        held &= np.isin(lab, names)
        onehot = (lab[:, None] == names[None, :]).astype(np.float32)
        print(f"\n=== flow: {len(X):,} cells ({fit.sum():,} for the PCAs, {other.sum():,} to train the generators, "
              f"{held.sum():,} held out), {X.shape[1]:,} genes, {k} types from {src}; latent {d} = qubits, {a.layers} circuit layers")
        mu = X[fit].mean(0)
        pca = PCA(d, random_state=0).fit(X[fit] - mu)
        L = pca.transform(X - mu)
        lm, ls = L[other].mean(0), L[other].std(0)
        Z = ((L - lm) / ls).astype(np.float32)
        resid_sd = (X[other] - mu - pca.inverse_transform(L[other])).std(0)
        ruler = PCA(min(30, X.shape[1] - 1), random_state=0).fit(X[fit] - mu)

        def decode(z, seed):
            r = np.random.default_rng(seed + 7)
            return pca.inverse_transform(z * ls + lm) + mu + r.normal(0, 1, (len(z), X.shape[1])) * resid_sd

        oi = np.flatnonzero(other)
        val = np.zeros(len(X), bool)
        val[np.random.default_rng(5).choice(oi, max(50, len(oi) // 7), replace=False)] = True
        Hz, Hx = Z[held], ruler.transform(X[held] - mu)
        qpar = sum(p_.numel() for p_ in QFlow(d, k, a.layers).parameters())
        m_in = d + 1 + k
        h_match = max(2, int(round((qpar - d) / (m_in + 1 + d))))
        F_match = max(2, int(round((qpar - d) / (m_in + 1 + 2 * d))))
        makers = {"mlp_small": lambda: MLP(d, k, [d]), "mlp_match": lambda: MLP(d, k, [h_match]), "fourier": lambda: Fourier(d, k, F_match),
                  "quantum": lambda: QFlow(d, k, a.layers), "quantum_noent": lambda: QFlow(d, k, a.layers, entangle=False),
                  "mlp": lambda: MLP(d, k, [128, 128])}
        Zt, Ct = torch.tensor(Z), torch.tensor(onehot)
        for seed in a.seeds:
            m = match(lab, held, other, seed)
            floor_lat = c2st(Hz, Z[m], seed)
            floor_gen = c2st(Hx, ruler.transform(X[m] - mu), seed)
            boot_gen = c2st(Hx, ruler.transform(decode(Z[m], seed) - mu), seed)
            print(f"   seed {seed}: floor latent {floor_lat:.3f} | genes: floor {floor_gen:.3f}, boot {boot_gen:.3f}")
            for arm in a.arms:
                t_train, n_par, lr = 0.0, 0, np.nan
                if arm == "gauss":                                                    # one Gaussian per cell type
                    r = np.random.default_rng(seed)
                    G = np.zeros((held.sum(), d))
                    for j, l in enumerate(lab[held]):
                        P = Z[other & (lab == l)]
                        G[j] = r.multivariate_normal(P.mean(0), np.cov(P.T) + 1e-6 * np.eye(d))
                else:
                    if arm not in makers:
                        raise ValueError(f"unknown arm {arm!r}; choose from gauss, {', '.join(makers)}")
                    tri = np.flatnonzero(other & ~val)
                    if a.lr_grid:
                        best = None
                        for lr_try in a.lr_grid:
                            net = makers[arm]()
                            train_flow(net, Zt[tri], Ct[tri], max(200, a.steps // 4), a.batch, lr_try, seed, False)
                            v = flow_val_loss(net, Zt[val], Ct[val])
                            best = (v, lr_try) if best is None or v < best[0] else best
                        lr = best[1]
                    else:
                        lr = 1e-3 if arm == "mlp" else 3e-3
                    torch.manual_seed(seed)
                    net = makers[arm]()
                    n_par = sum(p_.numel() for p_ in net.parameters())
                    print(f"   {arm}: {n_par:,} parameters, lr {lr:g}", flush=True)
                    t_train = train_flow(net, Zt[tri], Ct[tri], a.steps, a.batch, lr, seed, True)
                    G = flow_sample(net, Ct[held], d, a.sample_steps, seed)
                lat = c2st(Hz, G, seed)
                gen = c2st(Hx, ruler.transform(decode(G, seed) - mu), seed)
                rows.append(dict(cells=len(X), seed=seed, arm=arm, params=n_par, lr=lr, train_s=round(t_train, 1),
                                 gap_latent=lat - floor_lat, gap_genes=gen - floor_gen, boot_gap_genes=boot_gen - floor_gen))
                print(f"   {arm:<13s} latent gap {lat - floor_lat:+.3f}   genes gap {gen - floor_gen:+.3f}   (training {t_train:.0f}s)", flush=True)
        summarize(rows, ["params", "lr", "train_s", "gap_latent", "gap_genes"], ("cells", len(X)), f"{len(X):,} cells, ")
    save(rows, a)
