"""Experiment `donors`: the hidden register as the cell-type COMPOSITION of a donor (few-shot adaptation).

PBMC3k has a single donor, so pseudo-donors are built by drawing cells with donor-specific cell-type proportions
(Dirichlet around the global composition). Branches are learnt on training donors; for a new donor only the branch
weights (= the distribution of the hidden register) are re-fitted on --support cells (default 64) and the model is
scored on that donor's other cells, which were never seen in training. For every mixture:
    plain    training weights
    adapted  weights re-fitted on the support cells (MAP, the training weights count as --tau cells)
    copy     half model, half the empirical distribution of the support cells (memorising baseline)
"""
import numpy as np
import torch

from ..data import load, pick_genes
from ..sim import index_of
from ..train import adapt_weights, train_exact_nll
from .common import save, summarize
from .hidden import add_mixture_args, make

DEFAULT_ARMS = ["mob", "moising", "moiqp", "hmob", "hmoiqp"]


def add_args(p):
    p.add_argument("--genes", type=int, default=16)
    add_mixture_args(p)
    p.add_argument("--donors", type=int, default=40, help="training pseudo-donors")
    p.add_argument("--test-donors", type=int, default=10)
    p.add_argument("--cells-per-donor", type=int, default=300)
    p.add_argument("--support", type=int, default=64, help="cells seen from a new donor")
    p.add_argument("--query", type=int, default=300, help="cells of a new donor used for scoring")
    p.add_argument("--donor-alpha", type=float, default=1.0, help="lower = donors differ more in composition")
    p.add_argument("--tau", type=float, default=8.0, help="adaptation: the training composition counts as this many support cells")


def run(a):
    rows = []
    X, lab, src = load(a.data, 10 ** 9, a.hvg, 0)
    names = np.unique(lab)
    c = np.searchsorted(names, lab)
    Xb = (X > 0).astype(np.float32)
    glob = np.bincount(c, minlength=len(names)) / len(c)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        pool_tr = rng.random(len(X)) < 0.7                                           # cells of training donors
        genes = pick_genes(Xb, c, pool_tr, a.genes, weights=glob)
        G = Xb[:, genes]

        def donor(pool, ncell):
            pi = rng.dirichlet(a.donor_alpha * glob * len(names))
            cnt = rng.multinomial(ncell, pi)
            ids = np.concatenate([rng.choice(np.flatnonzero(pool & (c == j)), k, replace=True)
                                  for j, k in enumerate(cnt) if k > 0 and (pool & (c == j)).any()])
            return rng.permutation(ids)                                               # support and query share the composition

        train_ids = np.concatenate([donor(pool_tr, a.cells_per_donor) for _ in range(a.donors)])
        test = [donor(~pool_tr, a.support + a.query) for _ in range(a.test_donors)]
        Xtr = torch.tensor(G[train_ids])
        print(f"\n=== donors (seed {seed}): {a.donors} training pseudo-donors x {a.cells_per_donor} cells, {a.test_donors} new donors "
              f"({a.support} support + {a.query} query cells, never seen in training), composition ~ Dirichlet(alpha "
              f"{a.donor_alpha}); {len(genes)} genes as qubits; {len(names)} types from {src}", flush=True)
        for arm in a.arms:
            torch.manual_seed(seed)
            m = make(arm, len(genes), a)
            if not hasattr(m, "branch_logp"):
                print(f"   {arm:<10s} skipped (not a mixture: no branch weights to adapt)")
                continue
            m.init_from(Xtr)
            t = train_exact_nll(m, Xtr, None, a.steps, a.lr)
            w0 = m.weights().detach()
            with torch.no_grad():
                Pl = m.branch_logp().exp()                                            # (L, 2^n)
            res = {"plain": [], "adapted": [], "copy": []}
            for ids in test:
                Xs, Xq = torch.tensor(G[ids[: a.support]]), torch.tensor(G[ids[a.support:]])
                iq = index_of(Xq)
                pp = w0 @ Pl
                pa = adapt_weights(m, Xs, w0, a.tau) @ Pl
                emp = torch.bincount(index_of(Xs), minlength=Pl.shape[1]).float() / len(Xs)
                for key, pr in (("plain", pp), ("adapted", pa), ("copy", 0.5 * pp + 0.5 * emp)):
                    res[key].append(float(-pr[iq].clamp_min(1e-30).log().mean() / np.log(2)))
            diff = np.array(res["adapted"]) - np.array(res["plain"])
            r = dict(seed=seed, arm=arm, params=m.nparams(), train_s=round(t, 1),
                     **{f"nll_{key}": float(np.mean(v)) for key, v in res.items()},
                     gain_adapted=float(diff.mean()), adapted_better=int((diff < 0).sum()))
            rows.append(r)
            print(f"   {arm:<10s} params {r['params']:>5,}  query nll: plain {r['nll_plain']:.3f}  adapted {r['nll_adapted']:.3f}  "
                  f"copy {r['nll_copy']:.3f}  | adapted - plain {r['gain_adapted']:+.3f} (better for {r['adapted_better']}/{len(test)} "
                  f"donors)  ({t:.0f}s)", flush=True)
    summarize(rows, ["params", "nll_plain", "nll_adapted", "nll_copy", "gain_adapted", "adapted_better"], title="donors, ")
    save(rows, a)
