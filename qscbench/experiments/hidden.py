"""Experiment `hidden`: extensions of the hidden-qubit idea, each quantum model next to its classical twin.

Genes as qubits, and the models are NOT told the cell type: hidden qubits must discover it.

    hidden register               quantum      classical twin(s)
    incoherent (plain mixture)    moiqp        mob, moising
    coherent (post-selected)      cmoiqp       sqmob, sqising    (squared mixtures with signed weights)
    gene programs                 piqp         rbm               (visible-hidden couplings only)
    hierarchical                  hmoiqp       hmob, hmoising    (--lineages x --subtypes branches)
    adaptive-kernel MMD           moiqp_amd    mob_amd, moising_amd
                                  *_mmd        the same with the plain MMD loss

Scores: held-out nll (bits/cell), parity mmd (x1000), c2st, and ari / nmi: does the hidden outcome that best explains
a held-out cell match its (unseen) cell type?
"""
import numpy as np
import torch

from ..data import load, pick_genes, splits
from ..models import RBM, Coherent, Mix, ProgramIQP
from ..train import train_exact_mmd, train_exact_nll
from .common import hold_back, save, score, summarize

DEFAULT_ARMS = ["train", "mob", "moising", "moiqp", "sqmob", "sqising", "cmoiqp", "rbm", "piqp",
                "hmob", "hmoising", "hmoiqp", "mob_amd", "moising_amd", "moiqp_amd"]


def add_args(p):
    p.add_argument("--genes", type=int, default=16)
    p.add_argument("--early-stop", action="store_true")
    add_mixture_args(p)
    p.add_argument("--ops", type=int, default=256, help="MMD training: parity operators per kernel width per step")
    p.add_argument("--pool", type=int, default=4096, help="adaptive MMD: gene subsets the adversary can weight")
    p.add_argument("--lr-adv", type=float, default=0.05)
    p.add_argument("--ops-eval", type=int, default=2000)


def add_mixture_args(p):
    p.add_argument("--mix", type=int, default=8, help="branches of the flat mixtures (8 = 3 hidden qubits)")
    p.add_argument("--lineages", type=int, default=3)
    p.add_argument("--subtypes", type=int, default=3)
    p.add_argument("--delta-l2", type=float, default=1.0, help="hierarchy: pull of a subtype towards its lineage")
    p.add_argument("--programs", type=int, default=4, help="piqp / rbm: hidden units = gene programs")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=0.02)


def make(arm, n, a):
    L, L1, L2 = a.mix, a.lineages, a.subtypes
    parent = np.repeat(np.arange(L1), L2)
    makers = {"mob": lambda: Mix("bern", n, L), "moising": lambda: Mix("ising", n, L), "moiqp": lambda: Mix("iqp", n, L),
              "hmob": lambda: Mix("bern", n, L1 * L2, parent, True, a.delta_l2),
              "hmoising": lambda: Mix("ising", n, L1 * L2, parent, True, a.delta_l2),
              "hmoiqp": lambda: Mix("iqp", n, L1 * L2, parent, True, a.delta_l2),
              "sqmob": lambda: Coherent(Mix("bern", n, L)), "sqising": lambda: Coherent(Mix("ising", n, L)),
              "cmoiqp": lambda: Coherent(Mix("iqp", n, L)),
              "piqp": lambda: ProgramIQP(n, a.programs), "rbm": lambda: RBM(n, a.programs)}
    key = arm.replace("_amd", "").replace("_mmd", "")
    if key not in makers:
        raise ValueError(f"unknown arm {arm!r}; choose from train, {', '.join(makers)} (+ _mmd / _amd)")
    return makers[key]()


def branch_agreement(m, Xho, yho):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    if not hasattr(m, "post"):
        return np.nan, np.nan
    with torch.no_grad():
        br = m.post(Xho).argmax(1).numpy()
    return adjusted_rand_score(yho, br), normalized_mutual_info_score(yho, br)


def run(a):
    rows = []
    for cells in a.cells:
        for seed in a.seeds:
            ds = seed if a.vary_split else 0
            X, lab, src = load(a.data, cells, a.hvg, ds)
            held, fit, other = splits(len(X), ds)
            tr = fit | other
            names = np.unique(lab[tr])
            c = np.searchsorted(names, lab)
            Xb = (X > 0).astype(np.float32)
            genes = pick_genes(Xb, c, tr, a.genes)
            Xtr, Xho = torch.tensor(Xb[tr][:, genes]), torch.tensor(Xb[held][:, genes])
            ctr, cho = torch.zeros(len(Xtr), dtype=torch.long), torch.zeros(len(Xho), dtype=torch.long)
            print(f"\n=== hidden: {len(X):,} cells ({tr.sum():,} train, {held.sum():,} held out), {len(names)} types from {src} "
                  f"(not given to the models), {len(genes)} genes as qubits; data seed {ds}", flush=True)
            Xfit, cfit, val = hold_back(Xtr, ctr, seed, a.early_stop)
            for arm in a.arms:
                gen = torch.Generator().manual_seed(seed)
                torch.manual_seed(seed)
                t, m, npar = 0.0, None, 0
                if arm != "train":
                    m = make(arm, len(genes), a)
                    m.init_from(Xfit)
                    npar = m.nparams()
                    if arm.endswith(("_amd", "_mmd")):
                        t = train_exact_mmd(m, Xfit, cfit, a.steps, a.lr, a.ops, gen, val, adaptive=arm.endswith("_amd"),
                                            pool=a.pool, lr_adv=a.lr_adv)
                    else:
                        t = train_exact_nll(m, Xfit, cfit, a.steps, a.lr, val)
                r = dict(cells=len(X), seed=seed, arm=arm, params=npar, train_s=round(t, 1))
                r.update(score(m, Xtr, ctr, Xho, cho, 1, seed, gen, a.ops_eval, 0)[0])
                r["ari"], r["nmi"] = branch_agreement(m, Xho, lab[held]) if m is not None else (np.nan, np.nan)
                rows.append(r)
                print(f"   {arm:<12s} params {npar:>6,}  nll {r['nll']:7.3f}  mmd_w1 {r['mmd_w1']:+7.3f}  w2 {r['mmd_w2']:+7.3f}  "
                      f"w4 {r['mmd_w4']:+7.3f}  c2st {r['c2st']:.3f}  ari {r['ari']:.2f}  nmi {r['nmi']:.2f}  ({t:.0f}s)", flush=True)
        summarize(rows, ["params", "train_s", "nll", "mmd_w1", "mmd_w2", "mmd_w4", "c2st", "ari", "nmi"],
                  ("cells", len(X)), f"{len(X):,} cells, ")
    save(rows, a)
