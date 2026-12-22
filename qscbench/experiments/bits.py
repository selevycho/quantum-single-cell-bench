"""Experiment `bits`: genes as qubits.

Each cell becomes the on/off profile of n marker genes (1 = detected). A Born machine, a circuit whose measurement
distribution is the model, learns p(profile | cell type), or p(profile) with --uncond. Every quantum arm has a
classical arm with the same structure, parameter budget or training loss next to it.
"""
import numpy as np
import torch

from ..data import load, pick_genes, splits
from ..models import AR, IQP, MPS, QCBM, Bern, MixIQP, MixIsing, MoB, ar_for, mps_bond_for, pick_pairs
from ..train import train_exact_mmd, train_exact_nll, train_iqp_mmd
from .common import hold_back, save, score, summarize

ARMS = {
    "train": "the training cells themselves (reference: how close a model can get)",
    "bern": "independent on/off per gene and type (no correlations; lower bar)",
    "ar_match": "MADE autoregressive network with as many parameters as iqp",
    "ar": "the same, wide (strong classical reference)",
    "iqp_nll": "IQP circuit (1- and 2-gene X-rotations) trained by exact likelihood",
    "iqp_mmd": "the same circuit trained by parity MMD with the Monte-Carlo formula (any number of genes)",
    "qcbm": "generic layered circuit (RY + CZ ring) trained by exact likelihood (n <= 16)",
    "mob": "classical mixture of --mix independent-gene components (latent class model)",
    "mob_match": "the same with as many parameters as moiqp",
    "mob_mmd": "mob trained with the same MMD loss as moiqp_mmd",
    "moising": "classical mixture of Ising models with shared couplings: the structural twin of moiqp",
    "moising_mmd": "moising trained with the same MMD loss as moiqp_mmd",
    "moiqp_nll": "IQP with log2(--mix) hidden qubits = mixture of IQP branches with shared couplings, exact likelihood",
    "moiqp_mmd": "the same trained by parity MMD (scales to many genes)",
    "mps": "matrix-product-state Born machine (classically trained; compiles to a sequential circuit with ancillas)",
}
DEFAULT_ARMS = ["train", "bern", "ar_match", "ar", "mob", "mob_match", "moising", "iqp_nll", "moiqp_nll", "moiqp_mmd", "mps"]
NEEDS_EXACT = {"iqp_nll", "moiqp_nll", "mps", "moising", "moising_mmd", "mob_mmd"}


def add_args(p):
    p.add_argument("--genes", type=int, default=16, help="number of genes = qubits")
    p.add_argument("--pick", choices=["markers", "entropy"], default="markers")
    p.add_argument("--uncond", action="store_true", help="do not give the cell type to the models (they must learn the mixture)")
    add_binary_args(p)


def add_binary_args(p):
    p.add_argument("--early-stop", action="store_true", help="hold back 15%% of training cells, keep each model at its best NLL on them")
    p.add_argument("--exact-max", type=int, default=18, help="largest n simulated exactly (memory ~ 2^n)")
    p.add_argument("--pairs-all-max", type=int, default=40, help="up to this n every gene pair gets a coupling; above, the top correlated partners")
    p.add_argument("--pairs-per-gene", type=int, default=6)
    p.add_argument("--qcbm-layers", type=int, default=6)
    p.add_argument("--mix", type=int, default=8, help="mixture branches (moiqp: log2 of it = hidden qubits)")
    p.add_argument("--mix-own-pairs", action="store_true", help="moiqp: every branch gets its own gene-pair couplings")
    p.add_argument("--mps-bond", type=int, default=0, help="mps bond dimension (0 = as many parameters as iqp)")
    p.add_argument("--steps-q", type=int, default=1500, help="training steps of circuits and mixtures")
    p.add_argument("--lr-q", type=float, default=0.02)
    p.add_argument("--steps-ar", type=int, default=3000)
    p.add_argument("--lr-ar", type=float, default=3e-3)
    p.add_argument("--ar-hidden", type=int, default=128)
    p.add_argument("--ops", type=int, default=256, help="MMD training: parity operators per kernel width per step")
    p.add_argument("--nz", type=int, default=256, help="MMD training: Monte-Carlo samples of the IQP formula per step")
    p.add_argument("--ops-eval", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=4000)


def build(arm, n, k, pairs, exact, a, iqp_par):
    if arm == "bern":
        return Bern(n, k)
    if arm in ("ar", "ar_match"):
        return AR(n, k, a.ar_hidden) if arm == "ar" else AR(n, k, *ar_for(n, k, iqp_par))
    if arm in ("iqp_nll", "iqp_mmd"):
        return IQP(n, k, pairs, exact)
    if arm == "qcbm":
        return QCBM(n, k, a.qcbm_layers)
    if arm in ("mob", "mob_mmd"):
        return MoB(n, k, a.mix)
    if arm == "mob_match":                                                            # as many parameters as moiqp
        return MoB(n, k, max(1, int(round((k * a.mix * (n + 1) + len(pairs)) / (k * (n + 1))))))
    if arm in ("moiqp_nll", "moiqp_mmd"):
        return MixIQP(n, k, a.mix, pairs, exact, a.mix_own_pairs)
    if arm == "mps":
        return MPS(n, k, a.mps_bond or mps_bond_for(n, k, iqp_par))
    if arm in ("moising", "moising_mmd"):
        return MixIsing(n, k, a.mix, pairs)
    raise ValueError(f"unknown arm {arm!r}; choose from {', '.join(ARMS)}")


def fit(arm, m, Xfit, cfit, Xtr, ctr, val, a, gen):
    if arm == "bern":
        m.fit(Xtr, ctr)
        return 0.0
    if arm.startswith("ar"):
        return m.fit(Xfit, cfit, a.steps_ar, a.lr_ar, val)
    if arm in ("mob", "mob_match"):
        return m.fit(Xfit, cfit, a.steps_q, a.lr_q, val)
    if arm in ("iqp_nll", "qcbm", "moiqp_nll", "mps", "moising"):
        return train_exact_nll(m, Xfit, cfit, a.steps_q, a.lr_q, val)
    if arm in ("mob_mmd", "moising_mmd"):
        return train_exact_mmd(m, Xfit, cfit, a.steps_q, a.lr_q, a.ops, gen, val)
    if arm in ("iqp_mmd", "moiqp_mmd"):
        return train_iqp_mmd(m, Xfit, cfit, a.steps_q, a.lr_q, a.ops, a.nz, gen, val)
    raise ValueError(arm)


def run_binary(arms, Xtr, ctr, Xho, cho, k, a, seed, tag, extra_eval=None):
    """fit every arm on (Xtr, ctr), score on held-out (Xho, cho); returns one dict per arm"""
    n = Xtr.shape[1]
    gen = torch.Generator().manual_seed(seed)
    exact = n <= a.exact_max
    pairs = pick_pairs(Xtr, n, a.pairs_all_max, a.pairs_per_gene)
    Xfit, cfit, val = hold_back(Xtr, ctr, seed, a.early_stop)
    iqp_par = (k + 1) * (n + len(pairs))
    rows = []
    for arm in arms:
        if (arm in NEEDS_EXACT and not exact) or (arm == "qcbm" and n > 16):
            print(f"   {arm:<11s} skipped (needs exact simulation: {n} qubits)")
            continue
        torch.manual_seed(seed)
        t, m, npar = 0.0, None, 0
        if arm != "train":
            m = build(arm, n, k, pairs, exact, a, iqp_par)
            if hasattr(m, "init_from"):
                m.init_from(Xfit, cfit)
            npar = m.nparams()
            t = fit(arm, m, Xfit, cfit, Xtr, ctr, val, a, gen)
        circuit_only_mc = arm in ("iqp_mmd", "iqp_nll", "moiqp_mmd", "moiqp_nll") and not exact
        r = dict(tag=tag, seed=seed, arm=arm, n=n, params=npar, train_s=round(t, 1))
        sc, S = score(m, Xtr, ctr, Xho, cho, k, seed, gen, a.ops_eval, a.eval_samples,
                      can_sample=not circuit_only_mc, has_nll=not circuit_only_mc)
        r.update(sc)
        if extra_eval is not None:
            r.update(extra_eval(arm, S, seed))
        rows.append(r)
        print(f"   {arm:<11s} params {npar:>7,}  nll {r['nll']:7.3f}  mmd_w1 {r['mmd_w1']:+7.3f}  w2 {r['mmd_w2']:+7.3f}  "
              f"w4 {r['mmd_w4']:+7.3f}  c2st {r['c2st']:.3f}"
              + "".join(f"  {kk} {vv:+.3f}" for kk, vv in r.items() if kk.startswith("gap_")) + f"  ({t:.0f}s)", flush=True)
    return rows


def run(a):
    rows = []
    for cells in a.cells:
        for seed in a.seeds:
            ds = seed if a.vary_split else 0                                         # data seed: subsample + split + genes
            X, lab, src = load(a.data, cells, a.hvg, ds)
            held, fit_, other = splits(len(X), ds)
            tr = fit_ | other
            names = np.unique(lab[tr])
            k = len(names)
            c = np.searchsorted(names, lab)
            Xb = (X > 0).astype(np.float32)
            genes = pick_genes(Xb, c, tr, a.genes, a.pick)
            ctype = np.zeros_like(c) if a.uncond else c
            if seed == a.seeds[0] or a.vary_split:
                print(f"\n=== bits: {len(X):,} cells ({tr.sum():,} train, {held.sum():,} held out), {k} types from {src}; "
                      f"{len(genes)} genes as qubits (picked by {a.pick}), mean detection {Xb[tr][:, genes].mean():.2f}; "
                      + ("UNCONDITIONAL: the models are not told the cell type" if a.uncond else "conditioned on the cell type")
                      + (f"; data seed {ds}" if a.vary_split else ""), flush=True)
            Xtr, Xho = torch.tensor(Xb[tr][:, genes]), torch.tensor(Xb[held][:, genes])
            ctr, cho = torch.tensor(ctype[tr]), torch.tensor(ctype[held])
            for r in run_binary(a.arms, Xtr, ctr, Xho, cho, 1 if a.uncond else k, a, seed, f"{len(X)}c"):
                r["cells"] = len(X)
                rows.append(r)
        summarize(rows, ["params", "train_s", "nll", "mmd_w1", "mmd_w2", "mmd_w4", "c2st"], ("cells", len(X)), f"{len(X):,} cells, ")
    save(rows, a)
