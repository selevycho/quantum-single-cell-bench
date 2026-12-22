"""Scoring and reporting shared by the experiments."""
import os

import numpy as np
import torch

from ..data import match
from ..metrics import c2st, parity_mmd, per_type_parities
from ..sim import draw_ops, parity
from ..train import bits_per_cell


def score(m, Xtr, ctr, Xho, cho, k, seed, gen, ops_eval, eval_samples, can_sample=True, has_nll=True):
    """held-out scores of one model (m = None: the training cells themselves, the reference a model can hope to reach).
    nll in bits per cell; mmd_w1/w2/w4 = parity MMD x1000 at ~1/2/4 genes per operator; c2st on samples."""
    n = Xho.shape[1]
    ge = torch.Generator().manual_seed(999)                                           # the same operators for every arm
    ops = {w: draw_ops(n, w, ops_eval, ge) for w in (1, 2, 4)}
    r = {}
    if m is None:
        both = np.r_[ctr.numpy(), cho.numpy()]
        is_ho = np.r_[np.zeros(len(ctr), bool), np.ones(len(cho), bool)]
        S = Xtr[torch.tensor(match(both, is_ho, ~is_ho, seed))]
        r["nll"] = np.nan
    else:
        S = m.sample(cho, gen) if can_sample else None
        r["nll"] = bits_per_cell(m, Xho, cho) if has_nll else np.nan
    for w, A in ops.items():
        if m is None:
            mc, vc = per_type_parities(Xtr, ctr, k, A)
        else:
            mc, vc = m.zexp(A)
            if mc is None:                                                             # no closed form: extra samples per type
                cc = torch.arange(k).repeat_interleave(eval_samples)
                Pm = parity(m.sample(cc, gen), A)
                mc = torch.stack([Pm[cc == j].mean(0) for j in range(k)])
                vc = (1 - mc ** 2) / (eval_samples - 1)
        r[f"mmd_w{w}"] = parity_mmd(Xho, cho, k, A, mc, vc)
    r["c2st"] = c2st(Xho.numpy(), S.numpy(), seed) if S is not None else np.nan
    return r, S


def hold_back(X, c, seed, on):
    """early stopping: the same 15 % of training cells held back for every arm"""
    if not on:
        return X, c, (None, None)
    vm = torch.rand(len(X), generator=torch.Generator().manual_seed(seed + 55)) < 0.15
    return X[~vm], c[~vm], (X[vm], c[vm])


def summarize(rows, cols, group=None, title=""):
    """print mean (± sd over seeds) per arm"""
    import pandas as pd

    df = pd.DataFrame(rows)
    if group is not None:
        df = df[df[group[0]] == group[1]]
    if df.empty:
        return
    cols = [x for x in cols if x in df.columns]
    g = df.groupby("arm", sort=False)[cols]
    s = g.mean().round(3)
    if df["seed"].nunique() > 1:
        sd = g.std().round(3)
        for col in cols:
            if col not in ("params", "lr", "train_s"):
                s[col] = s[col].map("{:+.3f}".format) + " ± " + sd[col].map("{:.3f}".format)
    print(f"\n--- {title}mean over seeds {sorted(df['seed'].unique().tolist())}")
    print(s.to_string())


def save(rows, a):
    import pandas as pd

    out = a.out or os.path.join("results", "raw", f"{a.mode}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nall numbers: {out}")
