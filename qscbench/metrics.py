"""Scores: classifier two-sample test and an unbiased parity MMD.

Parity MMD. For 0/1 profiles, a Gaussian kernel on the Hamming distance satisfies
    MMD^2(p, q) = E_{a ~ Bernoulli(r)^n} [ (<Z_a>_p - <Z_a>_q)^2 ],   <Z_a>_p = E_{x~p} (-1)^{a.x},
with r = (1 - exp(-1/(2 sigma^2))) / 2 (checked in tests/test_sim.py). We draw parity operators a touching ~w genes
(w = 1, 2, 4: from single-gene rates to 4-gene interactions) and report the squared difference x1000 with the
sampling noise of both sides subtracted, so 0 means "as close as two samples of the same distribution".
"""
import numpy as np
import torch

from .sim import parity


def c2st(A, B, seed):
    """classifier two-sample test: best cross-validated AUC of a logistic regression and a gradient-boosted tree,
    folded to >= 0.5 (0.5 = the classifier cannot tell the two sets apart)"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.vstack([A, B]).astype(np.float32)
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = 0.0
    for clf in (make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
                HistGradientBoostingClassifier(max_iter=150, random_state=seed)):
        p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, p)
        best = max(best, auc, 1 - auc)
    return best


def per_type_parities(X, c, k, A):
    """mean parity per cell type and its sampling variance: (k, ops), (k, ops)"""
    P = parity(X, A)
    m = torch.stack([P[c == j].mean(0) if (c == j).any() else torch.zeros(len(A)) for j in range(k)])
    nc = torch.bincount(c, minlength=k).float()[:, None]
    return m, (1 - m ** 2) / (nc - 1).clamp_min(1)


def parity_mmd(Xho, cho, k, A, m_model, v_model):
    """unbiased parity MMD (x1000) between held-out cells and a model, mixed in the held-out cell-type proportions.
    m_model, v_model: (k, ops) model expectations and their estimation variance (0 / None if exact).
    The held-out cells are a fixed mix of types, so their noise is stratified by type."""
    pi = torch.bincount(cho, minlength=k).float() / len(cho)
    mh = parity(Xho, A).mean(0)
    mhc, vhc = per_type_parities(Xho, cho, k, A)
    vh = (pi[:, None] ** 2 * vhc).sum(0)
    mm = (pi[:, None] * m_model).sum(0)
    vm = (pi[:, None] ** 2 * v_model).sum(0) if v_model is not None else 0
    return float(((mh - mm) ** 2 - vh - vm).mean() * 1e3)
