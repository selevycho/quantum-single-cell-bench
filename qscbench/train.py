"""Training loops shared by all experiments.

Every model with exact probabilities exposes `probs()` -> (k, 2^n) (one distribution per cell type; k = 1 when the model
is not told the type). The same loops therefore train quantum circuits and their classical twins, which is the point:
a difference between two arms can only come from the model, not from the recipe.
"""
import time

import numpy as np
import torch

from .sim import draw_ops, fwht, index_of, parity


class Keeper:
    """early stopping: every `every` steps measure the NLL of held-back training cells, keep the best parameters"""

    def __init__(self, model, Xv=None, cv=None, every=50):
        self.m, self.Xv, self.cv, self.every = model, Xv, cv, every
        self.best, self.state = float("inf"), None

    def check(self, s):
        if self.Xv is None or (s + 1) % self.every:
            return
        v = float(-self.m.logp(self.Xv, self.cv).mean())
        if v < self.best:
            self.best, self.state = v, [p.detach().clone() for p in self.m.parameters()]

    def restore(self):
        if self.state is not None:
            with torch.no_grad():
                for p, q in zip(self.m.parameters(), self.state):
                    p.copy_(q)


def _types(c, X):
    return torch.zeros(len(X), dtype=torch.long) if c is None else c


def _loop(model, steps, lr, loss_fn, val, after_step=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    keep = Keeper(model, *val)
    t0 = time.time()
    for s in range(steps):
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if after_step is not None:
            after_step()
        keep.check(s)
    keep.restore()
    return time.time() - t0


def train_exact_nll(model, X, c, steps, lr, val=(None, None)):
    """maximum likelihood with exact probabilities (models with an optional `penalty()` get it added)"""
    c = _types(c, X)
    ix = index_of(X)

    def loss():
        pen = model.penalty() / len(X) if hasattr(model, "penalty") else 0.0
        return -model.probs()[c, ix].log().mean() + pen

    return _loop(model, steps, lr, loss, val)


def train_exact_mmd(model, X, c, steps, lr, n_ops, gen, val=(None, None), adaptive=False, pool=4096, lr_adv=0.05):
    """parity MMD (see metrics.py) for any model with exact probabilities: <Z_a> for all a at once by one Walsh-Hadamard
    transform. This is the loss moiqp_mmd is trained with, so classical twins can be trained the same way.

    adaptive: a fixed pool of gene subsets; an adversary puts weight on the subsets the model gets most wrong (half of the
    weight always stays uniform) and the model minimises the weighted error (unconditional models only)."""
    c = _types(c, X)
    n, k = model.n, model.k
    wts = torch.bincount(c, minlength=k).float() / len(c)
    if adaptive:
        P = torch.cat([draw_ops(n, w, pool // 4, gen) for w in (1, 2, 3, 4)])
        P = P[P.sum(1) > 0]
        ipool, dpool = index_of(P), parity(X, P).mean(0)
        psi = torch.zeros(len(P), requires_grad=True)
        adv = torch.optim.Adam([psi], lr=lr_adv)
        err_box = {}

        def loss():
            err = (dpool - fwht(model.probs())[0, ipool]) ** 2
            err_box["err"] = err.detach()
            return ((0.5 / len(P) + 0.5 * torch.softmax(psi, 0)).detach() * err).sum()

        def adversary():
            gain = -(0.5 * torch.softmax(psi, 0) * err_box["err"]).sum()
            adv.zero_grad()
            gain.backward()
            adv.step()

        return _loop(model, steps, lr, loss, val, adversary)

    def loss():
        A = torch.cat([draw_ops(n, w, n_ops, gen) for w in (1, 2, 4)])
        Pd = parity(X, A)
        data = torch.stack([Pd[c == j].mean(0) if (c == j).any() else torch.zeros(len(A)) for j in range(k)])
        mod = fwht(model.probs())[:, index_of(A)]
        return (wts[:, None] * (data - mod) ** 2).sum(0).mean()

    return _loop(model, steps, lr, loss, val)


def train_iqp_mmd(model, X, c, steps, lr, n_ops, nz, gen, val=(None, None)):
    """the scalable way ("train on classical, deploy on quantum"): the same MMD, but the circuit's <Z_a> come from the
    Monte-Carlo formula of the IQP model, which never builds the 2^n state, so any number of genes works.
    Early stopping needs exact likelihoods, so it is only used when the model is exact."""
    c = _types(c, X)
    wts = torch.bincount(c, minlength=model.k).float() / len(c)

    def loss():
        A = torch.cat([draw_ops(model.n, w, n_ops, gen) for w in (1, 2, 4)])
        Pd = parity(X, A)
        data = torch.stack([Pd[c == j].mean(0) for j in range(model.k)])
        return (wts[:, None] * (data - model.zexp_mc(A, nz, gen)) ** 2).sum(0).mean()

    return _loop(model, steps, lr, loss, val if model.exact else (None, None))


def adapt_weights(model, Xs, w0, tau, iters=30):
    """MAP re-fit of a mixture's branch weights (the hidden-register distribution) on a few support cells by EM;
    the training weights act as a Dirichlet prior worth `tau` cells"""
    with torch.no_grad():
        Pl = model.branch_logp()[:, index_of(Xs)].exp()                         # (L, cells)
        w = w0.clone()
        for _ in range(iters):
            r = w[:, None] * Pl
            r = r / r.sum(0, keepdim=True).clamp_min(1e-30)
            w = r.sum(1) + tau * w0
            w = w / w.sum()
        return w


# ------------------------------------------------------------------------------------------------- flow matching
def train_flow(net, Z, C, steps, batch, lr, seed, log):
    """rectified flow / conditional flow matching: regress the straight-line velocity z1 - z0"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for s in range(steps):
        i = torch.randint(0, len(Z), (batch,), generator=g)
        z1, c = Z[i], C[i]
        z0 = torch.randn(z1.shape, generator=g)
        t = torch.rand(batch, generator=g)
        loss = ((net((1 - t[:, None]) * z0 + t[:, None] * z1, t, c) - (z1 - z0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if log and (s + 1) % max(1, steps // 4) == 0:
            print(f"      step {s + 1:>5}/{steps}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    return time.time() - t0


@torch.no_grad()
def flow_val_loss(net, Z, C):
    g = torch.Generator().manual_seed(77)
    z0 = torch.randn(Z.shape, generator=g)
    t = torch.rand(len(Z), generator=g)
    return float(((net((1 - t[:, None]) * z0 + t[:, None] * Z, t, C) - (Z - z0)) ** 2).mean())


@torch.no_grad()
def flow_sample(net, C, d, n_steps, seed):
    """Euler integration of the learnt velocity from Gaussian noise"""
    g = torch.Generator().manual_seed(seed + 1000)
    z = torch.randn((len(C), d), generator=g)
    for s in range(n_steps):
        z = z + net(z, torch.full((len(C),), s / n_steps), C) / n_steps
    return z.numpy()


def bits_per_cell(model, X, c=None):
    return float(-model.logp(X, _types(c, X)).mean() / np.log(2))
