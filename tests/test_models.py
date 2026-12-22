"""Every model is a proper distribution, and its shortcuts (closed forms, Monte-Carlo formula) agree with brute force."""
import numpy as np
import pytest
import torch

from qscbench.models import AR, IQP, MPS, QCBM, RBM, Bern, Coherent, Mix, MixIQP, MixIsing, MoB, ProgramIQP, pick_pairs
from qscbench.sim import draw_ops, fwht, index_of, parity, table

N, K = 5, 2


@pytest.fixture(scope="module")
def data():
    g = torch.Generator().manual_seed(0)
    c = (torch.rand(300, generator=g) < 0.4).long()
    rates = torch.tensor([[0.8, 0.2, 0.6, 0.1, 0.5], [0.1, 0.9, 0.3, 0.7, 0.5]])
    X = (torch.rand(300, N, generator=g) < rates[c]).float()
    X[:, 4] = X[:, 0]                                                        # one strong gene-gene correlation
    return X, c


def conditional_models(X, c):
    pairs = pick_pairs(X, N, 40, 6)
    ms = {"iqp": IQP(N, K, pairs, True), "qcbm": QCBM(N, K, 2), "moiqp": MixIQP(N, K, 3, pairs, True),
          "moiqp_own": MixIQP(N, K, 3, pairs, True, own_pairs=True), "moising": MixIsing(N, K, 3, pairs),
          "mps": MPS(N, K, 3), "mob": MoB(N, K, 3)}
    for m in ms.values():
        m.init_from(X, c)
    with torch.no_grad():                                                    # move away from the start
        for name, m in ms.items():
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return ms


def unconditional_models(X):
    parent = np.repeat(np.arange(2), 2)
    ms = {"mob": Mix("bern", N, 4), "moising": Mix("ising", N, 4), "moiqp": Mix("iqp", N, 4),
          "hmob": Mix("bern", N, 4, parent, True, 1.0), "hmoiqp": Mix("iqp", N, 4, parent, True, 1.0),
          "sqmob": Coherent(Mix("bern", N, 4)), "cmoiqp": Coherent(Mix("iqp", N, 4)),
          "piqp": ProgramIQP(N, 2), "rbm": RBM(N, 2)}
    for m in ms.values():
        m.init_from(X)
    with torch.no_grad():
        for m in ms.values():
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return ms


def test_conditional_models_normalise_and_agree(data):
    X, c = data
    A = table(N)[0]
    for name, m in conditional_models(X, c).items():
        P = m.probs().detach()
        assert P.shape == (K, 2 ** N), name
        assert torch.allclose(P.sum(1), torch.ones(K), atol=1e-4), name
        assert torch.allclose(m.logp(X, c), P[c, index_of(X)].log(), atol=1e-4), name
        mc, _ = m.zexp(A)
        assert torch.allclose(mc, P @ parity(A, A), atol=1e-4), name
        S = m.sample(c[:50], torch.Generator().manual_seed(1))
        assert S.shape == (50, N) and set(S.unique().tolist()) <= {0.0, 1.0}, name


def test_unconditional_models_normalise(data):
    X, _ = data
    for name, m in unconditional_models(X).items():
        P = m.probs().detach()
        assert P.shape == (1, 2 ** N) and abs(float(P.sum()) - 1) < 1e-4, name
        if hasattr(m, "post"):
            post = m.post(X[:20]).detach()
            assert torch.allclose(post.sum(1), torch.ones(20), atol=1e-4), name


def test_bern_closed_form(data):
    X, c = data
    m = Bern(N, K)
    m.fit(X, c)
    T = table(N)[0]
    P = torch.stack([m.logp(T, torch.full((2 ** N,), j)).exp() for j in range(K)])
    assert torch.allclose(P.sum(1), torch.ones(K), atol=1e-5)
    assert torch.allclose(m.zexp(T)[0], P @ parity(T, T), atol=1e-5)


def test_ar_is_normalised(data):
    X, c = data
    m = AR(N, K, 16)
    m.init_from(X, c)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    T = table(N)[0]
    for j in range(K):
        assert abs(float(m.logp(T, torch.full((2 ** N,), j)).exp().sum()) - 1) < 1e-4


def test_iqp_starts_at_the_independent_model(data):
    X, c = data
    m = IQP(N, K, pick_pairs(X, N, 40, 6), True)
    m.init_from(X, c)
    with torch.no_grad():
        m.th[N:] = 0
    rates = torch.stack([((X[c == j].sum(0) + 0.5) / ((c == j).sum() + 1.0)).clamp(0.01, 0.99) for j in range(K)])
    T = table(N)[0]
    indep = torch.stack([(T * r.log() + (1 - T) * (1 - r).log()).sum(1).exp() for r in rates])
    assert torch.allclose(m.probs().detach(), indep, atol=1e-5)


@pytest.mark.parametrize("cls", ["iqp", "moiqp"])
def test_monte_carlo_parities_match_exact(data, cls):
    X, c = data
    pairs = pick_pairs(X, N, 40, 6)
    m = IQP(N, K, pairs, True) if cls == "iqp" else MixIQP(N, K, 3, pairs, True)
    m.init_from(X, c)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.2 * torch.randn_like(p))
    A = draw_ops(N, 2, 64, torch.Generator().manual_seed(0))
    with torch.no_grad():
        mc = m.zexp_mc(A, 200_000, torch.Generator().manual_seed(1))
        ex = fwht(m.probs())[:, index_of(A)]
    assert (mc - ex).abs().max() < 0.02


def test_coherent_starts_at_the_plain_mixture(data):
    X, _ = data
    for kind in ("bern", "ising", "iqp"):
        coh = Coherent(Mix(kind, N, 4))
        coh.init_from(X)
        assert torch.allclose(coh.probs().detach(), coh.b.probs().detach(), atol=1e-6), kind


def test_rbm_matches_bruteforce_over_hidden_units(data):
    X, _ = data
    m = RBM(N, 3)
    m.init_from(X)
    with torch.no_grad():
        m.bh.normal_()
    Tv, Th = table(N)[0], table(3)[0]
    E = (Tv @ m.a)[:, None] + (Tv @ m.W @ Th.T) + (Th @ m.bh)[None]                    # (visible, hidden) log weights
    brute = torch.softmax(E.flatten(), 0).reshape(E.shape).sum(1)
    assert torch.allclose(m.probs()[0].detach(), brute.detach(), atol=1e-5)


def test_mob_closed_forms_agree(data):
    X, c = data
    m = MoB(N, K, 3)
    m.init_from(X, c)
    P = m.probs().detach()
    assert torch.allclose(m.logp(X, c), P[c, index_of(X)].log(), atol=1e-4)
    T = table(N)[0]
    assert torch.allclose(m.zexp(T)[0], P @ parity(T, T), atol=1e-4)
