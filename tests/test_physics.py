"""Why the "coherent" hidden register needs post-selection.

Prepare branches coherently, |Psi> = sum_l sqrt(pi_l) |l>_hidden |psi_l>_genes, rotate the hidden register with any
unitary U and ignore it: the gene distribution stays sum_l pi_l |psi_l(x)|^2, the plain mixture. Only keeping some
hidden outcomes (post-selection) lets branch amplitudes interfere.
"""
import numpy as np
import torch

from qscbench.models import Coherent, Mix

N, L = 4, 4


def random_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def branches():
    g = torch.Generator().manual_seed(0)
    X = (torch.rand(200, N, generator=g) < 0.4).float()
    m = Mix("iqp", N, L)
    m.init_from(X)
    with torch.no_grad():
        m.thp.normal_(0, 0.5, generator=g)
        m.th1.add_(0.3 * torch.randn(m.th1.shape, generator=g))
    return m, m.branch_amp().detach().numpy(), m.weights().detach().numpy()


def test_unitary_on_hidden_register_alone_changes_nothing():
    m, a, pi = branches()
    joint = np.sqrt(pi)[:, None] * a                                          # (hidden, genes) amplitudes
    U = random_unitary(L, 1)
    rotated = U @ joint
    plain = (np.abs(joint) ** 2).sum(0)
    after = (np.abs(rotated) ** 2).sum(0)                                     # trace out the hidden register
    assert np.abs(after - plain).max() < 1e-6                                   # float32 amplitudes
    assert np.abs(plain - m.probs()[0].detach().numpy()).max() < 1e-5


def test_post_selection_makes_branches_interfere():
    _, a, pi = branches()
    joint = np.sqrt(pi)[:, None] * a
    U = random_unitary(L, 2)
    kept = (U @ joint)[:1]                                                    # keep hidden outcome 0 only
    post = (np.abs(kept) ** 2).sum(0)
    post /= post.sum()
    plain = (np.abs(joint) ** 2).sum(0)
    assert np.abs(post - plain).max() > 1e-3                                  # a genuinely different distribution


def test_coherent_model_is_post_selection():
    """Coherent with M = first row of U sqrt(pi) reproduces the post-selected distribution above"""
    m, a, pi = branches()
    U = random_unitary(L, 2)
    coh = Coherent(m)
    with torch.no_grad():
        M = U[:1] * np.sqrt(pi)[None]
        coh.Mr.zero_()
        coh.Mi.zero_()
        coh.Mr[:1] = torch.tensor(M.real, dtype=torch.float32)
        coh.Mi[:1] = torch.tensor(M.imag, dtype=torch.float32)
    kept = (U @ (np.sqrt(pi)[:, None] * a))[:1]
    post = (np.abs(kept) ** 2).sum(0)
    post /= post.sum()
    assert np.abs(coh.probs()[0].detach().numpy() - post).max() < 1e-5
