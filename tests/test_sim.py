"""The simulator and the identities the training relies on, checked against brute force (and PennyLane if installed)."""
import itertools

import numpy as np
import pytest
import torch

from qscbench.sim import Sim, bits_table, fwht, index_of, iqp_amplitudes, parity, rot, ry, table

torch.set_default_dtype(torch.float32)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def hadamard_matrix(n):
    H = np.array([[1.0]])
    for _ in range(n):
        H = np.kron(H, np.array([[1, 1], [1, -1]]))
    return H


def pauli_x_on(n, genes):
    """X on every wire in `genes`, identity elsewhere (wire 0 = leftmost factor = most significant bit)"""
    M = np.array([[1.0 + 0j]])
    for q in range(n):
        M = np.kron(M, X if q in genes else np.eye(2))
    return M


def random_iqp(n, seed=0):
    rng = np.random.default_rng(seed)
    gates = [[i] for i in range(n)] + [[i, j] for i in range(n) for j in range(i + 1, n)]
    th = rng.normal(0, 0.7, len(gates))
    G = np.zeros((len(gates), n))
    for g, q in enumerate(gates):
        G[g, q] = 1
    return gates, th, G


def iqp_state_bruteforce(n, gates, th):
    psi = np.zeros(2 ** n, complex)
    psi[0] = 1
    for g, t in zip(gates, th):                                   # exp(i t X_g) = cos t + i sin t X_g  (X_g^2 = 1)
        psi = (np.cos(t) * np.eye(2 ** n) + 1j * np.sin(t) * pauli_x_on(n, g)) @ psi
    return psi


def test_bits_table_and_index():
    T = bits_table(3)
    assert T.tolist()[5] == [1, 0, 1]
    assert index_of(torch.tensor(T, dtype=torch.float32)).tolist() == list(range(8))


def test_fwht_matches_hadamard_matrix():
    x = torch.randn(3, 2 ** 5)
    assert torch.allclose(fwht(x), x @ torch.tensor(hadamard_matrix(5), dtype=torch.float32), atol=1e-4)


def test_fwht_gives_parity_expectations():
    n = 4
    p = torch.rand(2 ** n)
    p /= p.sum()
    T = table(n)[0]
    assert torch.allclose(fwht(p[None])[0], p @ parity(T, T), atol=1e-6)


def test_iqp_amplitudes_match_bruteforce():
    n = 4
    gates, th, G = random_iqp(n)
    S = table(n)[1].double()
    phase = torch.tensor((1 - 2 * ((bits_table(n) @ G.T) % 2)) @ th)       # phi(z) = sum_g th_g (-1)^{g.z}
    psi = iqp_amplitudes(phase[None])[0].numpy()
    assert np.abs(psi - iqp_state_bruteforce(n, gates, th)).max() < 1e-10
    assert S.shape == (16, 4)


def test_monte_carlo_formula_is_exact_over_all_z():
    """<Z_a> = E_z cos(sum_g 2 th_g [g.a odd] (-1)^{g.z}); averaging over every z gives the exact value"""
    n = 4
    gates, th, G = random_iqp(n, seed=1)
    p = np.abs(iqp_state_bruteforce(n, gates, th)) ** 2
    T = bits_table(n)
    exact = p @ (1 - 2 * ((T @ T.T) % 2))
    odd = (G @ T.T) % 2                                                       # (gates, a)
    sg = 1 - 2 * ((T @ G.T) % 2)                                              # (z, gates)
    formula = np.cos(sg @ (2 * th[:, None] * odd)).mean(0)
    assert np.abs(formula - exact).max() < 1e-10


def test_mmd_identity_gaussian_kernel_equals_parities():
    """Gaussian kernel on Hamming distance: MMD^2 = E_{a ~ Bernoulli(r)} (<Z_a>_p - <Z_a>_q)^2, r = (1 - e^{-1/2s^2})/2"""
    n, sig2 = 5, 1.3
    rng = np.random.default_rng(2)
    p, q = rng.random(2 ** n), rng.random(2 ** n)
    p, q = p / p.sum(), q / q.sum()
    T = bits_table(n)
    H = np.abs(T[:, None, :] - T[None, :, :]).sum(-1)
    direct = (p - q) @ np.exp(-H / (2 * sig2)) @ (p - q)
    r = (1 - np.exp(-1 / (2 * sig2))) / 2
    Pa = r ** T.sum(1) * (1 - r) ** (n - T.sum(1))
    sgn = 1 - 2 * ((T @ T.T) % 2)
    assert abs(direct - (Pa * (p @ sgn - q @ sgn) ** 2).sum()) < 1e-12


def test_state_vector_gates_match_kronecker():
    n = 3
    sim = Sim(n)
    s = sim.zero(1, torch.complex128)
    psi = np.zeros(8, complex)
    psi[0] = 1
    U = (rot(torch.tensor(0.3), torch.tensor(1.1), torch.tensor(-0.4)) @ ry(torch.tensor(0.7)).to(torch.complex64)).to(torch.complex128)
    for q in range(n):
        s = sim.u1(s, U, q)
        psi = np.kron(np.kron(np.eye(2 ** q), U.numpy()), np.eye(2 ** (n - q - 1))) @ psi
    s = sim.cnot(s, 0, 2)
    P = np.zeros((8, 8))
    for i, b in enumerate(bits_table(n)):
        b2 = b.copy()
        b2[2] ^= b2[0]
        P[int("".join(map(str, b2)), 2), i] = 1
    psi = P @ psi
    assert np.abs(s[0].numpy() - psi).max() < 1e-6


def test_state_vector_matches_pennylane():
    qml = pytest.importorskip("pennylane")
    n, L = 4, 2
    torch.manual_seed(0)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch")
    def circ(x, w):
        for l in range(L):
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)] + [qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % n)) for i in range(n)]

    x, w = torch.randn(3, n), torch.randn(L, n, 3)
    ref = torch.stack([torch.stack(circ(xi, w)) for xi in x]).float()
    sim = Sim(n)
    s = sim.zero(3)
    for l in range(L):
        for i in range(n):
            s = sim.u1(s, ry(x[:, i]).to(torch.complex64), i)
        for i in range(n):
            s = sim.u1(s, rot(w[l, i, 0], w[l, i, 1], w[l, i, 2]), i)
        for i in range(n):                                 # one StronglyEntanglingLayers layer per call -> CNOT range 1
            s = sim.cnot(s, i, (i + 1) % n)
    p = s.abs() ** 2
    assert (torch.cat([p @ sim.zsign, p @ sim.zz], 1) - ref).abs().max() < 1e-5


def test_iqp_matches_pennylane():
    qml = pytest.importorskip("pennylane")
    n = 4
    gates, th, G = random_iqp(n, seed=3)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def iqp():
        for g, t in zip(gates, th):                         # exp(i t X_g) = H^n exp(i t Z_g) H^n
            for q in g:
                qml.Hadamard(q)
            qml.MultiRZ(-2 * t, wires=g)
            for q in g:
                qml.Hadamard(q)
        return qml.probs(wires=range(n))

    phase = torch.tensor((1 - 2 * ((bits_table(n) @ G.T) % 2)) @ th)
    mine = (iqp_amplitudes(phase[None])[0].abs() ** 2).numpy()
    assert np.abs(mine - np.array(iqp())).max() < 1e-8


@pytest.mark.parametrize("n", [1, 2, 6])
def test_all_bit_strings_enumerated(n):
    assert len({tuple(r) for r in bits_table(n)}) == 2 ** n == len(list(itertools.product([0, 1], repeat=n)))
