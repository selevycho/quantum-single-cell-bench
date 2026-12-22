"""Every experiment runs end to end on a tiny synthetic dataset (seconds, no download)."""
import numpy as np
import pandas as pd
import pytest

from qscbench.cli import main


@pytest.fixture(scope="module")
def h5ad(tmp_path_factory):
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(0)
    n_cells, n_genes, k = 360, 120, 3
    lab = rng.integers(0, k, n_cells)
    rates = rng.gamma(0.6, 1.0, (k, n_genes))
    counts = rng.poisson(rates[lab] * rng.uniform(0.5, 1.5, (n_cells, 1))).astype(np.float32)
    a = ad.AnnData(counts)
    a.obs["cell_type"] = pd.Categorical([f"type{t}" for t in lab])
    path = tmp_path_factory.mktemp("data") / "toy.h5ad"
    a.write_h5ad(path)
    return str(path)


def run(args, tmp_path):
    out = tmp_path / "out.csv"
    main(args + ["--out", str(out)])
    return pd.read_csv(out)


def test_bits(h5ad, tmp_path):
    df = run(["bits", "--data", h5ad, "--genes", "6", "--uncond", "--steps-q", "20", "--steps-ar", "20", "--ops-eval", "50",
              "--eval-samples", "100", "--mix", "3", "--early-stop", "--arms", "train", "bern", "ar_match", "mob", "mob_mmd",
              "moising", "moising_mmd", "iqp_nll", "iqp_mmd", "moiqp_nll", "moiqp_mmd", "mps", "qcbm", "mob_match"], tmp_path)
    assert len(df) == 14 and df.loc[df.arm != "train", "nll"].notna().all()


def test_bits_large_n_uses_monte_carlo(h5ad, tmp_path):
    df = run(["bits", "--data", h5ad, "--genes", "24", "--exact-max", "10", "--steps-q", "5", "--ops-eval", "50", "--nz", "64",
              "--arms", "bern", "mob", "iqp_mmd", "moiqp_mmd", "moising"], tmp_path)
    assert set(df.arm) == {"bern", "mob", "iqp_mmd", "moiqp_mmd"}                    # moising needs exact simulation
    assert df.loc[df.arm == "iqp_mmd", "nll"].isna().all() and df["mmd_w2"].notna().all()


def test_prior(h5ad, tmp_path):
    df = run(["prior", "--data", h5ad, "--nbits", "5", "--steps-ae", "20", "--steps-q", "10", "--steps-ar", "10",
              "--ops-eval", "50", "--eval-samples", "100", "--arms", "train", "bern", "iqp_nll"], tmp_path)
    assert df["gap_genes"].notna().all()


def test_flow(h5ad, tmp_path):
    df = run(["flow", "--data", h5ad, "--qubits", "3", "--layers", "1", "--steps", "10", "--sample-steps", "4",
              "--arms", "gauss", "mlp_small", "fourier", "quantum", "quantum_noent"], tmp_path)
    assert len(df) == 5 and df["gap_latent"].notna().all()


def test_hidden(h5ad, tmp_path):
    df = run(["hidden", "--data", h5ad, "--genes", "5", "--cells", "1000", "--steps", "10", "--ops-eval", "50", "--pool", "64",
              "--mix", "4", "--lineages", "2", "--subtypes", "2", "--programs", "2", "--early-stop",
              "--arms", "train", "mob", "moising", "moiqp", "sqmob", "sqising", "cmoiqp", "rbm", "piqp", "hmob", "hmoising",
              "hmoiqp", "mob_amd", "moiqp_amd", "moiqp_mmd"], tmp_path)
    assert len(df) == 15 and df.loc[df.arm == "moiqp", "ari"].notna().all()


def test_donors(h5ad, tmp_path):
    df = run(["donors", "--data", h5ad, "--genes", "5", "--steps", "10", "--mix", "4", "--lineages", "2", "--subtypes", "2",
              "--donors", "5", "--test-donors", "3", "--cells-per-donor", "50", "--support", "16", "--query", "40",
              "--arms", "mob", "moiqp", "hmoiqp", "rbm"], tmp_path)
    assert set(df.arm) == {"mob", "moiqp", "hmoiqp"}
