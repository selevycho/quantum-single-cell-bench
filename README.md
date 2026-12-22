# quantum-single-cell-bench

**Do quantum generative models help with single-cell RNA-seq? A small, honest benchmark on exact simulators.**

I tried to make a quantum circuit generate realistic cells, and every time it seemed to work, I added the classical
control that a skeptical reviewer would ask for. This repository has the code, the checks and the results of that
process. The short answer: **no measurable quantum advantage at this scale.** The one apparent win, at a few hundred
training cells, came from the training loss acting as a regulariser, not from the circuit. A plain classical mixture
trained the same way matches it.

![paired comparison](docs/figures/paired_low_data.png)

It runs on a laptop (an M2 Max for the reported numbers). Every circuit is simulated exactly in plain PyTorch, and the
simulator is tested against PennyLane and brute-force linear algebra.

## What is in here

| | |
|---|---|
| **5 experiments** | quantum flow matching in a PCA latent · genes as qubits (Born machines) · quantum prior over a binary cell code · hidden-qubit extensions · few-shot adaptation to a new donor |
| **A classical twin for every quantum model** | same structure (mixture of Ising models ↔ mixture of IQP circuits, RBM ↔ IQP with hidden qubits, squared mixtures ↔ post-selected coherent mixtures), same parameter budget, or same training loss |
| **Fair protocol** | own cells, split and genes per seed (`--vary-split`), paired per-split analysis, the same early stopping for every arm |
| **Exact maths, tested** | IQP probabilities via one Walsh–Hadamard transform, the Monte-Carlo IQP formula, the MMD ↔ parity identity, all checked in `tests/` |

## Results

All on PBMC3k (2,638 cells, 8 cell types). Lower is better everywhere except where noted.

### 1. Flow matching with a quantum velocity network: no gain

The first idea: replace the neural network of a flow-matching model by a re-uploading circuit, 8 qubits = 8 PCA
dimensions. After making the comparison fair (parameter-matched MLP, a Fourier-feature network, which is what such
circuits compute, and a tuned learning rate for every arm), the circuit sits at the level of the smallest MLP.
**Removing the entanglement does not hurt** (0.118 vs 0.143), the same pattern as in Bowles et al. (2024).

![flow](docs/figures/flow_latent.png)

### 2. Genes as qubits: mixtures win, circuit or not

Each cell becomes the on/off profile of 16 marker genes, so each qubit is one gene and a measurement is one cell.
Models are **not told the cell type**. A plain IQP circuit captures much of the gene–gene structure (15.0 → 10.4
bits/cell) but loses to a parameter-matched classical autoregressive model (MADE). Adding 3 hidden qubits, which
make it a mixture of 8 IQP branches, closes the gap, but a classical mixture of independent genes with 136 parameters
gets just as close. The structure that matters is "cells come in types", and any mixture captures it.

![bits](docs/figures/bits16_nll.png)

### 3. The low-data lead, and the control that removed it

With only 300–1,000 training cells, the mixture-IQP trained by MMD beat every likelihood-trained classical model in
4–5 of 5 data splits (run r3, orange in the first figure). Two more controls (run r4, blue):

* train the classical mixtures **with the same MMD loss**, and
* give **every** model the same early stopping.

The lead disappears: the quantum model now wins 1–2 of 5 splits, and the plain mixture of independent genes trained by
MMD is the best or tied model. The MMD loss was acting as a regulariser that helps any model at low data.

| cells | r3: vs NLL-trained classical | r4: + same MMD loss | r4: + MMD + early stopping |
|---|---|---|---|
| 300 | **−0.288** ± 0.178 (5/5) | +0.038 ± 0.040 (1/5) | +0.129 ± 0.119 (1/5) |
| 600 | **−0.080** ± 0.062 (5/5) | −0.018 ± 0.060 (2/5) | +0.012 ± 0.079 (2/5) |
| 1,000 | −0.072 ± 0.073 (4/5) | | |
| 2,638 | +0.005 ± 0.015 (1/5) | | |

*Held-out NLL of the mixture-IQP minus the best classical model of the same split, bits per cell, mean ± sd over 5
splits (quantum wins in brackets).*

### 4. Other findings

* **Quantum prior over a binary cell code** (`prior`): the best code prior is classical (MADE, 9.32 bits vs IQP 9.91),
  and the gene-space gap is the same for every prior (0.40–0.42 = the autoencoder alone). The decoder is the
  bottleneck, so the prior cannot show.
* **50 genes**: the IQP with pair couplings stops keeping up (parity MMD w4 12.7 vs 0.6 for the wide MADE).
  This is also the size where the circuit can no longer be sampled on a laptop, i.e. where real hardware would be needed.
* **A rotation of the hidden register does nothing**: tracing out a register undoes any unitary applied to it alone,
  so "coherent" hidden qubits only matter with post-selection (`tests/test_physics.py`).

### Lessons

1. **Structure beats the model family.** A mixture that matches "cells come in types" does most of the work.
2. **At low data, the regulariser matters more than the model.** Before crediting a circuit, train the classical
   twin with the same loss and the same early stopping.
3. **Split-to-split noise is larger than the differences between models.** Vary the split per seed and compare
   models within a split. With the split fixed, our early error bars understated the real spread.

All three repeat, on single-cell data, the message of Bowles, Ahmed & Schuld (2024).

## Experiments not yet run at full scale

`hidden` and `donors` implement the next ideas, each with a classical twin, and pass the tests. They have only been
run on small smoke settings so far, so there are no results to report yet:

* coherent (post-selected) hidden register vs squared mixtures with signed weights (Loconte et al., 2024)
* hidden qubits as gene programs (IQP with visible–hidden couplings) vs an RBM
* hierarchical hidden register (lineage → subtype) vs hierarchical classical mixtures
* adaptive-kernel MMD (an adversary re-weights the gene combinations the model gets most wrong)
* the hidden register as **donor composition**: learn branches on many pseudo-donors, then re-fit only the branch
  weights from 64 cells of a new donor

## Quick start

```bash
git clone https://github.com/<you>/quantum-single-cell-bench.git
cd quantum-single-cell-bench
python -m venv .venv && source .venv/bin/activate     # or a conda env with Python >= 3.10
pip install -e ".[test]"
pytest                                                  # ~1 min: simulator, models, physics, every experiment end to end
python scripts/prepare_pbmc3k.py                        # downloads PBMC3k -> data/pbmc3k_labeled.h5ad
```

Then, for example (a few minutes on a laptop):

```bash
python -m qscbench bits --genes 16 --uncond --cells 600 --vary-split --seeds 0 1 2 \
    --arms mob mob_mmd moising moising_mmd moiqp_mmd ar_match
python scripts/paired_analysis.py results/raw/bits.csv --target moiqp_mmd \
    --baselines mob mob_mmd moising moising_mmd ar_match
```

`python -m qscbench <experiment> -h` lists every arm and option. The settings of the reported runs are in
[`scripts/reproduce.sh`](scripts/reproduce.sh). Any `.h5ad` with a `cell_type` (or `louvain` / `leiden`) column works;
without one, cells are clustered with k-means.

## The models

| arm | what it is | quantum? |
|---|---|---|
| `bern` | independent on/off per gene (per type if conditioned) | |
| `ar`, `ar_match` | MADE autoregressive network: wide, or with the same parameter count as `iqp` | |
| `mob`, `mob_match` | mixture of independent-gene components (latent class model) | |
| `moising` | mixture of Ising models with shared couplings: the structural twin of `moiqp` | |
| `mps` | matrix-product-state Born machine (classically trained; compiles to a sequential circuit) | compilable |
| `iqp` | IQP circuit, gates on every gene and gene pair, ∏ exp(iθ X_g) | ✓ |
| `qcbm` | generic layered circuit (RY + CZ ring) | ✓ |
| `moiqp` | IQP with log₂L hidden qubits selecting one of L branches, shared couplings | ✓ |
| `cmoiqp` | coherent version: branches interfere through post-selection on the hidden qubits | ✓ |
| `piqp` | IQP on genes + "program" qubits with gene–program couplings, programs traced out | ✓ |
| `*_nll`, `*_mmd`, `*_amd` | trained by exact likelihood, parity MMD, or adaptive MMD | |

The maths behind the exact simulation and the MMD training is in [`docs/method.md`](docs/method.md).

## Repository layout

```
qscbench/
  sim.py               state vectors, Walsh-Hadamard transform, IQP amplitudes, parities
  data.py              loading, binarisation, gene choice, splits
  metrics.py           c2st, unbiased parity MMD
  train.py             likelihood, MMD (+ adaptive), Monte-Carlo IQP training, early stopping, flow matching
  models/              quantum.py, classical.py (twins and baselines), mixtures.py (hidden register), flow.py
  experiments/         flow, bits, prior, hidden, donors
scripts/               prepare_pbmc3k.py, paired_analysis.py, make_figures.py, reproduce.sh
tests/                 simulator vs brute force / PennyLane, model normalisation, physics, end-to-end runs
results/summary/       the numbers behind the figures and tables above
```

## Limitations

* One dataset (PBMC3k, one donor), 16 genes for the main comparison, binarised expression.
* Exact simulation limits likelihood-based arms to ~20 qubits. MMD-trained IQP scales further, but it can only be
  scored by parities there, not sampled.
* The low-data comparison uses 5 splits. Enough to remove a 5/5 lead, not to resolve differences of a few
  hundredths of a bit.
* No hardware noise and no shot noise. Both would only make the quantum arms worse.

## Related work

* J. Bowles, S. Ahmed, M. Schuld, *Better than classical? The subtle art of benchmarking quantum machine learning
  models*, arXiv:2403.07059 (2024). The benchmarking practice followed here.
* E. Recio-Armengol, S. Ahmed, J. Bowles, *Train on classical, deploy on quantum: scaling generative quantum machine
  learning to a thousand qubits*, arXiv:2503.02934 (2025). IQP training via the Monte-Carlo formula and the MMD.
* S. Lerch et al., *IQP Born Machines under Data-dependent and Agnostic Initialization Strategies*,
  arXiv:2603.14576 (2026). Data-dependent starts, as used here (every circuit starts at the independent model).
* J. Slim et al., *An IQP Born Machine for Calorimeter Image Generation at 64 Qubits with Compiled-IQP Deployment*,
  arXiv:2605.27735 (2026). Mixture of IQP circuits with ancilla qubits selecting the component: the same construction
  as `moiqp`, arrived at independently here, applied to physics images.
* L. Loconte et al., *Subtractive Mixture Models via Squaring: Representation and Learning*, ICLR 2024. Classical
  twin of the coherent hidden register.
* M. Van den Nest, *Simulating quantum computers with probabilistic methods*, Quantum Inf. Comput. 11 (2011).
  The Monte-Carlo formula for IQP expectation values.
* M. Germain et al., *MADE: Masked Autoencoder for Distribution Estimation*, ICML 2015.

## License

MIT, see [LICENSE](LICENSE).
