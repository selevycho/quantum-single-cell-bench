# Method notes

## Cells as bit strings

In `bits`, `hidden` and `donors`, a cell is the on/off profile x ∈ {0,1}ⁿ of n marker genes (1 = at least one count).
Marker genes are those whose detection rate differs most between cell types (weighted between-type variance),
restricted to genes detected in 5–95 % of cells and chosen on training cells only. Qubit i is gene i, and measuring
all qubits in the computational basis gives one cell: the circuit is a *Born machine*, p(x) = |⟨x|ψ⟩|².

## IQP circuits, exactly

An IQP circuit applies commuting rotations |ψ⟩ = ∏_g exp(iθ_g X_g)|0⟩, where X_g is a product of Pauli X on the genes
of generator g (single genes and gene pairs here). With H^⊗n X_g H^⊗n = Z_g, the circuit is
H^⊗n · diag(e^{iφ(z)}) · H^⊗n |0⟩ with φ(z) = Σ_g θ_g (−1)^{g·z}, so

    ψ(x) = 2⁻ⁿ Σ_z (−1)^{x·z} e^{iφ(z)}

which is one fast Walsh–Hadamard transform: exact probabilities for n ≲ 20 in O(n·2ⁿ)
(`sim.iqp_amplitudes`, checked against a dense product of gates and against PennyLane).

## IQP expectation values without the state

For parity operators Z_a = ∏_{i∈a} Z_i, Van den Nest's formula gives

    ⟨Z_a⟩ = E_{z ~ uniform{0,1}ⁿ} cos( Σ_g 2θ_g [g·a odd] (−1)^{g·z} )

which costs O(#gates) per sample of z, whatever n is (`IQP.zexp_mc`; averaging over every z reproduces the exact
values in `tests/test_sim.py`).

## MMD as parities

For a Gaussian kernel on the Hamming distance, k(x, y) = exp(−|x−y|/2σ²),

    MMD²(p, q) = E_{a ~ Bernoulli(r)ⁿ} (⟨Z_a⟩_p − ⟨Z_a⟩_q)²,   r = (1 − e^{−1/2σ²}) / 2

(checked numerically). Training draws random operators a touching ~1, 2 and 4 genes, takes ⟨Z_a⟩ of the data from
the cells and ⟨Z_a⟩ of the model from the formula above (`train_iqp_mmd`), or, for any model with exact
probabilities, from one Walsh–Hadamard transform of its distribution (`train_exact_mmd`). The second path is what
lets classical twins be trained with exactly the same loss.

The reported `mmd_w1/w2/w4` (×1000) use 2,000 fixed operators per width, with the sampling variance of the held-out
cells (stratified by cell type) and of the model subtracted, so 0 means "as close as two samples of the same
distribution" and small negative values are noise.

## Hidden qubits

* **Incoherent** (`moiqp`): log₂L hidden qubits in a superposition with weights π, each outcome l selecting an IQP
  branch on the genes; the hidden qubits are then ignored, so p(x) = Σ_l π_l |ψ_l(x)|². Branches have their own
  single-gene angles and share the pair couplings. Classical twins: `mob` (independent genes per branch) and
  `moising` (Ising branches with shared couplings, same parameter count).
* **No effect without post-selection**: rotating the hidden register with any unitary U and ignoring it leaves
  p(x) unchanged, because Σ_k |Σ_l U_kl c_l(x)|² = Σ_l |c_l(x)|² for unitary U.
* **Coherent** (`cmoiqp`): keeping only some hidden outcomes gives p(x) ∝ Σ_k |Σ_l M_kl ψ_l(x)|², where branch
  amplitudes can cancel. The classical twin replaces ψ_l by √p_l and M by a real matrix: a squared mixture with signed
  weights (`sqmob`, `sqising`).
* **Gene programs** (`piqp`): an IQP on n gene qubits + m program qubits with gene–program couplings only, programs
  traced out. Classical twin: the RBM, exact by enumeration.

Every mixture starts from the same k-means solution (a mixture of independent genes), and every circuit starts at
the independent-gene model, so arms differ only in what they learn on top.

## Protocol

* 30 % of cells held out. With `--vary-split`, every seed draws its own subsample, split and genes, so the spread over
  seeds includes split-to-split variation.
* `--early-stop`: the same 15 % of training cells are held back for every arm, and each model keeps its parameters
  at the best NLL on them.
* Paired analysis (`scripts/paired_analysis.py`): per split, target arm minus the best baseline of that split, then
  mean, sd and the number of splits won.
* c2st: the best cross-validated AUC of a logistic regression and a gradient-boosted tree. Flow and prior report
  gaps relative to a real-vs-real floor.
