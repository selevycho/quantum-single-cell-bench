#!/usr/bin/env bash
# Settings of the runs reported in the README (PBMC3k, M2 Max; each block takes from minutes to a night).
# Results go to results/raw/; the tables in results/summary/ were made from them.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/pbmc3k_labeled.h5ad
[ -f "$D" ] || python scripts/prepare_pbmc3k.py

# 1. flow matching, 8 qubits = 8 PCA dimensions, learning rate picked per arm
python -m qscbench flow --data $D --cells 2000 100000 --seeds 0 1 2 --lr-grid 0.001 0.003 0.01 --out results/raw/flow.csv

# 2. genes as qubits, 16 marker genes, models not told the cell type, all cells
python -m qscbench bits --data $D --genes 16 --uncond --seeds 0 1 2 \
    --arms train bern ar_match ar mob mob_match moising iqp_nll iqp_mmd qcbm moiqp_nll moiqp_mmd mps --out results/raw/bits16_all.csv

# 3a. low data, 5 data splits (run r3): NLL-trained classical models
python -m qscbench bits --data $D --genes 16 --uncond --cells 300 600 1000 100000 --vary-split --seeds 0 1 2 3 4 \
    --arms train ar_match ar mob mob_match moising moiqp_nll moiqp_mmd mps --out results/raw/r3.csv
python scripts/paired_analysis.py results/raw/r3.csv --target moiqp_mmd --baselines ar_match ar mob mob_match moising

# 3b. the controls (run r4): classical mixtures with the same MMD loss, without and with early stopping
ARMS="ar_match ar mob mob_match moising mob_mmd moising_mmd moiqp_mmd mps"
python -m qscbench bits --data $D --genes 16 --uncond --cells 300 600 --vary-split --seeds 0 1 2 3 4 --arms $ARMS \
    --out results/raw/r4.csv
python -m qscbench bits --data $D --genes 16 --uncond --cells 300 600 --vary-split --seeds 0 1 2 3 4 --arms $ARMS \
    --early-stop --out results/raw/r4_es.csv
for f in results/raw/r4.csv results/raw/r4_es.csv; do
    python scripts/paired_analysis.py $f --target moiqp_mmd --baselines ar_match ar mob mob_match moising mob_mmd moising_mmd
done

# 4. quantum prior over a 14-bit cell code, and 50 genes
python -m qscbench prior --data $D --nbits 14 --seeds 0 1 2 --out results/raw/prior.csv
python -m qscbench bits --data $D --genes 50 --uncond --arms train bern ar_match ar iqp_mmd mob mob_match moiqp_mmd \
    --out results/raw/bits50.csv

# 5. not yet reported: hidden-qubit extensions and donor adaptation
python -m qscbench hidden --data $D --genes 16 --cells 600 100000 --vary-split --seeds 0 1 2 --out results/raw/hidden.csv
python -m qscbench donors --data $D --genes 16 --seeds 0 1 2 --out results/raw/donors.csv
