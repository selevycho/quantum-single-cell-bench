# Results

* `summary/` holds the numbers behind the README figures and tables, copied from the run logs:
  * `paired_low_data.csv`: mixture-IQP (`moiqp_mmd`) minus the best classical model of the same split, held-out NLL
    in bits per cell, 5 data splits (runs r3 and r4)
  * `bits16_uncond_all_cells.csv`: 16 marker genes, unconditional, all cells, mean of 3 seeds. The split was fixed in
    these runs, so they show the ranking but not split-to-split error.
  * `flow_latent.csv`: flow matching, c2st gap in the 8-dim latent, mean ± sd over 3 seeds
* `raw/` is where every experiment writes its full CSV (one row per arm, seed and subsample size). It is ignored by
  git, except for files you choose to add.

`python scripts/make_figures.py` redraws `docs/figures/` from `summary/`.
