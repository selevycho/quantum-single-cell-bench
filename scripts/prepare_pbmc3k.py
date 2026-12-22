"""Download PBMC3k (the processed example dataset shipped with cellxgene) and save counts + cell-type labels.

    python scripts/prepare_pbmc3k.py                  # -> data/pbmc3k_labeled.h5ad

The source file keeps log1p(normalised expression) of all 13,714 genes in .raw and the Louvain cell types
(8 types, 2,638 cells) in .obs. We store expm1 of .raw rounded to integers, so that the loader treats it like counts
(it normalises to 10^4 per cell and takes log1p again), and the Louvain labels as `cell_type`.
"""
import argparse
import os
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/pbmc3k_labeled.h5ad")
    p.add_argument("--source", default=None, help="an already downloaded copy of the cellxgene pbmc3k.h5ad")
    a = p.parse_args()

    import anndata as ad
    import scipy.sparse as sp

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    src = a.source or os.path.join(os.path.dirname(a.out) or ".", "pbmc3k_cxg.h5ad")
    if not os.path.exists(src):
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, src)
    raw = ad.read_h5ad(src)
    R = raw.raw.X.toarray() if sp.issparse(raw.raw.X) else np.asarray(raw.raw.X)
    out = ad.AnnData(np.rint(np.expm1(R)).astype(np.float32), obs=raw.obs[["louvain"]].rename(columns={"louvain": "cell_type"}),
                     var=raw.raw.var.copy())
    out.write_h5ad(a.out)
    print(f"saved {a.out}: {out.n_obs:,} cells x {out.n_vars:,} genes, cell types:")
    print(out.obs["cell_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
