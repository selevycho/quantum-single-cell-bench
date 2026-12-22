"""Command line: python -m qscbench <experiment> [options]   (or `qscbench <experiment>` after pip install -e .)

    flow    quantum velocity network for flow matching in a PCA latent (the starting point)
    bits    genes as qubits: Born machines over on/off profiles of marker genes, with classical twins
    prior   binary code of the whole cell + Born-machine prior over the code + classical decoder
    hidden  hidden-qubit extensions (coherent, gene programs, hierarchy, adaptive MMD) vs classical twins
    donors  hidden register as donor composition: adapt to a new donor from 64 cells

Run `python -m qscbench <experiment> -h` for the options of one experiment.
"""
import argparse
import time

from .experiments import bits, donors, flow, hidden, prior

EXPERIMENTS = {"flow": flow, "bits": bits, "prior": prior, "hidden": hidden, "donors": donors}
DEFAULT_CELLS = {"flow": [100000], "bits": [100000], "prior": [100000], "hidden": [600, 100000], "donors": [100000]}


def parser():
    p = argparse.ArgumentParser(prog="qscbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name, mod in EXPERIMENTS.items():
        s = sub.add_parser(name, help=mod.__doc__.strip().splitlines()[0], description=mod.__doc__,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        s.add_argument("--data", default="data/pbmc3k_labeled.h5ad", help="AnnData file (see scripts/prepare_pbmc3k.py)")
        s.add_argument("--cells", type=int, nargs="+", default=DEFAULT_CELLS[name],
                       help="subsample sizes to run (a number above the dataset size = all cells)")
        s.add_argument("--hvg", type=int, default=2000, help="keep this many most variable genes")
        s.add_argument("--seeds", type=int, nargs="+", default=[0])
        s.add_argument("--vary-split", action="store_true",
                       help="every seed draws its own cells, train/held-out split and genes (honest error bars)")
        s.add_argument("--arms", nargs="+", default=None, help=f"default: {' '.join(mod.DEFAULT_ARMS)}")
        s.add_argument("--out", default=None, help=f"CSV with every number (default results/raw/{name}.csv)")
        mod.add_args(s)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    mod = EXPERIMENTS[a.mode]
    a.arms = a.arms or mod.DEFAULT_ARMS
    t0 = time.time()
    mod.run(a)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
