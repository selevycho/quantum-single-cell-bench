"""Paired comparison of one arm against the best of a set of baselines, within each data split.

    python scripts/paired_analysis.py results/raw/bits.csv --target moiqp_mmd \
        --baselines ar_match ar mob mob_match moising mob_mmd moising_mmd

Run the experiment with --vary-split and several seeds first: each seed then has its own cells, train/held-out split
and genes, so the spread across seeds is the honest error bar. Within a split all arms share the held-out cells, so the
per-split difference removes most of the split-to-split noise (which is much larger than the differences between arms).

For every subsample size: target minus the best baseline of the same split (mean, sd, how many splits the target
wins), and the mean rank of every arm (1 = best). Lower is better for nll and the mmd columns.
"""
import argparse

import pandas as pd


def paired(df, target, baselines, metric):
    rows, ranks = [], []
    for (cells, seed), g in df.groupby(["cells", "seed"]):
        g = g.set_index("arm")[metric].dropna()
        base = [b for b in baselines if b in g.index]
        if target not in g.index or not base:
            continue
        best = g[base].idxmin()
        rows.append(dict(cells=cells, seed=seed, diff=g[target] - g[best], best_baseline=best))
        r = g[[target] + base].rank()
        ranks.append(pd.DataFrame({"cells": cells, "arm": r.index, "rank": r.values}))
    return pd.DataFrame(rows), (pd.concat(ranks) if ranks else pd.DataFrame(columns=["cells", "arm", "rank"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="result CSVs (concatenated)")
    p.add_argument("--target", default="moiqp_mmd")
    p.add_argument("--baselines", nargs="+", default=["ar_match", "ar", "mob", "mob_match", "moising", "mob_mmd", "moising_mmd"])
    p.add_argument("--metric", default="nll")
    a = p.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.csv])
    diffs, ranks = paired(df, a.target, a.baselines, a.metric)
    if diffs.empty:
        raise SystemExit(f"no split has both {a.target} and one of {a.baselines} with a {a.metric} value")
    print(f"{a.metric}: {a.target} minus the best of {', '.join(a.baselines)} in the same split (negative = {a.target} better)\n")
    s = diffs.groupby("cells").agg(splits=("diff", "size"), mean_diff=("diff", "mean"), sd=("diff", "std"),
                                   target_wins=("diff", lambda d: int((d < 0).sum())),
                                   best_baseline=("best_baseline", lambda b: b.value_counts().index[0]))
    print(s.round(3).to_string())
    print("\nmean rank (1 = best):")
    print(ranks.groupby(["cells", "arm"])["rank"].mean().unstack(0).round(2).sort_values(ranks["cells"].iloc[0]).to_string())


if __name__ == "__main__":
    main()
