import importlib.util
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_analysis_picks_the_best_baseline_per_split():
    pa = load("paired_analysis")
    df = pd.DataFrame([dict(cells=300, seed=s, arm=a, nll=v) for s, vals in enumerate([(9.0, 9.2, 9.5), (9.4, 9.1, 9.3)])
                       for a, v in zip(["q", "b1", "b2"], vals)])
    diffs, ranks = pa.paired(df, "q", ["b1", "b2"], "nll")
    assert diffs["diff"].round(6).tolist() == [-0.2, 0.3]
    assert diffs["best_baseline"].tolist() == ["b1", "b1"]
    assert ranks.groupby("arm")["rank"].mean()["q"] == 2.0
