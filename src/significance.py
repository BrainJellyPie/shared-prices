"""Paired comparison of shared prices with every other method on the 20 test collections: two-sided Wilcoxon signed-rank
test on the logarithms of the errors with Holm correction."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, numpy as np, pandas as pd
from benchmark import RESULTS, key
from scipy.stats import wilcoxon


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    r = np.empty(len(p))
    r[order] = np.minimum(q, 1)
    return r


if __name__ == "__main__":
    D = pd.concat([pd.read_csv(os.path.join(RESULTS, f"benchmark_{key(k)}.csv")) for k in data.TEST])
    E = D[D.share == 0.01].groupby(["method", "collection"]).error.mean().unstack()[data.TEST]
    shared = E.loc["Shared prices"]
    E = E.drop(index=["Shared prices", "Sinkhorn", "Wasserstein Wormhole"])
    T = pd.DataFrame(
        dict(
            error=np.exp(np.log(E).mean(axis=1)),
            collections_with_lower_error=(E > shared).sum(axis=1),
            p=[wilcoxon(np.log(E.loc[m]) - np.log(shared)).pvalue for m in E.index],
        )
    )
    T["p_holm"] = holm(T.p)
    T.sort_values("error").to_csv(os.path.join(RESULTS, "significance.csv"))
