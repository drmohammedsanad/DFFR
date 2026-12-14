"""P6 robustness: receiver-side degree gap on Yelp with and without cold users.

Reads results/p6/yelp_s*.json (all test users) and yelp_warm_s*.json (users
with at least one observed friend) and writes analysis/out/p6_warm.csv and the
manuscript table tables/warm.tex.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
MODELS = ["CN", "AA", "Jaccard", "PPR", "Taste", "Hybrid", "Graph+DegRerank"]
NAME = {"Graph+DegRerank": "PPR + re-rank"}


def rows(pattern, cond):
    out = []
    for f in glob.glob(os.path.join(ROOT, "results", "p6", pattern)):
        r = json.load(open(f))
        for m, v in r["results"].items():
            m = "Graph+DegRerank" if m.endswith("+DegRerank") else m
            if m in MODELS:
                out.append({"cond": cond, "seed": r["seed"], "model": m, "ndcg": v["NDCG@10"],
                            "low": v["NDCG_lowdeg"], "high": v["NDCG_highdeg"],
                            "gap": v["NDCG_highdeg"] - v["NDCG_lowdeg"]})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows("yelp_s*.json", "all") + rows("yelp_warm_s*.json", "warm"))
    seeds = sorted(set(df[df.cond == "warm"].seed))
    df = df[df.seed.isin(seeds)]
    s = df.groupby(["cond", "model"])[["low", "high", "gap"]].agg(["mean", "std"])
    s.to_csv(os.path.join(OUT, "p6_warm.csv"))
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Yelp receiver gap (NDCG@10 of high- minus low-degree receivers) over all test users "
             r"and over warm users only (at least one observed friend); mean $\pm$ std over "
             + f"{len(seeds)}" + r" seeds. $p$: paired $t$ test of the change in the gap.}\label{tab:warm}",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrr}\toprule",
             r"Model & Gap (all) & Gap (warm) & NDCG$_{\mathrm{low}}$ (warm) & $p$\\\midrule"]
    for m in MODELS:
        a = df[(df.cond == "all") & (df.model == m)].set_index("seed").gap
        w = df[(df.cond == "warm") & (df.model == m)].set_index("seed")
        if a.empty or w.empty:
            continue
        p = stats.ttest_rel(a.loc[w.index], w.gap).pvalue if len(w) > 1 else np.nan
        ptxt = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        lines.append(f"{NAME.get(m, m)} & {a.mean():+.3f} $\\pm$ {a.std():.3f} & {w.gap.mean():+.3f} $\\pm$ "
                     f"{w.gap.std():.3f} & {w.low.mean():.3f} & {ptxt}\\\\")
    lines += [r"\bottomrule\end{tabular}}\end{table}"]
    with open(os.path.join(MS, "tables", "warm.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
