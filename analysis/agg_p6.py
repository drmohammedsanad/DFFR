"""Aggregate P6 results: mean Â± std over seeds, paired tests vs the best graph
model, and LaTeX tables. Writes analysis/out/p6_*.{csv,tex,json}."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm, paired_tests  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
METRICS = ["NDCG@10", "Recall@10", "NDCG_lowdeg", "NDCG_highdeg", "UGF_degree", "UGF_activity",
           "NDCG_cold", "exposure_lowdeg_share", "demand_lowdeg_share", "exposure_gap",
           "exposure_gini", "coverage", "gap_deg_signed"]


def main(tag="p6"):
    os.makedirs(OUT, exist_ok=True)
    rows, loops, tuned = [], [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.json"))):
        r = json.load(open(f))
        tuned.append({"graph": r["graph"], "seed": r["seed"], "best_graph": r["tuned"]["best_graph"],
                      "beta": r["tuned"]["hybrid_beta"]["chosen"],
                      "lambda": r["tuned"]["rerank_lambda"]["chosen"]})
        for m, met in r["results"].items():
            name = "Graph+DegRerank" if m.endswith("+DegRerank") else m
            rows.append({"graph": r["graph"], "seed": r["seed"], "model": name, **met})
        for m, hist in r.get("loop", {}).items():
            for h in hist:
                loops.append({"graph": r["graph"], "seed": r["seed"], "model": m, **h})
    df = pd.DataFrame(rows)
    # signed receiver gap: positive = high-degree receivers get better suggestions
    df["gap_deg_signed"] = df["NDCG_highdeg"] - df["NDCG_lowdeg"]
    df.to_csv(os.path.join(OUT, f"{tag}_raw.csv"), index=False)
    pd.DataFrame(tuned).to_csv(os.path.join(OUT, f"{tag}_tuned.csv"), index=False)
    agg = df.groupby(["graph", "model"])[METRICS].agg(["mean", "std", "count"])
    agg.to_csv(os.path.join(OUT, f"{tag}_summary.csv"))
    # paired tests: every model vs Hybrid, per graph and metric (seeds paired)
    tests = []
    for g, d in df.groupby("graph"):
        piv = {m: d[d.model == m].set_index("seed") for m in d.model.unique()}
        for met in ["NDCG@10", "NDCG_lowdeg", "gap_deg_signed", "exposure_gap"]:
            ps, recs = [], []
            for m in piv:
                if m == "Hybrid":
                    continue
                s = sorted(set(piv[m].index) & set(piv["Hybrid"].index))
                if len(s) < 3:
                    continue
                t = paired_tests(piv["Hybrid"].loc[s, met].values, piv[m].loc[s, met].values)
                recs.append({"graph": g, "metric": met, "vs": m, "n": len(s), **t})
                ps.append(t["t_p"])
            for rec, ph in zip(recs, holm(ps)):
                rec["t_p_holm"] = ph
                tests.append(rec)
    pd.DataFrame(tests).to_csv(os.path.join(OUT, f"{tag}_tests.csv"), index=False)
    if loops:
        L = pd.DataFrame(loops)
        L.groupby(["graph", "model", "round"]).agg(["mean", "std"]).to_csv(os.path.join(OUT, f"{tag}_loop.csv"))
    print(agg.xs("mean", axis=1, level=1).round(4).to_string())
    print(pd.DataFrame(tuned).groupby("graph").agg(lambda x: list(x)).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
