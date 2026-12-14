"""P6 sensitivity of the receiver gap to the definition of degree groups.

Reads results/p6/<graph>_peruser_s*.npz (experiments/p6_peruser.py) and
recomputes Gap_deg = mean NDCG(high) - mean NDCG(low) for three group
definitions (quantiles of the degree of all nodes, as in the main analysis),
over all test users and over warm users only. Writes analysis/out/p6_thresholds.csv
and tables/thresholds.tex.
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
DEFS = {"median / top 20\\%": (0.5, 0.8), "bottom / top third": (1 / 3, 2 / 3),
        "bottom / top quarter": (0.25, 0.75)}
MODELS = ["CN", "AA", "Jaccard", "PPR", "Hybrid", "Graph+DegRerank", "Taste"]
GNAME = {"lastfm": "Last.fm", "yelp": "Yelp"}


def main():
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", "p6", "*_peruser_s*.npz")):
        g = os.path.basename(f).split("_")[0]
        seed = int(f.rsplit("_s", 1)[1].split(".")[0])
        z = np.load(f)
        deg, deg_all = z["deg"], z["deg_all"]
        for name, (ql, qh) in DEFS.items():
            lo_cut, hi_cut = np.quantile(deg_all, ql), np.quantile(deg_all, qh)
            for pop in ("all", "warm"):
                keep = np.ones(len(deg), bool) if pop == "all" else deg > 0
                lo, hi = keep & (deg <= lo_cut), keep & (deg > hi_cut)
                for m in MODELS:
                    if m in z.files and lo.any() and hi.any():
                        rows.append({"graph": g, "seed": seed, "groups": name, "users": pop, "model": m,
                                     "gap": z[m][hi].mean() - z[m][lo].mean()})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    s = df.groupby(["graph", "users", "groups", "model"]).gap.agg(["mean", "std", "count"]).reset_index()
    s.to_csv(os.path.join(OUT, "p6_thresholds.csv"), index=False)
    models = [m for m in MODELS if m in set(df.model)]
    head = " & ".join(m.replace("Graph+DegRerank", "Re-rank") for m in models)
    lines = [r"\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Receiver gap (NDCG@10 of high- minus low-degree receivers) under three definitions of the "
             r"degree groups, over all test users and over warm users; mean over ten seeds. Groups are quantiles of "
             r"the degree of all users. Re-rank: degree re-ranking of the selected graph model (PPR on Yelp; on "
             r"Last.fm the selected model is LightGCN, which is not re-scored here).}\label{tab:thresholds}",
             r"\begin{tabular}{lll" + "r" * len(models) + r"}\toprule",
             r"Graph & Users & Groups & " + head + r"\\\midrule"]
    for g in ["lastfm", "yelp"]:
        for pop in ["all", "warm"]:
            for name in DEFS:
                c = s[(s.graph == g) & (s.users == pop) & (s.groups == name)].set_index("model")["mean"]
                vals = " & ".join(f"{c[m]:+.3f}" if m in c else "--" for m in models)
                lines.append(f"{GNAME[g]} & {pop} & {name} & {vals}\\\\")
        lines.append(r"\midrule" if g == "lastfm" else "")
    lines += [r"\bottomrule\end{tabular}\end{table*}"]
    with open(os.path.join(MS, "tables", "thresholds.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(l for l in lines if l) + "\n")
    print(s.pivot_table(index=["graph", "users", "groups"], columns="model", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
