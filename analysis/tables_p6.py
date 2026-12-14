"""P6 (IEEE TCSS) tables and figures from analysis/out/p6_*.csv (run agg_p6.py first)."""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
ORDER = ["CN", "AA", "Jaccard", "PPR", "BPR-MF", "LightGCN", "Taste", "Hybrid", "Graph+DegRerank"]
LABEL = {"Graph+DegRerank": "Graph + re-rank", "BPR-MF": "BPR-MF"}
GNAME = {"lastfm": "Last.fm", "yelp": "Yelp"}
MNAME = {"NDCG@10": "NDCG@10", "NDCG_lowdeg": "NDCG$_{\\mathrm{low}}$", "gap_deg_signed": "Gap$_{\\deg}$",
         "exposure_gap": "Exp.\\ gap"}
COLS = [("NDCG@10", "NDCG@10", 3, 1), ("NDCG_lowdeg", "NDCG$_{\\mathrm{low}}$", 3, 1),
        ("gap_deg_signed", "Gap$_{\\deg}$", 3, 0), ("NDCG_cold", "NDCG$_{\\mathrm{cold}}$", 3, 1),
        ("exposure_gap", "Exp.\\ gap", 3, 0), ("exposure_gini", "Gini", 3, -1)]


def main():
    os.makedirs(os.path.join(MS, "tables"), exist_ok=True)
    os.makedirs(os.path.join(MS, "figures"), exist_ok=True)
    raw = pd.read_csv(os.path.join(OUT, "p6_raw.csv"))
    tests = pd.read_csv(os.path.join(OUT, "p6_tests.csv"))
    body = []
    for g in ["lastfm", "yelp"]:
        d = raw[raw.graph == g]
        if d.empty:
            continue
        ns = d.seed.nunique()
        m = d.groupby("model")[[c for c, *_ in COLS]].agg(["mean", "std"])
        body.append(f"\\multicolumn{{{len(COLS) + 1}}}{{l}}{{\\textit{{{GNAME[g]}}} ({ns} seeds)}}\\\\")
        best = {}
        for c, _, _, sgn in COLS:
            if sgn == 0:
                continue
            col = m[(c, "mean")]
            best[c] = col.idxmax() if sgn > 0 else col.idxmin()
        for mod in ORDER:
            if mod not in m.index:
                continue
            cells = []
            for c, _, dig, sgn in COLS:
                mu, sd = m.loc[mod, (c, "mean")], m.loc[mod, (c, "std")]
                s = f"{mu:.{dig}f}$\\pm${sd:.{dig}f}"
                if sgn != 0 and best.get(c) == mod:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            body.append(f"{LABEL.get(mod, mod)} & " + " & ".join(cells) + "\\\\")
        body.append("\\midrule")
    body = body[:-1]
    head = " & ".join(h for _, h, _, _ in COLS)
    tex = ("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
           "\\caption{Accuracy and degree fairness of friend recommenders (mean $\\pm$ std over seeds). "
           "NDCG$_{\\mathrm{low}}$: NDCG@10 for the 20\\% lowest-degree receivers; Gap$_{\\deg}$: NDCG of the 20\\% highest-degree receivers minus that of the "
           "low-degree receivers (positive: high-degree users are served better); NDCG$_{\\mathrm{cold}}$: NDCG@10 for test links whose candidate is "
           "low-degree; Exp.\\ gap: share of top-10 slots given to low-degree candidates minus their share of test links; "
           "Gini: exposure Gini over candidates. Bold: best mean per graph.}\\label{tab:main}\n"
           f"\\begin{{tabular}}{{l{'c' * len(COLS)}}}\\toprule\nModel & {head}\\\\\\midrule\n"
           + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    open(os.path.join(MS, "tables", "main.tex"), "w").write(tex)

    # tests table: Hybrid vs each model
    rows = []
    for g in ["lastfm", "yelp"]:
        t = tests[tests.graph == g]
        for met in ["NDCG@10", "NDCG_lowdeg", "gap_deg_signed", "exposure_gap"]:
            keep = {"lastfm": ("LightGCN", "Graph+DegRerank", "Taste"), "yelp": ("PPR", "Graph+DegRerank", "Taste")}[g]
            for _, r in t[(t.metric == met) & t.vs.isin(keep)].iterrows():
                rows.append((g, met, r))
    if rows:
        lines = []
        for g, met, r in rows:
            p = r["t_p_holm"]
            ps = "$<$0.001" if p < 0.001 else f"{p:.3f}"
            lines.append(f"{GNAME[g]} & {MNAME[met]} & {LABEL.get(r['vs'], r['vs'])} & {r['n']} & "
                         f"{r['diff']:+.4f} & {r['d_z']:+.2f} & {ps}\\\\")
        tt = ("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
              "\\caption{Hybrid minus the best graph model, the degree re-ranking and taste alone, paired over "
              "seeds (paired $t$; Holm correction over all eight comparisons with the hybrid within each graph and "
              "metric).}\\label{tab:tests}\n"
              "\\begin{tabular}{lllrrrr}\\toprule\nGraph & Metric & vs & $n$ & Diff. & $d_z$ & $p_{\\mathrm{Holm}}$\\\\\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
        open(os.path.join(MS, "tables", "tests.tex"), "w").write(tt)

    # feedback loop figure
    lp = os.path.join(OUT, "p6_loop.csv")
    if os.path.exists(lp):
        L = pd.read_csv(lp, header=[0, 1], index_col=[0, 1, 2])
        graphs = [g for g in ["lastfm", "yelp"] if g in L.index.get_level_values(0)]
        fig, axes = plt.subplots(1, 2 * len(graphs), figsize=(3.4 * len(graphs) * 2, 2.6))
        axes = np.atleast_1d(axes)
        for gi, g in enumerate(graphs):
            sub = L.loc[g]
            for mod in sub.index.get_level_values(0).unique():
                s = sub.loc[mod]
                for k, met in enumerate(["degree_gini", "rec_to_lowdeg"]):
                    ax = axes[2 * gi + k]
                    ax.errorbar(s.index, s[(met, "mean")], yerr=s[(met, "std")], label=LABEL.get(mod, mod),
                                marker="o", ms=3, lw=1, capsize=2)
                    ax.set_title(f"{GNAME[g]}: " + ("degree Gini" if k == 0 else "share of recs to low-degree"),
                                 fontsize=8)
                    ax.set_xlabel("round", fontsize=8)
                    ax.tick_params(labelsize=7)
        axes[0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(MS, "figures", "loop.pdf"))
    print("P6 tables/figures written")


if __name__ == "__main__":
    main()
