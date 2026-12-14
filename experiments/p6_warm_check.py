"""Robustness check for P6: receiver-side degree gaps without cold users.

Graph scorers cannot rank anything for a user with no observed friend, so
cold users sit in the low-degree group with NDCG 0 and could inflate the gap.
This script rebuilds the same split as p6_friend_fairness.py for every seed,
re-scores the non-learned models (CN, AA, Jaccard, PPR, Taste, the hybrid with
the graph model and weight chosen in the main run, and the degree re-ranking)
and evaluates them on warm users only (observed degree >= 1).
The learned models (BPR-MF, LightGCN) are skipped; on Yelp they are not the
selected graph model. Output: results/<tag>/<graph>_warm_s<seed>.json
"""
import argparse
import json
import os

import numpy as np

from rsbench import config as C
from experiments.p6_friend_fairness import (degree_rerank, evaluate, load, s_aa, s_cn, s_jac, s_ppr,
                                            s_taste, split_edges, taste_matrix, topk, zrow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="yelp")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tag", default="p6")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    for g in a.graphs.split(","):
        e, nodes, taste = load(g)
        n = len(nodes)
        T = taste_matrix(taste, n)
        act = taste.groupby("node").weight.sum().reindex(range(n), fill_value=0).values \
            if g == "lastfm" else nodes.activity.values.astype(float)
        for seed in range(lo, hi + 1):
            out = os.path.join(C.RESULTS, a.tag, f"{g}_warm_s{seed}.json")
            main_res = os.path.join(C.RESULTS, a.tag, f"{g}_s{seed}.json")
            if os.path.exists(out) or not os.path.exists(main_res):
                continue
            tuned = json.load(open(main_res))["tuned"]
            best, beta = tuned["best_graph"], tuned["hybrid_beta"]["chosen"]
            lam = tuned["rerank_lambda"]["chosen"]
            Atr, Ava, Ate = split_edges(e, n, seed)
            Aseen = Atr + Ava
            users = np.where(np.asarray(Ate.sum(1)).ravel() > 0)[0]
            if len(users) > C.MAX_TEST_USERS:      # same sample as the main run
                users = np.sort(np.random.default_rng(seed).choice(users, C.MAX_TEST_USERS, replace=False))
            deg_seen = np.asarray(Aseen.sum(1)).ravel()
            warm = users[deg_seen[users] > 0]
            sc = {"CN": lambda U: s_cn(Aseen, U), "AA": lambda U: s_aa(Aseen, U),
                  "Jaccard": lambda U: s_jac(Aseen, U), "PPR": lambda U: s_ppr(Aseen, U),
                  "Taste": lambda U: s_taste(T, U)}
            res = {"graph": g, "seed": seed, "n_warm": int(len(warm)), "n_users": int(len(users)),
                   "best_graph": best, "results": {}}
            if best in sc:
                gf = sc[best]
                sc["Hybrid"] = lambda U: zrow(gf(U)) + beta * zrow(s_taste(T, U))
            for m, f in sc.items():
                res["results"][m] = evaluate(topk(f, Aseen, warm), warm, Ate, deg_seen, act)
            if best in sc and lam > 0:
                top = topk(sc[best], Aseen, warm, rerank=degree_rerank(deg_seen, lam))
                res["results"]["Graph+DegRerank"] = evaluate(top, warm, Ate, deg_seen, act)
            json.dump(res, open(out, "w"), indent=1)
            print(g, seed, {m: round(r["NDCG_highdeg"] - r["NDCG_lowdeg"], 4)
                            for m, r in res["results"].items()}, flush=True)


if __name__ == "__main__":
    main()
