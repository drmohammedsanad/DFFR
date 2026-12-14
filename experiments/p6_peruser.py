"""Per-user NDCG@10 for the P6 group-threshold sensitivity check.

Rebuilds the split of p6_friend_fairness.py for each seed, re-scores the
non-learned models (CN, AA, Jaccard, PPR, Taste; the hybrid and the degree
re-ranking when the selected graph model is non-learned) and saves, for every
test user, the observed degree and the NDCG@10 of each model, so that the
receiver gap can be recomputed for any choice of degree groups.
Output: results/<tag>/<graph>_peruser_s<seed>.npz
"""
import argparse
import json
import os

import numpy as np

from rsbench import config as C
from experiments.p6_friend_fairness import (K, degree_rerank, load, s_aa, s_cn, s_jac, s_ppr, s_taste,
                                            split_edges, taste_matrix, topk, zrow)


def ndcg_per_user(top, users, Aeval):
    disc = 1 / np.log2(np.arange(2, K + 2))
    out = np.zeros(len(users))
    for i, u in enumerate(users):
        rel = set(Aeval[u].indices)
        h = np.array([x in rel for x in top[i]], float)
        out[i] = (h * disc).sum() / disc[:min(len(rel), K)].sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="lastfm,yelp")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tag", default="p6")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    for g in a.graphs.split(","):
        e, nodes, taste = load(g)
        n = len(nodes)
        T = taste_matrix(taste, n)
        for seed in range(lo, hi + 1):
            out = os.path.join(C.RESULTS, a.tag, f"{g}_peruser_s{seed}.npz")
            main_res = os.path.join(C.RESULTS, a.tag, f"{g}_s{seed}.json")
            if os.path.exists(out) or not os.path.exists(main_res):
                continue
            tuned = json.load(open(main_res))["tuned"]
            best, beta = tuned["best_graph"], tuned["hybrid_beta"]["chosen"]
            lam = tuned["rerank_lambda"]["chosen"]
            Atr, Ava, Ate = split_edges(e, n, seed)
            Aseen = Atr + Ava
            users = np.where(np.asarray(Ate.sum(1)).ravel() > 0)[0]
            if len(users) > C.MAX_TEST_USERS:
                users = np.sort(np.random.default_rng(seed).choice(users, C.MAX_TEST_USERS, replace=False))
            deg_seen = np.asarray(Aseen.sum(1)).ravel()
            sc = {"CN": lambda U: s_cn(Aseen, U), "AA": lambda U: s_aa(Aseen, U),
                  "Jaccard": lambda U: s_jac(Aseen, U), "PPR": lambda U: s_ppr(Aseen, U),
                  "Taste": lambda U: s_taste(T, U)}
            if best in sc:
                gf = sc[best]
                sc["Hybrid"] = lambda U: zrow(gf(U)) + beta * zrow(s_taste(T, U))
            res = {m: ndcg_per_user(topk(f, Aseen, users), users, Ate) for m, f in sc.items()}
            if best in sc and lam > 0:
                res["Graph+DegRerank"] = ndcg_per_user(
                    topk(sc[best], Aseen, users, rerank=degree_rerank(deg_seen, lam)), users, Ate)
            np.savez_compressed(out, users=users, deg=deg_seen[users], deg_all=deg_seen, **res)
            print(g, seed, {m: round(float(v.mean()), 4) for m, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
