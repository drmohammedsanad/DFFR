"""P6 (IEEE TCSS): who gets friend suggestions?

Two-sided degree fairness of friend recommendation on two real friendship
graphs (Last.fm HetRec, Yelp), and whether a behavioural taste signal closes
the gap for low-degree users.

Receiver side: accuracy (Recall@10, NDCG@10 on held-out friendships) by
               train-degree group (bottom 50% / top 20%) and by activity.
Candidate side: share of recommendation slots given to low-degree candidates,
               against their share of held-out friendships (demand), and Gini
               of candidate exposure.
Dynamics:      a 5-round acceptance loop (each user accepts the top-1 suggestion
               with probability 0.5); degree Gini and low-degree exposure tracked.

Recommenders: CN, Adamic-Adar, Jaccard, personalised PageRank (PPR), BPR-MF,
LightGCN, Taste (cosine of behaviour vectors), Hybrid (z-scored graph score +
beta * taste, beta tuned on validation), and a degree-aware re-ranking of the
best graph model (lambda tuned on validation for a <=2% NDCG loss).

10 seeds: each seed re-draws the 80/10/10 edge split and the model init.
Output: results/p6/<graph>_s<seed>.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from rsbench import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_social")
K = 10


# ---------------------------------------------------------------- data
def load(name):
    e = pd.read_csv(os.path.join(DATA, f"{name}_edges.csv")).values
    nodes = pd.read_csv(os.path.join(DATA, f"{name}_nodes.csv"))
    taste = pd.read_csv(os.path.join(DATA, f"{name}_taste.csv"))
    return e, nodes, taste


def split_edges(e, n, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(e))
    a, b = int(0.8 * len(e)), int(0.9 * len(e))
    tr, va, te = e[perm[:a]], e[perm[a:b]], e[perm[b:]]

    def sym(x):
        r = np.concatenate([x[:, 0], x[:, 1]]); c = np.concatenate([x[:, 1], x[:, 0]])
        return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
    return sym(tr), sym(va), sym(te)


def taste_matrix(taste, n):
    m = sp.csr_matrix((taste.weight.values.astype(np.float32),
                       (taste.node.values, pd.factorize(taste.item)[0])), shape=(n, taste.item.nunique()))
    # tf-idf style down-weighting of very common items, then L2 rows
    df = np.asarray((m > 0).sum(0)).ravel()
    idf = np.log((1 + n) / (1 + df)).astype(np.float32)
    m = m @ sp.diags(idf)
    norms = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()) + 1e-9
    return sp.diags(1 / norms) @ m


# ---------------------------------------------------------------- scorers
def s_cn(A, U):
    return (A[U] @ A).toarray()


def s_aa(A, U):
    deg = np.asarray(A.sum(1)).ravel()
    w = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0).astype(np.float32)
    return (A[U] @ sp.diags(w) @ A).toarray()


def s_jac(A, U):
    inter = (A[U] @ A).toarray()
    deg = np.asarray(A.sum(1)).ravel()
    return inter / np.maximum(deg[U][:, None] + deg[None, :] - inter, 1)


def s_ppr(A, U, alpha=0.15, steps=15):
    deg = np.asarray(A.sum(1)).ravel()
    P = (sp.diags(1 / np.maximum(deg, 1)) @ A).T.tocsr()   # column-stochastic
    X = np.zeros((A.shape[0], len(U)), np.float32); X[U, np.arange(len(U))] = 1
    R = alpha * X.copy(); cur = X
    for _ in range(steps):
        cur = (1 - alpha) * (P @ cur)
        R += alpha * cur
    return R.T


def s_taste(T, U):
    return (T[U] @ T.T).toarray()


def train_emb(A, seed, k=64, layers=0, epochs=60, lr=5e-3, reg=1e-4, Aval=None):
    """BPR on the symmetric friendship graph; layers>0 = LightGCN propagation.
    Early stopping on validation Recall@10 (checked every 5 epochs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    E = torch.nn.Parameter(torch.randn(n, k) * 0.1)
    opt = torch.optim.Adam([E], lr=lr)
    deg = np.asarray(A.sum(1)).ravel()
    d = 1 / np.sqrt(np.maximum(deg, 1))
    L = (sp.diags(d) @ A @ sp.diags(d)).tocoo()
    Lt = torch.sparse_coo_tensor(np.vstack([L.row, L.col]), L.data.astype(np.float32), (n, n)).coalesce()

    def emb():
        if layers == 0:
            return E
        out, cur = E, E
        for _ in range(layers):
            cur = torch.sparse.mm(Lt, cur)
            out = out + cur
        return out / (layers + 1)

    coo = A.tocoo()
    src, dst = coo.row, coo.col
    best, best_E, bad = -1, None, 0
    for ep in range(epochs):
        perm = rng.permutation(len(src))
        for s in range(0, len(perm), 4096):
            b = perm[s:s + 4096]
            u = torch.as_tensor(src[b]); p = torch.as_tensor(dst[b])
            q = torch.as_tensor(rng.integers(0, n, len(b)))
            Z = emb()
            x = (Z[u] * Z[p]).sum(1) - (Z[u] * Z[q]).sum(1)
            loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (E[u].pow(2).sum() + E[p].pow(2).sum()
                                                                     + E[q].pow(2).sum()) / len(b)
            opt.zero_grad(); loss.backward(); opt.step()
        if Aval is not None and (ep + 1) % 5 == 0:
            with torch.no_grad():
                Z = emb().numpy()
            r = recall_quick(lambda U: Z[U] @ Z.T, A, Aval)
            if r > best:
                best, best_E, bad = r, Z.copy(), 0
            else:
                bad += 1
                if bad >= 3:
                    break
    if best_E is None:
        with torch.no_grad():
            best_E = emb().numpy()
    return best_E


def recall_quick(score_fn, A, Aeval, cap=2000):
    users = np.where(np.asarray(Aeval.sum(1)).ravel() > 0)[0]
    users = users[np.random.default_rng(0).permutation(len(users))[:cap]]
    top = topk(score_fn, A, users)
    rec = [len(set(top[i]) & set(Aeval[u].indices)) / len(Aeval[u].indices) for i, u in enumerate(users)]
    return float(np.mean(rec))


def topk(score_fn, A, users, batch=512, rerank=None):
    out = np.zeros((len(users), K), dtype=np.int64)
    for s in range(0, len(users), batch):
        U = np.asarray(users[s:s + batch])
        S = np.array(score_fn(U), dtype=np.float64, copy=True)
        if rerank is not None:
            S = rerank(S)
        S[np.arange(len(U)), U] = -np.inf
        ex = A[U].tocoo()
        S[ex.row, ex.col] = -np.inf
        t = np.argpartition(-S, K, axis=1)[:, :K]
        o = np.argsort(-S[np.arange(len(U))[:, None], t], axis=1)
        out[s:s + len(U)] = t[np.arange(len(U))[:, None], o]
    return out


def zrow(S):
    m = S.mean(1, keepdims=True); sd = S.std(1, keepdims=True) + 1e-9
    return (S - m) / sd


# ---------------------------------------------------------------- metrics
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else 0.0


def evaluate(top, users, Aeval, deg_tr, act):
    disc = 1 / np.log2(np.arange(2, K + 2))
    rec, nd = [], []
    for i, u in enumerate(users):
        rel = set(Aeval[u].indices)
        h = np.array([x in rel for x in top[i]], float)
        rec.append(h.sum() / len(rel))
        nd.append((h * disc).sum() / disc[:min(len(rel), K)].sum())
    rec, nd = np.array(rec), np.array(nd)
    du = deg_tr[users]
    lo_cut, hi_cut = np.quantile(deg_tr, 0.5), np.quantile(deg_tr, 0.8)
    lo, hi = du <= lo_cut, du > hi_cut
    # top 20% most active users (rank-based, ties broken by a fixed random order)
    order = np.lexsort((np.random.default_rng(1).random(len(act)), -act))
    hi_act = np.zeros(len(act), bool); hi_act[order[:int(0.2 * len(act))]] = True
    a_hi = hi_act[users]
    out = {"Recall@10": rec.mean(), "NDCG@10": nd.mean(),
           "NDCG_lowdeg": nd[lo].mean(), "NDCG_highdeg": nd[hi].mean(),
           "UGF_degree": abs(nd[hi].mean() - nd[lo].mean()),
           "NDCG_lowact": nd[~a_hi].mean(), "NDCG_highact": nd[a_hi].mean(),
           "UGF_activity": abs(nd[a_hi].mean() - nd[~a_hi].mean()),
           "NDCG_cold": float(nd[du == 0].mean()) if (du == 0).any() else float("nan"),
           "n_cold": int((du == 0).sum()), "n_users": len(users)}
    # candidate side
    flat = top.ravel()
    low_c = deg_tr <= lo_cut
    expo = np.bincount(flat, minlength=len(deg_tr)).astype(float)
    dem = np.asarray(Aeval[users].sum(0)).ravel()
    out["exposure_lowdeg_share"] = float(low_c[flat].mean())
    out["demand_lowdeg_share"] = float(dem[low_c].sum() / dem.sum())
    out["exposure_gap"] = out["demand_lowdeg_share"] - out["exposure_lowdeg_share"]
    out["exposure_gini"] = gini(expo)
    out["coverage"] = float((expo > 0).mean())
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def degree_rerank(deg_tr, lam):
    boost = (1 / np.log2(2 + deg_tr)).astype(np.float64)

    def f(S):
        return zrow(S) + lam * boost[None, :]
    return f


def feedback_loop(score_fn, A, seed, rounds=5, p=0.5):
    rng = np.random.default_rng(seed)
    A = A.tolil(copy=True)
    n = A.shape[0]
    hist = []
    for r in range(rounds + 1):
        Acsr = A.tocsr()
        deg = np.asarray(Acsr.sum(1)).ravel()
        hist.append({"round": r, "degree_gini": gini(deg), "mean_degree": float(deg.mean())})
        if r == rounds:
            break
        users = np.arange(n)
        top = topk(lambda U: score_fn(Acsr, U), Acsr, users)
        low = deg <= np.quantile(deg, 0.5)
        hist[-1]["rec_to_lowdeg"] = float(low[top[:, 0]].mean())
        acc = rng.random(n) < p
        for u in np.where(acc)[0]:
            v = int(top[u, 0]); A[u, v] = 1; A[v, u] = 1
    return hist


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="lastfm,yelp")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tag", default="p6")
    ap.add_argument("--loop", type=int, default=1, help="run the feedback loop (1/0)")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    os.makedirs(os.path.join(C.RESULTS, a.tag), exist_ok=True)
    torch.set_num_threads(6)
    for g in a.graphs.split(","):
        e, nodes, taste = load(g)
        n = len(nodes)
        T = taste_matrix(taste, n)
        # activity = total behavioural volume (Last.fm: log listening counts; Yelp: ratings)
        act = taste.groupby("node").weight.sum().reindex(range(n), fill_value=0).values \
            if g == "lastfm" else nodes.activity.values.astype(float)
        for seed in range(lo, hi + 1):
            path = os.path.join(C.RESULTS, a.tag, f"{g}_s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            Atr, Ava, Ate = split_edges(e, n, seed)
            deg_tr = np.asarray(Atr.sum(1)).ravel()
            Aseen = Atr + Ava
            users = np.where(np.asarray(Ate.sum(1)).ravel() > 0)[0]
            if len(users) > C.MAX_TEST_USERS:
                users = np.sort(np.random.default_rng(seed).choice(users, C.MAX_TEST_USERS, replace=False))
            res = {"graph": g, "seed": seed, "n": n, "edges": int(len(e)), "results": {}, "tuned": {}}
            # validation-time scorers use the train graph only
            Zb = train_emb(Atr, seed, layers=0, Aval=Ava)
            Zl = train_emb(Atr, seed, layers=2, Aval=Ava)
            scorers = {"CN": lambda U: s_cn(Atr, U), "AA": lambda U: s_aa(Atr, U),
                       "Jaccard": lambda U: s_jac(Atr, U), "PPR": lambda U: s_ppr(Atr, U),
                       "BPR-MF": lambda U: Zb[U] @ Zb.T, "LightGCN": lambda U: Zl[U] @ Zl.T,
                       "Taste": lambda U: s_taste(T, U)}
            # pick the best graph model on validation, tune hybrid beta and re-rank lambda
            val = {m: recall_quick(f, Atr, Ava) for m, f in scorers.items()}
            best_graph = max(["CN", "AA", "Jaccard", "PPR", "BPR-MF", "LightGCN"], key=val.get)
            res["tuned"]["val_recall"] = val
            res["tuned"]["best_graph"] = best_graph
            gfun = scorers[best_graph]
            bvals = {b: recall_quick(lambda U, b=b: zrow(gfun(U)) + b * zrow(s_taste(T, U)), Atr, Ava)
                     for b in (0.1, 0.25, 0.5, 1.0)}
            beta = max(bvals, key=bvals.get)
            res["tuned"]["hybrid_beta"] = {"grid": bvals, "chosen": beta}
            scorers["Hybrid"] = lambda U: zrow(gfun(U)) + beta * zrow(s_taste(T, U))
            # re-rank lambda: largest value whose validation recall stays within 2% of no re-rank
            lam_ok = 0.0; lgrid = {}
            users_v = np.where(np.asarray(Ava.sum(1)).ravel() > 0)[0][:2000]
            tv = topk(gfun, Atr, users_v)
            base_r = float(np.mean([len(set(tv[i]) & set(Ava[u].indices)) / len(Ava[u].indices)
                                    for i, u in enumerate(users_v)]))
            for lam in (0.25, 0.5, 1.0, 2.0):
                tv = topk(gfun, Atr, users_v, rerank=degree_rerank(deg_tr, lam))
                r = float(np.mean([len(set(tv[i]) & set(Ava[u].indices)) / len(Ava[u].indices)
                                   for i, u in enumerate(users_v)]))
                lgrid[lam] = r
                if r >= 0.98 * base_r:
                    lam_ok = lam
            res["tuned"]["rerank_lambda"] = {"grid": lgrid, "chosen": lam_ok}
            # test-time: models see train+val edges (embeddings stay as trained)
            test_scorers = {"CN": lambda U: s_cn(Aseen, U), "AA": lambda U: s_aa(Aseen, U),
                            "Jaccard": lambda U: s_jac(Aseen, U), "PPR": lambda U: s_ppr(Aseen, U),
                            "BPR-MF": scorers["BPR-MF"], "LightGCN": scorers["LightGCN"],
                            "Taste": scorers["Taste"]}
            gtest = test_scorers[best_graph]
            test_scorers["Hybrid"] = lambda U: zrow(gtest(U)) + beta * zrow(s_taste(T, U))
            deg_seen = np.asarray(Aseen.sum(1)).ravel()
            for m, f in test_scorers.items():
                top = topk(f, Aseen, users)
                res["results"][m] = evaluate(top, users, Ate, deg_seen, act)
            if lam_ok > 0:
                top = topk(gtest, Aseen, users, rerank=degree_rerank(deg_seen, lam_ok))
                res["results"][f"{best_graph}+DegRerank"] = evaluate(top, users, Ate, deg_seen, act)
            if a.loop and n <= 5000:
                res["loop"] = {m: feedback_loop(fn, Aseen, seed) for m, fn in
                               {"CN": s_cn, "PPR": s_ppr, "AA": s_aa,
                                "Hybrid-CN": lambda A_, U: zrow(s_cn(A_, U)) + beta * zrow(s_taste(T, U))}.items()}
            res["secs"] = round(time.time() - t0, 1)
            json.dump(res, open(path, "w"), indent=1)
            print(g, seed, best_graph, {m: round(r["NDCG@10"], 4) for m, r in res["results"].items()},
                  f"{res['secs']}s", flush=True)


if __name__ == "__main__":
    main()
