"""Build the two friendship graphs used in P6 from data already on disk.

lastfm  HetRec 2011 Last.fm: user_friends.dat (undirected) + user_artists.dat
        (listening counts) as the behavioural ("taste") signal.
yelp    Yelp Open Dataset user.json 'friends' field, restricted to the users of
        the 10-core Yelp rating subset written by prepare_data.py (yelp.csv); taste signal = that subset's ratings.

Output in data_social/: <name>_edges.csv (u,v with u<v, node ids 0..n-1),
<name>_taste.csv (node,item,weight), <name>_nodes.csv (node,raw_id,degree,activity).
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data_social")
LASTFM = os.environ.get("LASTFM_RAW", os.path.join(ROOT, "data", "raw", "lastfm"))
YELP_USER = os.path.join(ROOT, "data", "raw", "yelp_extracted", "yelp_academic_dataset_user.json")
YELP_CSV = os.path.join(ROOT, "data", "processed", "yelp.csv")


def finish(name, edges, taste, raw_ids):
    """edges: array of raw-id pairs; taste: DataFrame raw_user,item,weight."""
    idx = {r: k for k, r in enumerate(raw_ids)}
    e = np.array([(idx[a], idx[b]) for a, b in edges if a in idx and b in idx and a != b])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    # keep nodes with at least one friend
    deg = np.bincount(e.ravel(), minlength=len(raw_ids))
    keep = np.where(deg > 0)[0]
    remap = -np.ones(len(raw_ids), dtype=int)
    remap[keep] = np.arange(len(keep))
    e = remap[e]
    raw_keep = [raw_ids[k] for k in keep]
    taste = taste[taste.raw_user.isin(set(raw_keep))].copy()
    nidx = {r: k for k, r in enumerate(raw_keep)}
    taste["node"] = taste.raw_user.map(nidx)
    act = taste.groupby("node").size().reindex(range(len(keep)), fill_value=0).values
    deg = np.bincount(e.ravel(), minlength=len(keep))
    pd.DataFrame(e, columns=["u", "v"]).to_csv(os.path.join(OUT, f"{name}_edges.csv"), index=False)
    taste[["node", "item", "weight"]].to_csv(os.path.join(OUT, f"{name}_taste.csv"), index=False)
    pd.DataFrame({"node": range(len(keep)), "raw_id": raw_keep, "degree": deg, "activity": act}) \
        .to_csv(os.path.join(OUT, f"{name}_nodes.csv"), index=False)
    print(name, "nodes", len(keep), "edges", len(e), "mean degree", round(deg.mean(), 2),
          "taste rows", len(taste))


def lastfm():
    fr = pd.read_csv(os.path.join(LASTFM, "user_friends.dat"), sep="\t")
    ua = pd.read_csv(os.path.join(LASTFM, "user_artists.dat"), sep="\t")
    ids = sorted(set(fr.userID) | set(fr.friendID) | set(ua.userID))
    taste = pd.DataFrame({"raw_user": ua.userID, "item": ua.artistID,
                          "weight": np.log1p(ua.weight.astype(float))})
    finish("lastfm", zip(fr.userID, fr.friendID), taste, ids)


def yelp():
    df = pd.read_csv(YELP_CSV, usecols=["user", "item", "rating"])
    users = set(df.user.astype(str))
    edges = []
    with open(YELP_USER, encoding="utf-8") as f:
        for n, line in enumerate(f):
            r = json.loads(line)
            u = r["user_id"]
            if u not in users or r.get("friends") in (None, "None", ""):
                continue
            for v in r["friends"].split(", "):
                if v in users:
                    edges.append((u, v))
            if n % 500000 == 0:
                print("  read", n, "users;", len(edges), "edges", flush=True)
    taste = pd.DataFrame({"raw_user": df.user.astype(str), "item": df.item, "weight": df.rating.astype(float)})
    finish("yelp", edges, taste, sorted(users))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lastfm()
    yelp()
