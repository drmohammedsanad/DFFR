# Degree bias on both sides of friend recommendation

Code for the paper "Degree fairness in friend recommendation for receivers and candidates" (under review).

The scripts build the Last.fm and Yelp friendship graphs, run eight friend recommenders and a degree re-ranking over ten seeds, and measure receiver- and candidate-side degree gaps and the effect of repeated acceptance.

## Setup

Python 3.12 on CPU. All experiments in the paper ran on one Windows 11 desktop
with 4 to 8 threads.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows with an MKL build of NumPy you may need `set KMP_DUPLICATE_LIB_OK=TRUE`.
Every script resumes from the result files it finds, so a run can be stopped and
restarted.

## Data

Download the raw files yourself (their licences do not allow redistribution) and
place them under `data/raw/`:

| Dataset | File(s) expected in `data/raw/` | Source |
|---|---|---|
| MovieLens-1M | `ml-1m/ratings.dat`, `ml-1m/movies.dat`, `ml-1m/users.dat` | https://grouplens.org/datasets/movielens/1m/ |
| Amazon Books | `Books_rating.csv` (columns `Id, Title, User_id, review/score, review/time`) | Kaggle, "Amazon Books Reviews": https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews |
| Douban movies | `moviereviews_cleaned.txt` (tab-separated, columns `user_id, movie_id, rating, time`) | Kaggle, "Douban dataset (rating+review+side information)", research use only: https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |
| Yelp | `yelp_extracted/yelp_academic_dataset_review.json`, `yelp_extracted/yelp_academic_dataset_business.json` | https://business.yelp.com/data/resources/open-dataset/ |

Then build the processed benchmarks (k-core filtering, Amazon edition merging):

```
python prepare_data.py              # or e.g.  python prepare_data.py ml1m
```

This writes `data/processed/`. Set `RSBENCH_DATA` to use another folder.
Results go to `results/` (set `RSBENCH_RESULTS` to change it).

Only the Yelp files are needed from this table.

## Reproducing the paper

Additional raw files in `data/raw/`:

| Dataset | Files | Source |
|---|---|---|
| Last.fm (HetRec 2011) | `lastfm/user_friends.dat`, `lastfm/user_artists.dat` | https://grouplens.org/datasets/hetrec-2011/ |
| Yelp users | `yelp_extracted/yelp_academic_dataset_user.json` | https://business.yelp.com/data/resources/open-dataset/ |

Build the Yelp rating subset first (`python prepare_data.py yelp`), then:

```
python -m experiments.prep_social
python -m experiments.p6_friend_fairness --graphs lastfm,yelp --seeds 0-9 --tag p6
python -m experiments.p6_warm_check --graphs yelp --seeds 0-9
python -m experiments.p6_peruser --graphs lastfm,yelp --seeds 0-9
python analysis/agg_p6.py
python analysis/tables_p6.py
python analysis/warm_p6.py
python analysis/thresholds_p6.py
```

## Outputs

`analysis/out/` holds the aggregated CSV files. Table and figure scripts write
LaTeX tables and PDF figures to `paper/` (set `PAPER_DIR` to change it). No
number in the paper is typed by hand: every table is produced by these scripts.

## Citation

[Citation to be added after publication.]

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
