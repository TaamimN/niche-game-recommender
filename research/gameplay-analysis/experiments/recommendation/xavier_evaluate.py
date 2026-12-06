
# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

 # ===============================================================
# file:     evaluate.py
# owner:    Xavier
# what:     checks if the KNN model is any good
# run:      python src/evaluate.py   (from the repo folder)
# status:   working (11/27)
# Takes ~1 minute. Prints 3 short checks.
# ===============================================================

# 3 checks:
#   1. taste test: do the results make sense to a gamer?
#   2. genre check: pick 5 games that share a genre tag, hide tag from model
#   3. niche check: do small games get recommended at all? (500 pretend players, top 20 each) 

from recommender.baselines.xavier import knn_model
from recommender.baselines.xavier.knn_model import games as g, row_of, split_tags, get_similar_games, ID_COL, NAME_COL, FEATURES_COL

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ===============================================================
# SETTINGS  🔧 change these to test. everything below uses them
# ===============================================================
SEED          = 42      # 🔧 random picks. change the number -> new pretend players
SHOW_TOP      = 5       # 🔧 taste test: how many results to print
CHECK_TOP     = 20      # 🔧 genre + niche checks: look at the top N
GENRE_PLAYERS = 40      # 🔧 pretend players per genre
NICHE_PLAYERS = 500     # 🔧 pretend players in the niche check
FEW_TAGS      = 10      # 🔧 under this many tags = "few tags"
SMALL_REVIEWS = None    # 🔧 None = bottom half. or a number, ex: 100
GENRES = ["strategy", "rpg", "puzzle", "horror", "racing", "shooter", "sports", "visual novel"]  # 🔧

rng = np.random.default_rng(SEED)
# ----- to revert back: run `git restore src/evaluate.py` in the repo folder -----


id_of = dict(zip(g[NAME_COL], g[ID_COL]))
name_of = dict(zip(g[ID_COL], g[NAME_COL]))
tagsets = g["tags"].apply(lambda s: set(split_tags(s)))


def recs(names, k=10):
    return [name_of[r["app_id"]] for r in get_similar_games([id_of[n] for n in names], k)]


# ----------------------------------------------
# 1. taste test: do the results make sense to a gamer?
# ----------------------------------------------
# pretend players with 5 picks each: show their top 5
print("\n1) TASTE TEST (top 5)")
players = {
    "souls-like fan": ["DARK SOULS™ III", "ELDEN RING", "Sekiro™: Shadows Die Twice - GOTY Edition",
                       "Hollow Knight", "DARK SOULS™ II"],
    "cozy fan": ["Stardew Valley", "Spiritfarer®: Farewell Edition", "Unpacking", "Moonstone Island", "Forager"],
    "strategy fan": ["Crusader Kings III", "Europa Universalis IV", "Sid Meier's Civilization® V",
                     "Total War: SHOGUN 2", "XCOM® 2"],
}
for who, picks in players.items():
    print(f"  {who}: {', '.join(recs(picks, SHOW_TOP))}")

# -----------------------------------------------
# 2. GENRE CHECK: pick 5 games that share a genre tag, HIDE that tag from the model,
#    and see how many of the top 20 have it anyway. Compare to picking 20 at random.
# -----------------------------------------------
def similar_without(tag, game_ids, top_k):
    # same model, but rebuilt with this one tag removed from every game
    tfidf = TfidfVectorizer(tokenizer=lambda s: [t for t in split_tags(s) if t != tag],
                            token_pattern=None, lowercase=False)
    saved = knn_model.game_vectors
    knn_model.game_vectors = tfidf.fit_transform(g[FEATURES_COL].astype(str))
    out = get_similar_games(game_ids, top_k)
    knn_model.game_vectors = saved
    return out

print(f"\n2) GENRE CHECK (% of top {CHECK_TOP} in the same genre)")
rows = []
for tag in GENRES:
    has = np.array([tag in s for s in tagsets])
    pool = np.where(has)[0]
    hits = []
    for _ in range(GENRE_PLAYERS):
        picks = rng.choice(pool, 5, replace=False)
        out = similar_without(tag, [int(g[ID_COL][i]) for i in picks], CHECK_TOP)
        hits.append(np.mean([has[row_of[r["app_id"]]] for r in out]))
    rows.append({"genre": tag, "random": f"{has.mean():.0%}", "model": f"{np.mean(hits):.0%}"})
print(pd.DataFrame(rows).to_string(index=False))

# -----------------------------------------------
# 3. NICHE CHECK: 500 pretend players. Which games never get recommended?
# -----------------------------------------------
print(f"\n3) NICHE CHECK ({NICHE_PLAYERS} pretend players, top {CHECK_TOP} each)")
count = np.zeros(len(g))
for _ in range(NICHE_PLAYERS):
    tag = rng.choice(["action", "indie", "strategy", "rpg", "puzzle", "simulation", "casual", "horror"])
    pool = np.where([tag in s for s in tagsets])[0]
    picks = rng.choice(pool, 5, replace=False)
    for r in get_similar_games([int(g[ID_COL][i]) for i in picks], CHECK_TOP):
        count[row_of[r["app_id"]]] += 1
thin = (g["tags"].str.split(",").str.len() < FEW_TAGS).to_numpy()
print(f"  games that got recommended at least once: {(count > 0).mean():.0%}")
print(f"  never recommended: few tags (<{FEW_TAGS}) {(count[thin] == 0).mean():.0%}  vs  normal {(count[~thin] == 0).mean():.0%}")

# small games by reviews (few reviews = small game)
reviews = g["review_count"].fillna(0).to_numpy()
small = reviews < (np.median(reviews) if SMALL_REVIEWS is None else SMALL_REVIEWS)         # bottom half = small
print(f"  never recommended: few reviews {(count[small] == 0).mean():.0%}  vs  many {(count[~small] == 0).mean():.0%}")