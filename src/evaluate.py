"""Quick checks for the KNN model. Run from the repo folder:  python src/evaluate.py
Takes ~1 minute. Prints 3 short checks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knn_model import GameKNN, _split_on_commas

rng = np.random.default_rng(42)          # same random picks every run
m = GameKNN()
g = m.games
id_of = dict(zip(g["name"], g["app_id"]))
name_of = dict(zip(g["app_id"], g["name"]))
tagsets = g["tags"].apply(lambda s: set(_split_on_commas(s)))


def recs(names, k=10):
    return [name_of[r["app_id"]] for r in m.get_similar_games([id_of[n] for n in names], k)]


# 1. TASTE TEST: do the results make sense to a gamer?
print("\n1) TASTE TEST (top 5)")
players = {
    "souls-like fan": ["DARK SOULS™ III", "ELDEN RING", "Sekiro™: Shadows Die Twice - GOTY Edition",
                       "Hollow Knight", "DARK SOULS™ II"],
    "cozy fan": ["Stardew Valley", "Spiritfarer®: Farewell Edition", "Unpacking", "Moonstone Island", "Forager"],
    "strategy fan": ["Crusader Kings III", "Europa Universalis IV", "Sid Meier's Civilization® V",
                     "Total War: SHOGUN 2", "XCOM® 2"],
}
for who, picks in players.items():
    print(f"  {who}: {', '.join(recs(picks, 5))}")


# 2. GENRE CHECK: pick 5 games that share a genre tag, HIDE that tag from the model,
#    and see how many of the top 20 have it anyway. Compare to picking 20 at random.
def model_without(tag):
    k = GameKNN.__new__(GameKNN)
    k.games, k.row_of = g, m.row_of
    k.vectorizer = TfidfVectorizer(tokenizer=lambda s: [t for t in _split_on_commas(s) if t != tag],
                                   token_pattern=None, lowercase=False)
    k.matrix = k.vectorizer.fit_transform(g["combined_features"].astype(str))
    return k

print("\n2) GENRE CHECK (% of top 20 in the same genre)")
rows = []
for tag in ["strategy", "rpg", "puzzle", "horror", "racing", "shooter", "sports", "visual novel"]:
    has = np.array([tag in s for s in tagsets])
    pool = np.where(has)[0]
    k = model_without(tag)
    hits = []
    for _ in range(40):
        picks = rng.choice(pool, 5, replace=False)
        out = k.get_similar_games([int(g["app_id"][i]) for i in picks], 20)
        hits.append(np.mean([has[k.row_of[r["app_id"]]] for r in out]))
    rows.append({"genre": tag, "random": f"{has.mean():.0%}", "model": f"{np.mean(hits):.0%}"})
print(pd.DataFrame(rows).to_string(index=False))


# 3. NICHE CHECK: 500 pretend players. Which games never get recommended?
print("\n3) NICHE CHECK (500 pretend players, top 20 each)")
count = np.zeros(len(g))
for _ in range(500):
    tag = rng.choice(["action", "indie", "strategy", "rpg", "puzzle", "simulation", "casual", "horror"])
    pool = np.where([tag in s for s in tagsets])[0]
    picks = rng.choice(pool, 5, replace=False)
    for r in m.get_similar_games([int(g["app_id"][i]) for i in picks], 20):
        count[m.row_of[r["app_id"]]] += 1
thin = (g["tags"].str.split(",").str.len() < 10).to_numpy()
print(f"  games that got recommended at least once: {(count > 0).mean():.0%}")
print(f"  never recommended: few tags (<10) {(count[thin] == 0).mean():.0%}  vs  normal {(count[~thin] == 0).mean():.0%}")