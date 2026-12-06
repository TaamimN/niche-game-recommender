
# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[3]))

# KNN model: Game DNA recommender (Xavier)
# - turns each game's tags into numbers (TF-IDF)
# - finds the games closest to the player's picks (KNN, cosine similarity)
# - Sal's API calls get_similar_games()

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------
# 1. load the games
# ---------------------------------------------------------------
# cleaned_games.csv comes from Alex's data_prep.ipynb (one row per game)
from config.workspace_paths import catalog
CSV_PATH = catalog("xavier")

# column names in the csv. if Alex renames one, change it here (head -1 cleaned_games.csv)
ID_COL = "steam_app_id"
NAME_COL = "name"
FEATURES_COL = "combined_features"

games = pd.read_csv(CSV_PATH)

# app_id -> row number, so we can find a game fast
row_of = {app_id: row for row, app_id in enumerate(games[ID_COL])}


# ---------------------------------------------------------------
# 2. turn tags into numbers (TF-IDF)
# ---------------------------------------------------------------
# ex: "Souls-like,Difficult,Indie" -> ["souls-like", "difficult", "indie"]
# splitting on commas keeps "open world" as one tag (not "open" + "world")
def split_tags(text):
    return [tag.strip().lower() for tag in str(text).split(",") if tag.strip()]

# TF-IDF = one column per tag, rare tags count more than common ones
#   "souls-like" (rare) > "indie" (on half the games)
tfidf = TfidfVectorizer(tokenizer=split_tags, token_pattern=None, lowercase=False)
game_vectors = tfidf.fit_transform(games[FEATURES_COL].astype(str))

# each row is scaled to length 1, so:
#   row A @ row B = cosine similarity (0 = nothing shared, 1 = same tags)


# ---------------------------------------------------------------
# 3. find similar games (KNN)
# ---------------------------------------------------------------
def get_similar_games(game_ids, top_k=200):
    """
    game_ids: app_ids the player likes (their 5 picks)
    top_k:    how many candidates to send to Sal's ranking step

    returns:  [{"app_id": 12, "similarity_score": 0.41}, ...] best first
    """
    # find the player's picks in the table (skip ids we don't have)
    picks = [row_of[g] for g in game_ids if g in row_of]
    if not picks:
        return []

    # similarity of every game to each pick, then the average
    #   a game close to several picks beats a game close to just one
    sims = (game_vectors[picks] @ game_vectors.T).toarray()
    avg_sim = sims.mean(axis=0)

    # never recommend the games they already picked
    avg_sim[picks] = -1

    # the top_k closest games = the "nearest neighbors"
    best_rows = np.argsort(-avg_sim)[:top_k]

    return [{"app_id": int(games.at[row, ID_COL]),
             "similarity_score": round(float(avg_sim[row]), 4)}
            for row in best_rows]

# steam links (no description in the csv -> link to the store page)
def steam_url(app_id):
    return f"https://store.steampowered.com/app/{app_id}/"

def steam_image(app_id):
    return f"https://cdn.akamai.steamstatic.com/steam/apps/{app_id}/header.jpg"

# ---------------------------------------------------------------
# 4. quick test: python src/knn_model.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    name_to_id = dict(zip(games[NAME_COL], games[ID_COL]))

    # EDIT: 🔧 any 5 games
    my_picks = ["DARK SOULS™ III", "ELDEN RING", "Hollow Knight",
                "Sekiro™: Shadows Die Twice - GOTY Edition", "DARK SOULS™ II"]
    print("picks:", my_picks, "\n")

    # EDIT: 🔧 how many to show
    results = get_similar_games([name_to_id[n] for n in my_picks], top_k=10)
    for r in results:
        name = games.at[row_of[r["app_id"]], NAME_COL]
        print(f'{r["similarity_score"]:.3f}  {name}')