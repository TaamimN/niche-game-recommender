# ===============================================================
# file:   build_map_data.py
# what:   makes data.json for the interactive game map (index.html)
# run:    python model/model-visuals/game-map/build_map_data.py   (from the repo folder)
# when:   after data/cleaned_games.csv or model/knn_model.py changes
# takes:  about 30 seconds
# ===============================================================
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                      # game-map -> model-visuals -> model -> repo
sys.path.insert(0, str(REPO))
from model import knn_model as km           # same TF-IDF vectors the app uses

from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

N_NEIGHBORS = 20                            # how many nearest games to store per game

games, X = km.games, km.game_vectors
names = games[km.NAME_COL].tolist()
n = len(games)

# 1. nearest neighbors: cosine similarity between every pair of games
#    (rows are already scaled to length 1, so a dot product = cosine)
sims = (X @ X.T).toarray()
np.fill_diagonal(sims, -1)                  # a game is never its own neighbor
nb = np.argsort(-sims, axis=1)[:, :N_NEIGHBORS]

# 2. map position: squeeze each game's ~2,700 numbers down to 2 so we can draw it
Z = TruncatedSVD(n_components=50, random_state=0).fit_transform(X)
xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=30, random_state=0).fit_transform(Z)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))

# 3. player tags (for "shared tags"), stored as numbers to keep the file small
tag_lists = [[t.strip() for t in str(s).split(",") if t.strip()] for s in games["tags"]]
vocab = sorted({t for tl in tag_lists for t in tl})
tid = {t: i for i, t in enumerate(vocab)}

pts = []
for i in range(n):
    pts.append([
        round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4),
        names[i],
        int(games.at[i, km.ID_COL]),
        int(games.at[i, "review_count"]),
        [tid[t] for t in tag_lists[i]],
        [int(j) for j in nb[i]],
        [round(float(sims[i, j]), 3) for j in nb[i]],
    ])

out = {"n": n, "tags": vocab, "pts": pts,
       "fields": ["x", "y", "name", "steam_app_id", "review_count", "tag_ids", "neighbor_rows", "neighbor_scores"]}
(HERE / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"wrote {HERE / 'data.json'}  ({n} games, {N_NEIGHBORS} neighbors each)")
