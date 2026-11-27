"""Game DNA - TF-IDF + KNN candidate model (Xavier)
get_similar_games(game_ids, top_k=200) -> [{"app_id": ..., "similarity_score": ...}], best first."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Where Alex's CSV lives, relative to the repo folder. Change if needed.
CSV_PATH = Path(__file__).resolve().parent.parent / "cleaned_games.csv"


def _split_on_commas(text):
    """'Open World, Souls-like' -> ['open world', 'souls-like'] (keeps multi-word tags whole)."""
    return [t.strip().lower() for t in str(text).split(",") if t.strip()]


class GameKNN:
    def __init__(self, csv_path=CSV_PATH):
        raw = pd.read_csv(csv_path).dropna(subset=["app_id", "name", "combined_features"])
        raw["app_id"] = raw["app_id"].astype(int)
        # same game can be on several rows with different app_ids:
        # keep one row per name, and point ALL of its app_ids at that row
        g = raw.drop_duplicates(subset="name").reset_index(drop=True)
        self.games = g
        row_by_name = {n: i for i, n in enumerate(g["name"])}
        self.row_of = {a: row_by_name[n] for a, n in zip(raw["app_id"], raw["name"])}

        # comma list of tags -> one token per tag; plain sentences -> normal words
        if g["combined_features"].astype(str).str.contains(",").mean() > 0.5:
            self.vectorizer = TfidfVectorizer(tokenizer=_split_on_commas, token_pattern=None, lowercase=False)
        else:
            self.vectorizer = TfidfVectorizer(stop_words="english")

        # one row per game; rows are scaled to length 1, so row @ row = cosine similarity
        self.matrix = self.vectorizer.fit_transform(g["combined_features"].astype(str))
        

    def get_similar_games(self, game_ids, top_k=200):
        liked = list(dict.fromkeys(self.row_of[a] for a in game_ids if a in self.row_of))
        missing = [a for a in game_ids if a not in self.row_of]
        if missing:
            print(f"warning: not in catalog, skipped: {missing}")
        if not liked:
            return []
        # average similarity to all liked games (0 to 1); close to several picks = higher
        sims = (self.matrix[liked] @ self.matrix.T).toarray().mean(axis=0)
        sims[liked] = -1                      # never return the player's own picks
        top_k = min(top_k, len(sims) - len(liked))
        best = np.argsort(-sims)[:top_k]
        return [{"app_id": int(self.games.at[i, "app_id"]),
                 "similarity_score": round(float(sims[i]), 4)} for i in best]


_model = None
def get_similar_games(game_ids, top_k=200):
    """What Sal's API calls. Loads the CSV once, then reuses it."""
    global _model
    if _model is None:
        _model = GameKNN()
    return _model.get_similar_games(game_ids, top_k)


if __name__ == "__main__":
    m = GameKNN()
    picks = m.games["app_id"].head(5).tolist()
    print("liked:", m.games.set_index("app_id").loc[picks, "name"].tolist())
    for r in m.get_similar_games(picks, top_k=10):
        print(f'{r["similarity_score"]:.3f}  {m.games.at[m.row_of[r["app_id"]], "name"]}')