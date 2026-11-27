# Recommendation API (Sal's part)

A small **FastAPI** service coordinating the team's game recommender. It accepts
selected game IDs and a desired niche score, asks Xavier's model for candidate
games, reranks them against Alex's cleaned catalog, and returns JSON for Taamim's
frontend. No database, account, or server-side session is needed.

## Setup

Run commands from the **repository root** with Python 3.10+:

```bash
python -m pip install -r requirements.txt
# First, merge Alex's cleaned_games.csv or provide a games_final.csv.
# For now, use the opt-in demonstration candidate generator:
export RECOMMENDER_MODULE=backend.demo_recommender   # Windows PowerShell: $env:RECOMMENDER_MODULE="backend.demo_recommender"
python -m uvicorn backend.app:app --reload
```

Open `http://localhost:8000/docs` for the interactive Swagger UI.

`GET /health` reports whether the dataset and candidate module are available.
`GET /games?q=stardew&limit=20` supports the frontend's game selector and returns
IDs from the **same catalog used by the recommendations**.

## Frontend contract

`POST /recommendations` with JSON:

```json
{
  "game_ids": [1, 20, 90, 134, 605],
  "niche_preference": 0.8,
  "exclude_ids": [],
  "limit": 20
}
```

- `game_ids`: 1–20 **unique internal catalog IDs** (at least one required).
- `niche_preference`: number in `[0,1]`; 0 = mainstream, 1 = niche.
- `exclude_ids`: previously shown IDs, to ask for another list without a session.
- `limit`: 1–20, defaults to 20.

An example response shape (illustrative IDs, not real recommendations):

```json
{
  "recommendations": [
    {
      "app_id": 44,
      "name": "Example Game",
      "tags": "RPG, Indie",
      "niche_score": 0.8,
      "positive_ratio": 0.91,
      "similarity_score": 0.86,
      "niche_match": 1.0,
      "score": 0.909
    }
  ],
  "count": 1,
  "niche_preference": 0.8
}
```

For "more like these", append already displayed IDs to `exclude_ids` and submit
again with unchanged `game_ids` and `niche_preference`. The server excludes
previously shown games and their duplicate titles. If too few candidates remain,
`count` may be less than `limit`.

Errors: 422 invalid/unknown game IDs or request; 503 missing CSV/model; 502
bad or failed candidate model. Search errors also return 503 if CSV missing.

## Integrating Alex's CSV

Look for, in order: `games_final.csv`, `cleaned_games.csv`,
`data/games_final.csv`, or `data/cleaned_games.csv` at repo root. Override
using `GAMES_CSV=/absolute/or/relative/file.csv`.

Required headers (exact):

```text
app_id,name,combined_features,niche_score,positive_ratio,tags
```

Both numeric scores must be in `[0,1]`; IDs must be unique positive integers.
Current `alex` branch outputs `cleaned_games.csv`, so it works **after that
branch is merged**, without renaming the file. CSV is not duplicated in Sal's
branch.

**IMPORTANT:** Alex's current notebook generates `app_id` from row numbers;
these IDs are **not real Steam IDs**. The frontend should use `GET /games`
results to choose IDs. If Alex later changes the catalog, keep the ID mapping
stable or regenerate any cached index and reevaluate the selected IDs. Some
games have multiple rows for different search tags; this API hides duplicate
titles in search and recommendations.

Alex's current niche formula `niche_score=(9-boost_product_index)/9` measures
*promotion* rather than a verified rarity/popularity statistic. It may work as
a placeholder; team should label the slider accordingly until this is validated.
Likewise `positive_ratio` is computed from `user_score/100`, not confirmed
review counts.

## Integrating Xavier's model

Add a top-level `recommender.py` (or configure `RECOMMENDER_MODULE` to the
actual import path), exporting:

```python
def get_similar_games(game_ids: list[int], top_k: int = 200):
    # Return list of dicts or a pandas DataFrame with:
    # app_id, similarity_score  (cosine similarities between 0 and 1)
    ...
```

The model **must use the exact same catalog IDs** as Alex's CSV. API passes
selected game IDs and `top_k=200`, then handles exclusions, scoring, and display.
The model may optionally return pairs `(app_id, similarity_score)` instead.

While Xavier's branch is in progress, run with
`RECOMMENDER_MODULE=backend.demo_recommender` to exercise the end-to-end API.
This **demo is token-overlap Jaccard, not Xavier's TF-IDF/KNN model** and should
not be described as the final candidate model. Without either module, the API
returns HTTP 503 rather than fabricating recommendations.

## Ranking equation

For candidate game `g`, preference `t`, and TF-IDF cosine similarity `s`:

```text
niche_match(g,t) = 1 - abs(g.niche_score - t)
final_score(g) = 0.65 * s + 0.35 * niche_match(g,t)
```

The higher the score, the higher the rank. The weights are starting guesses,
not learned or experimentally calibrated; set `NICHE_WEIGHT=0.35` to change
(the complementary weight is always assigned to similarity). The top 20 are
returned after removing seed games, previously shown games, duplicate rows,
and duplicate game names. `positive_ratio` is display-only for this MVP; it does
not alter the ranking score.

## CORS / deployment

Local browser origins default to `http://localhost:3000,http://localhost:5173`.
For deployed frontend, configure `CORS_ORIGINS` as a comma-separated list of
**exact frontend origins**, such as `https://your-site.example`. Don't add paths
or trailing slashes.

Deploy a Python service with start command:

```bash
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Then set `GAMES_CSV`, `RECOMMENDER_MODULE`, and `CORS_ORIGINS` as needed.
Make sure the CSV file ships with your deployment and the model's dependencies
are included separately.

## Tests

```bash
python -m pytest -q
```
