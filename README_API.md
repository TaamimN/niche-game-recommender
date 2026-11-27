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
  "steam_app_ids": [367520, 504230],
  "niche_preference": 0.8,
  "exclude_steam_app_ids": [],
  "limit": 20
}
```

- `steam_app_ids`: 1–5 unique Steam application IDs (at least one required).
- `niche_preference`: number in `[0,1]`; 0 = mainstream, 1 = niche.
- `exclude_steam_app_ids`: previously shown Steam IDs, to ask for another list without a session.
- `limit`: 1–20, defaults to 20.

An example response shape (illustrative IDs, not real recommendations):

```json
{
  "recommendations": [
    {
      "steam_app_id": 123456,
      "name": "Example Game",
      "tags": "RPG, Indie",
      "niche_score": 0.8,
      "positive_ratio": 0.91,
      "review_count": 842,
      "similarity_score": 0.86,
      "niche_match": 1.0,
      "score": 0.909
    }
  ],
  "count": 1,
  "niche_preference": 0.8
}
```

For "more like these", append already displayed IDs to `exclude_steam_app_ids`
and submit again with unchanged `steam_app_ids` and `niche_preference`. The server excludes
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
steam_app_id,name,combined_features,niche_score,positive_ratio,review_count,tags
```

Both numeric scores must be in `[0,1]`; Steam IDs must be unique positive
integers, and review counts must be nonnegative integers.
Current `alex` branch outputs `cleaned_games.csv`, so it works **after that
branch is merged**, without renaming the file. CSV is not duplicated in Sal's
branch.

`steam_app_id` is the canonical identifier shared by the CSV, model, API, and
Steam store links. The current niche score is a percentile rank derived from
review velocity, where 0 is most popular and values near 1 are most obscure.

## Integrating Xavier's model

Add a top-level `recommender.py` (or configure `RECOMMENDER_MODULE` to the
actual import path), exporting:

```python
def get_similar_games(steam_app_ids: list[int], top_k: int = 200):
    # Return list of dicts or a pandas DataFrame with:
    # steam_app_id, similarity_score  (cosine similarities between 0 and 1)
    ...
```

The model must use the same Steam IDs as the catalog. The API passes selected
Steam IDs and `top_k=200`, then handles exclusions, scoring, and display. The
model may optionally return pairs `(steam_app_id, similarity_score)` instead.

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
