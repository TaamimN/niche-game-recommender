# Lodestone

Lodestone is a niche Steam game finder. A player chooses up to five favorites
and one of five discovery depths; Lodestone finds related games and adjusts the
ranking toward that level of obscurity.

## How recommendations work

The cleaned catalog contains 1,614 Steam games keyed by Steam app ID. Each row
includes combined metadata features, tags, positive-review ratio, review count,
and a niche percentile. The preprocessing work lives in
`notebooks/data_prep.ipynb`. A separate experiment on the `screenshotData`
branch joins screenshot URLs from the FronkonGames dataset by app ID.

`model/knn_model.py` tokenizes comma-separated metadata and creates normalized
TF-IDF vectors. For a player's selections, it averages cosine similarity to
each selected game, excludes those games, and returns the nearest 200
candidates. This is a content-based nearest-neighbor search; it does not train
on user histories.

`backend/ranking.py` combines similarity with proximity to the requested niche
percentile:

```text
final score = 0.65 × similarity + 0.35 × (1 - |game niche - target niche|)
```

The FastAPI service validates requests, exposes catalog search and
recommendations, retrieves optional Steam metadata, and handles moderated game
addition requests. Supabase stores requests as pending; only approved rows are
returned publicly. The React/Vite frontend is deployed separately.

The frontend also includes a deterministic presentation demo. Its five
roguelike favorites, five sets of nine recommendations, and detail metadata
were captured from the real model and Steam metadata endpoint, so the demo does
not depend on the recommendation or detail APIs at runtime.

## Research extension

The `research/gameplay-analysis-v04` branch investigates supplementing sparse
Steam metadata with screenshots or sampled gameplay frames encoded by CLIP.
That work compares visual representations, supervised probes, metadata fusion,
and recommendation benchmarks. It is research rather than a deployed feature:
it requires more compute, careful annotation, game-level holdouts, provenance
checks, and explicit treatment of missing visual evidence.

## Local setup

From the repository root in PowerShell:

```powershell
. .\setup.ps1
```

Start the API:

```powershell
python -m uvicorn backend.app:app --reload
```

In another terminal, start the frontend:

```powershell
Set-Location frontend
npm run dev
```

The frontend sends API requests to `http://localhost:8000` by default. Copy
`frontend/.env.example` to `frontend/.env` and change `VITE_API_URL` when the
API is hosted elsewhere.

## Verification

```powershell
python -m pytest -q
Set-Location frontend
npm test
npm run build
```

See `docs/README_API.md` for the HTTP contract and deployment configuration.
See `docs/SUPABASE.md` to enable persistent community game requests.

## Deployment

The repository includes configuration for a Vercel frontend and a Render API.
Both services should deploy the `main` branch.

1. In Render, create a Blueprint from this repository. Render reads
   `render.yaml`; enter the temporary value `http://localhost:5173` when it
   prompts for `CORS_ORIGINS`.
2. Copy the deployed API origin, such as `https://lodestone-api.onrender.com`.
3. In Vercel, import this repository, set the production branch to `main`,
   set the Root Directory to `frontend`, and add `VITE_API_URL` with the Render
   API origin. Deploy the project.
4. In Render, replace `CORS_ORIGINS` with the exact Vercel production origin,
   such as `https://lodestone.vercel.app`, with no trailing slash.
5. Verify the Render `/health` endpoint and make a recommendation from the
   deployed frontend.

Render's free web service can spin down while idle, so its first request after
an idle period can take longer than usual.
