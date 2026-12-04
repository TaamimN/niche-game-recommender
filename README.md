# Lodestone

Lodestone recommends overlooked Steam games from titles a player already
enjoys. A TF-IDF content model retrieves similar games, and the API reranks
them against the player's preferred level of obscurity.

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

The frontend defaults to `http://localhost:8000`. Copy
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
