# Lodestone

Lodestone recommends overlooked Steam games from titles a player already
enjoys. A TF-IDF content model retrieves similar games, and the API reranks
them against the player's preferred level of obscurity.

## Local setup

From the repository root in PowerShell:

```powershell
. .\setup.ps1
npm install
```

Start the API:

```powershell
python -m uvicorn backend.app:app --reload
```

In another terminal, start the frontend:

```powershell
npm run dev
```

The frontend defaults to `http://localhost:8000`. Copy `.env.example` to
`.env` and change `VITE_API_URL` when the API is hosted elsewhere.

## Verification

```powershell
python -m pytest -q
npm test
npm run build
```

See `README_API.md` for the HTTP contract and deployment configuration.
