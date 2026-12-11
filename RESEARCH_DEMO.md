# Lodestone research demo — isolated feature branch

The research website is part of `frontend`, not a generated website in Downloads. This branch retains the existing discovery wizard at `/`; research is available at `/research` and `/research/gameplay`. No production backend changes or deployments are included.

## Run on another PC

Install Git and Node.js LTS. For Windows, use `winget install --id OpenJS.NodeJS.LTS -e` if needed, then open a new terminal.

```cmd
git clone --branch research/gameplay-website-demo https://github.com/TaamimN/niche-game-recommender.git
cd niche-game-recommender
start_research_demo.bat
```

In an existing **clean** checkout: `git fetch origin`, `git switch research/gameplay-website-demo` (or `git switch -c research/gameplay-website-demo --track origin/research/gameplay-website-demo` if needed), then `git pull --ff-only`. Run the root launcher. Alternatively, `cd frontend`, `npm ci`, `npm run dev -- --host 127.0.0.1`. Open http://127.0.0.1:5173/research/gameplay (or the port printed by Vite). No Python/model download or API server is needed for the archived research demo. The full production recommendation flow has its own existing backend setup.

## Actual gameplay images (optional, local only)

Default: six real cached Nightreign embeddings, sampled at evenly spaced indices from the archived 67-frame run, and their scores recomputed with the frozen logistic bank. Screenshots are deliberately not included. The 67-frame reference profile and six comparison games are separately available. The cached sample is not the full profile.

Option A: install uv (`winget install --id astral-sh.uv -e`), reopen CMD, run `generate_research_sample.bat` from the repository root, select your own recording and timestamps. The locked Python 3.12 environment downloads CLIP on first use. Output is `frontend/research-local/nightreign_aggregation.json`, loaded only by Vite dev mode. Refresh the gameplay page.

Option B: if you already ran v03, copy its `frontend/research-local/nightreign_aggregation.json` to the same relative path in this checkout. That JSON contains actual screenshots (base64), so keep it private, never commit it, and transfer only to authorized PCs outside Git. The path is Git-ignored; do not force-add it or place it under `public`. No local media is included in a production build. Do not host or share the Vite development server publicly.

## Verification before merging

From `frontend`, run `npm ci`, `npm test`, `npm run build`. Check `/`, all six research routes, keyboard/mobile behavior, and existing recommendation/API flows. The local screenshot inference path needs Windows end-to-end validation on each target setup. The production build uses the media-free sample; future hosting needs a deployment decision and a rights review before any media is published. Live image upload is not implemented.

Data is pinned to the research branch commit `ce7f9687f94f3531c82cc53ff87a3747f114249e`. The archived frame embeddings come from `research/gameplay-analysis/artifacts/experiments/visual/dataset_snapshot_15_games_01/features/nightreign.npz` (SHA-256 `e34de8a2d928a92c05f94a9348782b98fdf6bc61f6c0ea6b57eb2fddf030f7d9`). The trusted classifier checksum is checked before joblib load. The model is not retrained. The cached frame scores are calculated with sigmoid(x·w+b); all 67 mean scores agree with the archived reference to within 1e-8. The demo uses a 17-dimensional score vector and cosine similarity after subtracting 0.5. Six unsupported labels remain unavailable. Nightreign is a training game; this is a mechanism demonstration, not generalization evidence.
