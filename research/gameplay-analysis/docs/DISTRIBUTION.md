# Media-free research distribution (v04 candidate)

The intended destination is `research/gameplay-analysis/` on a separate branch of the team repository. The original v03 archive is the private evidence copy. The repository is public, so confirm permission to redistribute the catalogs and derived features before pushing. No license grant for third-party data is implied by this package.

## Included

- Frozen 12- and 15-game membership manifests, reviewed annotations, 16 CLIP caches (512-dimensional embeddings and 23 zero-shot margins), the frozen model files and reference mean.
- Both catalog versions, synthetic preference profiles, preserved recommendation benchmark results and selected visual outputs, code, lockfile, and continuation guides.
- All 103 transferred input hashes and 8 restored input hashes, plus a SHA-256 manifest for this distribution. Serialized joblib models are trusted-source artifacts only; never deserialize arbitrary external models.

## Excluded and changed

- No video, screenshot, contact sheet, audio, raw image archive, or nested ZIP. Frame filenames and source provenance are retained as text/numeric identifiers, not images. Embeddings are not anonymous by design.
- Removed private raw logs, duplicate reproduction evidence files, outdated handoff READMEs and redundant inventories from the distribution only. The v03 archive retains these; the exact-match metadata summary and validation record remain here.
- The Shofo source registry contained 24 machine-specific paths. These now refer to the local `videos/` tree; source URLs, identities and hashes are retained. Original registry SHA-256: `c90a316e9a1bea2897f13df7eb2349c1f6154d101a074116910a38d71ed32332`; distributed SHA-256: `a724a9ad84a2fb3dd31c638b21510657e0e3b7ba61072c8c6935bf74225374cf`. Media is not included.
- One historical Portal screening configuration had an absolute local source-code path. Its key was replaced by `historical_workspace/experiments/compare_portal_screening.py`. Original SHA-256: `ab86dbfca61c8ac5464bcaca9e76c08911f5a7b9702cfbc0f3057eee40abee91`. Distributed SHA-256: `3c9b29dc7dec53848f645b5ff22c52c28d694bea36bc367f5c90e8708e3378fd`. All other configuration values are unchanged. `config/artifact_index.json` retains the historical expected hash, not a claim that the redacted copy has the original bytes.
- Superseded representative profiles remain archived for provenance; FEZ is not approved for primary evaluation. The corrected v02 profile export is missing. Reserved holdouts must not be moved into development training.
- No exact image-dependent benchmark reproduction is claimed. CLIP/ResNet fine-tuning needs independently acquired image evidence. Some historical cached-data benchmark inputs are missing too; see `handoff/missing_historical_files_v02.csv`.

## Results verified before distribution

The original locked Windows environment, synthetic tests, eight-frame real SuperTux pipeline, historical classifier inference, and three selected metadata benchmark reproductions passed. The metadata summaries and related six files matched exactly. See `handoff/VALIDATION_STATUS_V03.md`. These are not real-user recommendation evaluations. The media-free assembly does not rerun the experiments.

## Safe Git staging

Use a fresh checkout on a dedicated research branch. Verify this distribution before staging. Stage this directory alone, not other work in the repository. Do not force-add videos or screenshots. A public branch is public even before it is merged. Review `git diff --cached --stat` and confirm derived-data and catalog terms before committing and pushing.
