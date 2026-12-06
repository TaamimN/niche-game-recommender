# Lodestone — gameplay-analysis research

**Media-free research distribution candidate (v04).** This is a reconstruction of the research workspace. The frozen datasets and trained models are preserved, and the candidate is prepared for review before a public GitHub push. See [continuation guide](docs/CONTINUE_RESEARCH.md) for where to start and [validation record](handoff/VALIDATION_STATUS_V03.md) for verified scope.

## What this research asks

Can information from sampled gameplay supplement Steam metadata and improve a niche-aware game recommender? The research compares frozen CLIP image embeddings, prompt margins, supervised logistic and MLP probes, alternative image encoders, and metadata ranking and feedback methods. It separates visual-label prediction from downstream recommendation quality. Missing visual information must not be treated as a negative feature or a zero embedding. Synthetic tag-derived preferences are proxies, not observed user preferences.

## Quick start (tested on Windows, Python 3.12 CPU)

From this directory, with uv installed:

```bat
uv sync --locked --python 3.12
uv run --locked python workflow.py status
uv run --locked python workflow.py compare --game-a portal_2 --game-b doom_eternal
uv run --locked python tests/self_test.py
uv run --locked python tests/test_experiment_update.py
```

The cached artifacts and validators are included. No original gameplay recordings, screenshots or contact sheets are required for these commands. The locked dependencies, cached data, synthetic tests, historical classifiers and a real SuperTux extraction/encoding/inference smoke test passed on Windows. Do not load untrusted joblib files; verify provenance and fingerprints first.

## Project map

| Location | Purpose |
|---|---|
| `pipeline/` | Canonical gameplay extraction, annotations, encoding, training, prediction and aggregation |
| `experiments/visual/` | Visual representation and architecture research |
| `experiments/recommendation/` | Metadata, feedback and multimodal recommendation benchmarks |
| `recommender/baselines/xavier/` | Preserved metadata baseline |
| `config/` | Game/session/recording registries and artifact resolver |
| `artifacts/` | Selected frozen inputs, models, historical outputs and configs |
| `tests/` | Synthetic regression tests |
| `tools/` | Snapshot and profile utilities |
| `docs/` | Methodology and continuation guide; older notes may reference omitted files |
| `handoff/` | Validation summaries, input hashes, missing-file inventory and distribution checks |

Root scripts and older experiment entrypoints are compatibility wrappers. Keep them until dependent commands are migrated and retested.

## Workflow entrypoint

`uv run --locked python workflow.py <command> --help` provides argument help for `prepare`, `merge`, `encode`, `train`, `predict`, `evaluate`, `profile` and `benchmark`. `status` validates cached data; `compare` reads archived cosine similarities, not preference probabilities. Use fresh output names and explicit artifact identities. The real smoke test used low-level extraction, annotation packaging, encoding and prediction; it did not exercise the entire high-level `prepare` workflow with a newly registered recording.

## Reproduce selected metadata benchmarks

The following commands were used with the locked Windows environment, with fresh output directories:

```bat
uv run --locked python experiments/recommendation/benchmark_metadata_baselines.py --catalog artifacts/catalog/cleaned_games.csv --output reproduction/metadata_baseline_01 --k 5 --min-class 10
uv run --locked python experiments/recommendation/benchmark_multi_interest.py --catalog artifacts/catalog/cleaned_games.csv --output reproduction/multi_interest_01 --k 5 --profiles-per-triple 30 --seed 42
uv run --locked python experiments/recommendation/benchmark_feedback.py --catalog artifacts/catalog/cleaned_games_alex.csv --profiles artifacts/experiments/recommendation/multi_interest_01/profiles.csv --output reproduction/feedback_01 --k 5 --rounds 3 --seed 42
uv run --locked python handoff/compare_metadata_evidence.py reproduction
```

Create the `reproduction` parent directory if needed, and choose a different fresh parent on subsequent runs. The original baseline config is missing; the script defaults reproduced the summary exactly. The feedback run deliberately uses the original profiles. The summaries, two configs and regenerated profile CSV matched historical bytes exactly on December 5, 2026. This does not imply reproduction of every per-profile or per-round output, nor of visual experiments.

## Known limitations and distribution scope

- Frozen 12- and 15-game snapshots and their historical hashes remain unchanged. The shared 12-game files live in the 15-game snapshot.
- Reserved holdouts: `portal_2`, `monster_hunter_world`, `civilization_6`, `hedgewars`, `freedroid_rpg`, `dishonored`. Do not use these for development training. Historical `doom_eternal` is DOOM (2016).
- The representative-profile export with directory suffix `20261129_004142_625226` is superseded: all four primary variants contain FEZ. The corrected reviewed-tiers v02 handoff has not been recovered. Do not use the old files as approved primary profiles.
- Missing image evidence, some experiment inputs and maintenance runners prevent full historical reproduction. Do not bypass integrity checks to make old scripts run.
- No raw videos, screenshots, contact sheets, or annotation archives are bundled. Numeric embeddings are not guaranteed to anonymize media. Catalog and derived-data redistribution terms remain to be confirmed before public push; preserve source attribution and do not infer a dataset license from the repository software license.
- `.gitignore` allows only the curated historical artifact files, not newly produced artifacts. Keep new media and generated outputs local. Add newly reviewed derived files to the allowlist deliberately. `.gitattributes` preserves exact historical file bytes across operating systems.
- Run `python handoff/check_distribution.py` on a freshly extracted distribution to check its complete manifest without loading classifiers. See [distribution notes](docs/DISTRIBUTION.md) for retained files, exclusions, and known limits.
