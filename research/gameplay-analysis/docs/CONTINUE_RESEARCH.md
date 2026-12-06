# Continue the research

This guide records the current handoff, not new experimental results.

## 1. Choose a research question

- Metadata ranking: use `experiments/recommendation/` and the original catalogs. Start with the three exactly reproduced benchmarks in the README. Do not substitute Alex's and Xavier's catalogs.
- Visual models: start with `pipeline/` and the two frozen snapshot manifests. Compare raw/centered CLIP embeddings, zero-shot margins and supervised probes. Use game-disjoint splits. Retain unknown labels as blank; avoid frame-level leakage.
- Downstream fusion: assess missing-modality-aware comparisons on a common matched gallery. Do not claim supervised features are superior without downstream evidence. Separate representative from targeted or exploratory footage, and keep FEZ out of approved primary exports pending recovery of the corrected handoff.

## 2. Add authorized gameplay

Use a local recording that you have permission to process. Keep original media private unless redistribution is specifically permitted. Record source, creator, permission status, game identity and session provenance in `config/games.csv`, `config/sessions.csv` and `config/recordings.csv` before incorporating a new session. Follow existing schemas; use a new game/session pair, and never overwrite a frozen snapshot. `GAMEPLAY_VIDEO_DIR` can point to a local media directory. `docs/NEW_RECORDING_PREPARATION.md` describes an older runner that is not included here; it is historical guidance, not an executable quick start.

The following low-level workflow mirrors the successful SuperTux smoke test. Substitute a permitted video path, unique game and session IDs and an unused output directory. These example commands are adapted from the tested commands, not independently executed with these names.

```bat
mkdir samples/new_session
uv run --locked python extract_frames.py --video "videos/example.mp4" --interval 60 --output samples/new_session/extracted --no-contact-sheets
uv run --locked python annotation_template.py --frames samples/new_session/extracted/frames --game example --session run01 --output samples/new_session/blank_annotations.csv
uv run --locked python pack_annotation_batches.py --frames samples/new_session/extracted/frames --game example --session run01 --output samples/new_session/batches --max-frames 30 --max-mib 10 --seed 42
uv run --locked python workflow.py encode --frames samples/new_session/extracted/frames --game example --session run01 --output samples/new_session/clip.npz --batch-size 4
```

Keep the original batch plan and frame evidence. Review returned annotations with `ANNOTATION_GUIDE.md`; merge using `workflow.py merge --help` and the original plan. Never treat an unreviewed frame as negative. For trusted historical model inference, after checking hashes, use `workflow.py predict --features samples/new_session/clip.npz --classifier artifacts/models/iteration_03/classifier.joblib --output samples/new_session/logistic.csv`. Repeat with `iteration_03_mlp` if appropriate. Scores are not calibrated preference probabilities.

## 3. Extend training and evaluation

Inspect `artifacts/experiments/visual/dataset_snapshot_15_games_01/snapshot.json` and `workflow.py train --help`. Provide each reviewed feature/annotation pair once, preserving game IDs. Save a new snapshot and outputs, not replacements for the originals. Keep reserved games separate. Validate label support across games, report unavailable metrics honestly, and compare with frozen zero-shot and raw-embedding baselines. Actual new reviewed data training was not tested in this refactor; synthetic training and inference were.

## 4. Record results

Use explicit catalog and snapshot IDs, seeds, configurations, model fingerprints, and output paths. Preserve summary and detailed metrics, method limitations, and enough input provenance to reproduce results. Distinguish experiments run from archived findings. Keep results for synthetic preference proxies separate from claims about real users.

## 5. Current unfinished work

Keep gameplay media local and check redistribution terms before sharing newly derived data. For further research, recover corrected representative profiles, expand representative coverage, and compare visual representations using matched evaluation and missing-modality-aware fusion. Historical image-dependent experiments require original evidence. New experiments are optional and should not delay a clearly scoped code release. The v03 validation record describes exactly what passed.
