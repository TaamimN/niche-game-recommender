# High-budget annotation import and learning curve

Run from the active `gameplay_pipeline_v2` directory, or invoke the batch runners by absolute path. They use the existing shared `.venv` without changing dependencies.

## Import

The bundled `annotations/imports/high_budget_01_handoff.zip` is the exact reviewed campaign, including original CSVs and QC audit. Keep it as permanent provenance. Only `completed_annotations/` is imported.

```cmd
batch_scripts\merge_high_budget.bat
batch_scripts\merge_high_budget.bat --apply
```

The first command validates and previews only; the second independently validates, backs up and commits. You can skip the first command if desired. Both require all nine masters and feature caches to match the verified migration baseline and verify the frozen logistic/MLP/reference fingerprints, schema semantics, 60 corrected and 60 original CSV hashes, full frame identities and timestamps, and all 3,546 local source JPEG hashes. Existing reviewed rows are protected; only blank unreviewed rows are replaced, or missing keys appended. Stardew's original master is a partial master. Unknown labels remain blank, excluded labels remain blank, and the campaign stays provisional.

Results and verified before/after master snapshots: `artifacts/experiments/visual/high_budget_import_01/`. Upload `import_report.zip`. If any validation fails, do not force the import or edit the baseline. Report the error. The transaction records a durable journal before modifying masters; caught exceptions trigger rollback. If interrupted while committing, do not train; restore only after checking the journal:

```cmd
batch_scripts\merge_high_budget.bat --rollback
```

Rollback rejects unexpected master changes. Do not roll back after additional annotation work without reviewing dependencies. Existing output directories are never overwritten. A rolled-back/import-failed directory remains as evidence; a new import can use `--output high_budget_import_02` and training can specify `--import-id high_budget_import_02`.

## Learning curve

```cmd
batch_scripts\run_high_budget_curve.bat
```

Default seeds: 42, 43, 44. No holdout-driven model tuning. Uses original class/game balancing and fixed logistic/MLP architecture and regularization, minimum 5 positives/negatives and 2 distinct games per class; same frozen CLIP embeddings and margins. The full run can be computationally intensive; logs print each fit condition. One BLAS thread by default, adjustable with `--threads`. A one-seed run using `--seeds 42 --output high_budget_smoke_01` is a smoke test, not the prespecified full experiment.

DOOM and Stardew each get nested budgets 30, 60, 120, 240, 480 and all included annotations, stratified over chronological order (30 equal-count strata, shuffle within each stratum, round robin). The original 458 included frames from the other four training games stay fixed, including 222 original Minecraft frames. Full primary budget = 3,467; the additional Minecraft sensitivity condition adds exactly 112 frames, yielding 3,579. No training or tuning on Portal 2, Monster Hunter: World or Civilization VI. Frozen historical models are evaluated but never changed; the newly fitted estimators are ephemeral research models, not production artifacts.

Primary evaluation: newly annotated included frames from Portal 2 and Monster Hunter: World (523); secondary all reviewed included frames from those same games (712). Civilization VI is reported separately for new (14) and all (82) included frames; footage contamination remains unresolved. The new frames are from the same recording sessions as earlier evaluations. Neither the new annotations nor the frozen-model comparison establish an independent new-game/recording test or a causal quantity-only effect. No recommendation quality claims.

Output: `artifacts/experiments/visual/high_budget_curve_01/`. Upload `results.zip` (includes support, per-game/label metrics, seed summaries, nested training membership, matched pairs, game-level descriptive scores, configuration, Minecraft sensitivity and fit warnings). `predictions.csv.gz` is retained locally and omitted from the compact handoff ZIP. It can be requested for additional analysis. Config status is running until success; failed partial outputs are not completed experiments; use a fresh `--output` on retry. No model, reference, master, recording or acquisition files are modified by the experiment.

Comparison modes:
- `primary_matched`: same game-label pairs with both classes and direct scores across all primary conditions and CLIP. Frozen/sensitivity conditions are reported only when they cover the same pairs.
- `all_matched`: additionally requires coverage by both frozen models and Minecraft sensitivity conditions.
- `available_only`: changing direct coverage, not a controlled comparison.
- `fallback_all`: zero-shot CLIP when a supervised label is unsupported, using its own threshold; this measures a system rather than a supervised model alone.

Thresholds: zero for CLIP margins; .5 for uncalibrated supervised scores. Report AUC, balanced accuracy, sensitivity, specificity and class/unknown support; single-class AUC/BA are undefined. Macro averages across game-label pairs, seed variation descriptive, not frame-independent confidence intervals. `pooled_vs_within_game.csv` and `game_associations.csv` compare cross-game pooled and within-game discrimination and descriptive mean scores vs observed label frequencies among known labels; these are not recommender relevance measures. All labels provisional. Inspect class support, especially sparse traversal/construction/vehicle categories, and convergence warnings before interpreting results.
