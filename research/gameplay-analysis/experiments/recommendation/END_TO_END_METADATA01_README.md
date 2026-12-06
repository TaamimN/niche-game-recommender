# Independent fresh-profile metadata benchmark (01)

Extract into the active gameplay_pipeline_v2 root. This package adds three files in experiments/recommendation and one BAT runner. It does not replace an existing runner, catalog, prior result or model. Existing recommendation dependencies from the completed feedback experiment must remain beside the new scripts. Shared parent .venv is used directly; no downloads or installs.

Commands from the project root (Windows CMD):

    batch_scripts\run_end_to_end_metadata01.bat preflight
    batch_scripts\run_end_to_end_metadata01.bat

Preflight validates the exact raw historical catalog/profile SHA256 fingerprints, compares original and Alex catalog fields (except niche score), and generates 180 fresh favorite sets disjoint from all 180 previous favorite sets. It does not write any files. On mismatch, stop and report the error; do not overwrite the catalog. The original catalog path follows the migrated Alex path from feedback_01/workflow_run.json.

Upload artifacts\experiments\recommendation\end_to_end_metadata01_results.zip. If it was deleted AFTER successful completion, run:

    batch_scripts\run_end_to_end_metadata01.bat package

The package command does not rerun or overwrite the experiment. If results already exist, use package if the ZIP is absent. An interrupted .inprogress directory is preserved; inspect it before any manual removal. The runner never deletes existing research outputs.

## Frozen protocol

- 180 fresh synthetic profiles (30 per same six interest triples), seed 20261129. Five favorites from three exclusive tag-family pools, no repeated exact favorite set, including the old profile sets. Same games/families and proxy-label process, so not independent human preferences or independent games.
- Common eligible catalog = tagged rows, excluding reserved identities and favorite/previously displayed titles. ID-based stable tie break, title deduplication. The full 1621 rows fit metadata vocabulary; no visual inputs. Scores for reserved games are never exported or ranked.
- Primary masked condition removes all three target families (including configured aliases/substrings) from query and gallery metadata before vectorization. Complete-metadata condition is a diagnostic: relevance labels are directly visible, so not independent evidence of preference prediction.
- A: reconstructed Xavier original comma-tokenized combined TF-IDF, mean cosine similarity; not an execution of the original API. A2: historical-style 35% old niche weight sensitivity, not exact Xavier API. B: reduced-IDF Steam tags, mean cosine. C: same features plus greedy interest coverage, max-sim top-200 pool. D: C with 15% Alex niche target weighting. E: D minus .15 times max cosine to explicitly disliked titles. Positive favorites remain fixed. No weights tuned on fresh profiles.
- 3 rounds of 5 recommendations, two targets (.5, 1), skip-only, oracle dislikes, noisy dislikes (all proxy-irrelevant and fixed 25% proxy-relevant false dislikes). Shared per-profile candidate noise. Every displayed title excluded in later rounds. No feedback penalty for skipped games. Same first round for D/E; same full skip-only trajectories. NDCG uses fixed initially eligible ideal per session, consistent with previous feedback experiment. Niche target error measured in Alex scale across all configurations. Report initial and later metrics separately, plus full ranking logs and paired deltas against A and each configuration's preceding ablation.
- 10,000 paired profile bootstrap resamples for later NDCG, descriptive only. Profiles share games and families, so intervals do not measure real-user uncertainty.

Expected output: 12,960 sessions, 38,880 rounds, 194,400 ranked recommendations if all fresh profiles pass. The actual catalogs are only available on the user's local PC. A synthetic end-to-end test passed (12 profiles, 864 sessions, 2,592 rounds and 12,960 recommendations; package integrity and no-overwrite verified). Windows runtime and real catalog preflight are pending.
