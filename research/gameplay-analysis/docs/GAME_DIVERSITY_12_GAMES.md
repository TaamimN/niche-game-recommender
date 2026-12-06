# Game diversity: 12 games
Run batch_scripts\run_game_diversity_12_games.bat after other training jobs finish.
Uses the already installed high-budget import utilities and exact post-import master/cache hashes.
Five conditions per seed: six games 727, twelve games 727, six games 3579, twelve games 3579, twelve games 3790. At fixed budgets replace 211 old-game examples proportionally with all 211 newly annotated examples. The old-game samples are paired within seed. Historical models are references, not matched random draws. No new holdout is loaded; no training weights saved.
Historical clean holdouts are previously examined; Civ6 exploratory. Direct matched intersection, support and CLIP fallback are separate. Timings measure classifier fitting and holdout prediction only, not embedding extraction. Full CPU runs not tested here. Output is artifacts/experiments/visual/game_diversity_12_games_01/game_diversity_12_games_01_results.zip. Existing output is not overwritten.
