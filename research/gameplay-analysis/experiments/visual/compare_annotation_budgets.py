"""Nested annotation-budget learning curves with game-disjoint logistic probes.
Run from gameplay_pipeline_v2; no changes to caches, annotations or existing models.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
from schema import LABELS, KEYS, SCHEMA_ID
from data_io import load_features, load_annotations, align
from train_classifier import coverage, fit
from evaluate import metric

DEVELOPMENT = ['nightreign', 'terraria', 'hollow_knight', 'stardew_valley', 'minecraft', 'doom_eternal']
BUDGETS = [15, 30, 60, 120, 'all']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run(features, annotations, output, seeds, development=DEVELOPMENT):
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    games = list(development)
    table, x, margins, encoder = load_features(features)
    d, idx = align(table, load_annotations(annotations))
    d = d.reset_index(drop=True)
    x, margins = x[idx], margins[idx]
    g = d.game_id.to_numpy(str)
    if set(g) != set(games):
        raise ValueError(f'Expected exactly the development games {games}; got {sorted(set(g))}')
    labels = list(LABELS)
    ys = d[labels].to_numpy(float)
    rows, sample_rows, baseline = [], [], []
    for game in games:
        test = g == game
        for j, label in enumerate(labels):
            baseline.append(dict(game_id=game, label=label, **metric(ys[test, j], margins[test, j], 0)))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Same nested samples for every label and evaluation fold; held-out game is always excluded.
        order = {game: rng.permutation(np.flatnonzero(g == game)) for game in games}
        for game in games:
            for rank, i in enumerate(order[game], 1):
                sample_rows.append(dict(seed=seed, rank=rank, **{k: d.at[i, k] for k in KEYS}))
        for budget in BUDGETS:
            tag = str(budget)
            selected = np.concatenate([v if budget == 'all' else v[:budget] for v in order.values()])
            # Canonical ordering removes artificial differences in the full-budget fits.
            selected = np.sort(selected)
            for game in games:
                test = g == game
                train = selected[g[selected] != game]
                for j, label in enumerate(labels):
                    y = ys[:, j]
                    known = train[np.isfinite(y[train])]
                    eligible = coverage(y[known], g[known], 5, 2)
                    scores = np.full(test.sum(), np.nan)
                    if eligible:
                        model = fit(x[known], y[known], g[known], 'logistic', seed)
                        scores = model.predict_proba(x[test])[:, 1]
                    rows.append(dict(seed=seed, budget=tag, game_id=game, label=label,
                        train_frames=len(train), train_known=len(known), train_positive=int((y[known]==1).sum()),
                        train_negative=int((y[known]==0).sum()), trained=eligible,
                        test_known=int(np.isfinite(y[test]).sum()), **metric(y[test], scores, .5)))
            print(f'Seed {seed}, budget {tag}: complete', flush=True)
    detail = pd.DataFrame(rows)
    clip = pd.DataFrame(baseline)
    paircols = ['game_id', 'label']
    # Fixed intersection across ALL budgets and repeats, not just successful fits at each budget.
    common = detail.groupby(paircols).auc.apply(lambda s: len(s) == len(seeds)*len(BUDGETS) and s.notna().all())
    common = common[common].reset_index()[paircols]
    paired = detail.merge(common, on=paircols)
    clip_paired = clip.merge(common, on=paircols)
    summaries = []
    for (seed, budget), part in detail.groupby(['seed', 'budget'], sort=False):
        matched = paired[(paired.seed == seed) & (paired.budget == budget)]
        # train_frames repeated once per label, so count per held-out game once.
        summaries.append(dict(seed=seed, budget=budget,
            mean_train_frames=part.groupby('game_id').train_frames.first().mean(),
            trained_pairs=int(part.trained.sum()), total_pairs=len(part), auc_pairs=int(part.auc.notna().sum()),
            matched_pairs=len(matched), matched_auc=matched.auc.mean(),
            matched_balanced_accuracy=matched.balanced_accuracy.mean(),
            available_auc=part.auc.mean(), available_balanced_accuracy=part.balanced_accuracy.mean()))
    summary = pd.DataFrame(summaries)
    aggregate = summary.groupby('budget', sort=False).agg(
        mean_train_frames=('mean_train_frames','mean'), mean_trained_pairs=('trained_pairs','mean'),
        mean_auc_pairs=('auc_pairs','mean'), matched_pairs=('matched_pairs','first'),
        matched_auc_mean=('matched_auc','mean'), matched_auc_sd=('matched_auc','std'),
        matched_ba_mean=('matched_balanced_accuracy','mean'), matched_ba_sd=('matched_balanced_accuracy','std'),
        available_auc_mean=('available_auc','mean'), available_ba_mean=('available_balanced_accuracy','mean')).reset_index()
    aggregate['matched_clip_auc'] = clip_paired.auc.mean()
    aggregate['matched_clip_ba'] = clip_paired.balanced_accuracy.mean()
    output.mkdir(parents=True)
    for name, df in [('metrics_by_fold', detail), ('zero_shot_baseline', clip), ('sample_order', pd.DataFrame(sample_rows)),
                     ('matched_pairs', common), ('summary_by_seed', summary), ('summary', aggregate)]:
        df.to_csv(output / (name + '.csv'), index=False)
    config = dict(development_games=games, excluded_game='portal_2', encoder=encoder, schema_id=SCHEMA_ID,
        labels=labels, seeds=seeds, budgets=BUDGETS, annotation_counts=d.groupby('game_id').size().to_dict(),
        min_per_class=5, min_games_per_class=2, classifier='existing train_classifier.fit logistic',
        sampling='uniform without replacement within included annotated frames; nested; cap at available',
        evaluation='leave one game out, all eligible annotations in held-out game, unknown ignored',
        sklearn=sklearn.__version__, numpy=np.__version__,
        inputs={str(p): digest(p) for p in [*features, *annotations]},
        code={str(p.name): digest(p) for p in [Path(__file__), Path(sys.modules['train_classifier'].__file__),
              Path(sys.modules['data_io'].__file__), Path(sys.modules['evaluate'].__file__), Path(sys.modules['schema'].__file__)]})
    (output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(aggregate.to_string(index=False))
    if common.empty:
        print('No fixed matched pairs across all budgets. Inspect coverage; do not compare available-pair averages as if matched.')
    print(f'Saved {output}. No models or inputs overwritten.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    a = p.parse_args()
    if len(a.seeds) != len(set(a.seeds)) or any(s < 0 for s in a.seeds):
        p.error('Use distinct nonnegative seeds.')
    run([Path('features')/(g+'.npz') for g in DEVELOPMENT],
        [Path('annotations')/(g+'.csv') for g in DEVELOPMENT], a.output, a.seeds)

if __name__ == '__main__':
    main()
