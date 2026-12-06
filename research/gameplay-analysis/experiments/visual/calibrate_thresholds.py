"""Nested game-disjoint threshold experiment. Run from gameplay_pipeline_v2.
Uses existing cached embeddings, never imports CLIP or modifies existing models.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
from pathlib import Path
import sys

# This file lives in experiments/; reuse the project's exact training and IO code.
from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from schema import LABELS
from data_io import load_features, load_annotations, align
from train_classifier import fit, coverage
from evaluate import metric


def choose_threshold(y, s, g, default, minimum=5, min_games=2):
    """Maximize game/class-balanced accuracy; games contribute equally within class."""
    valid = np.isfinite(y) & np.isfinite(s)
    y, s, g = y[valid], s[valid], g[valid]
    counts = dict(cal_positive=int(sum(y == 1)), cal_negative=int(sum(y == 0)),
                  cal_positive_games=len(set(g[y == 1])), cal_negative_games=len(set(g[y == 0])))
    if not coverage(y, g, minimum, min_games):
        return default, 'fallback_insufficient_calibration', counts
    w = np.zeros(len(y))
    for c in (0, 1):
        games = np.unique(g[y == c])
        for game in games:
            mask = (y == c) & (g == game)
            w[mask] = 1 / (2 * len(games) * mask.sum())
    # Include every distinct score partition, both constant predictions and the default.
    v = np.unique(s.astype(float))
    candidates = np.unique(np.r_[v, (v[:-1] + v[1:]) / 2, np.nextafter(v[-1], np.inf), default])
    accuracies = np.array([w[(s >= t) == y].sum() for t in candidates])
    best = candidates[np.isclose(accuracies, accuracies.max(), rtol=0, atol=1e-12)]
    # Tie-break toward the original decision rule, not an extreme threshold.
    threshold = float(best[np.argmin(abs(best - default))])
    return threshold, 'tuned', counts


def run(x, margins, d, methods, minimum=5, min_games=2, seed=42):
    g = d.game_id.to_numpy(str)
    games = sorted(set(g))
    rows, final = [], []
    for j, label in enumerate(LABELS):
        y = d[label].to_numpy(float)
        known = np.isfinite(y)
        for method in methods:
            default = 0.0 if method == 'clip' else 0.5
            cache = {}
            def scores(excluded, target):
                key = tuple(sorted(excluded))
                v = g == target
                if method == 'clip':
                    return margins[v, j].astype(float)
                if key not in cache:
                    t = known & ~np.isin(g, key)
                    cache[key] = (fit(x[t], y[t], g[t], method, seed)
                                  if coverage(y[t], g[t], minimum, min_games) else None)
                model = cache[key]
                return (model.predict_proba(x[v])[:, 1] if model is not None
                        else np.full(v.sum(), np.nan))
            oof = np.full(len(y), np.nan)
            for outer in games:
                v = g == outer
                test_s = scores([outer], outer)
                oof[v] = test_s
                # Outer game absent from every inner fit AND threshold choice.
                inner_s = np.full(len(y), np.nan)
                if np.isfinite(test_s).any():
                    for inner in games:
                        if inner != outer:
                            inner_s[g == inner] = scores([outer, inner], inner)
                threshold, status, counts = choose_threshold(y[~v], inner_s[~v], g[~v], default, minimum, min_games)
                if not np.isfinite(test_s).any():
                    status = 'no_outer_classifier'
                fixed = metric(y[v], test_s, default)
                tuned = metric(y[v], test_s, threshold)
                rows.append(dict(game_id=outer, label=label, method=method, status=status,
                                 default_threshold=default, threshold=threshold, **counts,
                                 n=fixed['n'], positive=fixed['positive'], negative=fixed['negative'], auc=fixed['auc'],
                                 **{f'{k}_{suffix}': vals[k] for suffix, vals in [('default', fixed), ('calibrated', tuned)]
                                    for k in ('balanced_accuracy','sensitivity','specificity','tn','fp','fn','tp')}))
            # Deployment candidate thresholds derived from all development OOF scores.
            # NOT an independent evaluation; use on future, unseen games only.
            threshold, status, counts = choose_threshold(y, oof, g, default, minimum, min_games)
            final.append(dict(label=label, method=method, default_threshold=default, threshold=threshold,
                              status=status, **counts))
        print(f'Completed {j+1}/{len(LABELS)}: {label}', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(final)


def summarize(rows):
    out = []
    for method, d in rows.groupby('method'):
        for scope, subset in [('all_evaluable', d), ('tuned_only', d[d.status == 'tuned'])]:
            paired = subset.dropna(subset=['balanced_accuracy_default','balanced_accuracy_calibrated'])
            out.append(dict(method=method, scope=scope, pairs=len(paired),
                            tuned_pairs=int((paired.status == 'tuned').sum()),
                            mean_auc=paired.auc.mean(),
                            mean_balanced_accuracy_default=paired.balanced_accuracy_default.mean(),
                            mean_balanced_accuracy_calibrated=paired.balanced_accuracy_calibrated.mean()))
    # Also use exactly the same game/label pairs across all methods, including fallback.
    good = rows.dropna(subset=['balanced_accuracy_default','balanced_accuracy_calibrated'])
    keys = good.groupby(['game_id','label']).method.nunique()
    common = keys[keys == rows.method.nunique()].reset_index()[['game_id','label']]
    for method, d in good.merge(common, on=['game_id','label']).groupby('method'):
        out.append(dict(method=method, scope='matched_all_methods', pairs=len(d),
                        tuned_pairs=int((d.status == 'tuned').sum()), mean_auc=d.auc.mean(),
                        mean_balanced_accuracy_default=d.balanced_accuracy_default.mean(),
                        mean_balanced_accuracy_calibrated=d.balanced_accuracy_calibrated.mean()))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models', nargs='+', choices=['clip','logistic','mlp'], default=['clip','logistic','mlp'])
    p.add_argument('--min-per-class', type=int, default=5)
    p.add_argument('--min-games-per-class', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if len(set(a.games)) != len(a.games) or len(set(a.models)) != len(a.models): p.error('Duplicate games or models')
    if len(a.games) < 3: p.error('At least three distinct games required')
    if a.min_per_class < 2 or a.min_games_per_class < 1: p.error('Invalid coverage settings')
    if a.output.exists(): p.error('Output exists; choose a new directory to preserve prior results')
    table, x, m, _ = load_features([Path('features') / (g+'.npz') for g in a.games])
    d, ix = align(table, load_annotations([Path('annotations') / (g+'.csv') for g in a.games]))
    if set(d.game_id) != set(a.games): p.error('Eligible annotations do not match requested games')
    print(f'Using {len(d)} included annotated frames across {len(a.games)} games.')
    with threadpool_limits(limits=1):
        rows, final = run(x[ix], m[ix], d, a.models, a.min_per_class, a.min_games_per_class, a.seed)
    summary = summarize(rows)
    a.output.mkdir(parents=True)
    rows.to_csv(a.output/'nested_thresholds_by_game.csv', index=False)
    final.to_csv(a.output/'development_thresholds.csv', index=False)
    summary.to_csv(a.output/'summary.csv', index=False)
    print(summary.to_string(index=False))
    print('Saved', a.output, '\nDevelopment thresholds are not independently validated deployment settings.')

if __name__ == '__main__':
    main()
