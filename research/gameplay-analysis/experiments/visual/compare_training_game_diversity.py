"""Fixed annotation-budget, game-disjoint diversity experiment.
Exhaustive training-game subsets, nested within-game sampling, zero-shot fallback.
Run from gameplay_pipeline_v2. No production classifiers or inputs are changed.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import itertools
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
from experiments.visual.compare_annotation_budgets import DEVELOPMENT, digest


def run(features, annotations, output, seeds, budget=120, counts=(2,3,4,5)):
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    games = list(DEVELOPMENT)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds)<0:
        raise ValueError('Use distinct nonnegative seeds')
    if not counts or len(set(counts))!=len(counts) or any(k<2 or k>=len(games) or budget%k for k in counts):
        raise ValueError('Budget must be divisible by each distinct training-game count (2–5)')
    table,x,m,encoder=load_features(features)
    d,idx=align(table,load_annotations(annotations)); d=d.reset_index(drop=True)
    x,m=x[idx],m[idx]; g=d.game_id.to_numpy(str); ys=d[list(LABELS)].to_numpy(float)
    if set(g)!=set(games): raise ValueError('Expected exactly the six development games; Portal 2 is excluded')
    available=d.groupby('game_id').size().to_dict()
    if min(available.values())<budget//min(counts):
        raise ValueError(f'Insufficient annotations for exact equal-budget comparison: {available}')
    baseline=[]; rows=[]; samples=[]
    for h in games:
        test=g==h
        for j,label in enumerate(LABELS):
            baseline.append(dict(game_id=h,label=label,**metric(ys[test,j],m[test,j],0)))
    clip=pd.DataFrame(baseline).set_index(['game_id','label'])
    for seed in seeds:
        rng=np.random.default_rng(seed)
        orders={game:rng.permutation(np.flatnonzero(g==game)) for game in games}
        for game,order in orders.items():
            for rank,i in enumerate(order,1):
                samples.append(dict(seed=seed,rank=rank,**{k:d.at[i,k] for k in KEYS}))
        for k in counts:
            n=budget//k
            for h in games:
                test=g==h
                for subset in itertools.combinations([a for a in games if a!=h],k):
                    train=np.sort(np.concatenate([orders[a][:n] for a in subset]))
                    assert len(train)==budget and not np.any(g[train]==h)
                    for j,label in enumerate(LABELS):
                        y=ys[:,j]; known=train[np.isfinite(y[train])]
                        eligible=coverage(y[known],g[known],5,2)
                        scores=np.full(test.sum(),np.nan)
                        if eligible:
                            model=fit(x[known],y[known],g[known],'logistic',seed)
                            scores=model.predict_proba(x[test])[:,1]
                        r=metric(y[test],scores,.5)
                        b=clip.loc[(h,label)]
                        rows.append(dict(seed=seed,training_game_count=k,frames_per_game=n,game_id=h,
                            training_games=';'.join(subset),label=label,train_frames=len(train),
                            train_known=len(known),train_positive=int((y[known]==1).sum()),train_negative=int((y[known]==0).sum()),
                            trained=eligible,test_known=int(np.isfinite(y[test]).sum()),**r,
                            clip_auc=b.auc,clip_ba=b.balanced_accuracy,
                            fallback_auc=r['auc'] if eligible else b.auc,
                            fallback_ba=r['balanced_accuracy'] if eligible else b.balanced_accuracy))
            print(f'Seed {seed}, {k} training games: complete',flush=True)
    detail=pd.DataFrame(rows); pair=['game_id','label']; both=detail[detail.clip_auc.notna()].copy()
    # Every eligible pair has identical test annotations. All subsets are enumerated,
    # so mean across subsets within each pair, then macro-average across pairs.
    # Fixed common set requires every subset and seed at every count to support a fit.
    common=both.groupby(pair).auc.apply(lambda s:s.notna().all())
    common=common[common].reset_index()[pair]
    matched=both.merge(common,on=pair)
    summary=[]; by_pair=[]
    for (seed,k),part in detail.groupby(['seed','training_game_count'],sort=True):
        b=both[(both.seed==seed)&(both.training_game_count==k)]
        a=matched[(matched.seed==seed)&(matched.training_game_count==k)]
        p=b.groupby(pair).agg(coverage=('trained','mean'),conditional_auc=('auc','mean'),conditional_ba=('balanced_accuracy','mean'),
            fallback_auc=('fallback_auc','mean'),fallback_ba=('fallback_ba','mean'),clip_auc=('clip_auc','first'),clip_ba=('clip_ba','first')).reset_index()
        p['seed']=seed;p['training_game_count']=k;by_pair.append(p)
        summary.append(dict(seed=seed,training_game_count=k,frames_per_game=budget//k,total_train_frames=budget,
            subsets_per_holdout=part.groupby('game_id').training_games.nunique().iloc[0],
            trained_fraction=part.trained.mean(),both_class_coverage=p.coverage.mean(),both_class_pairs=len(p),
            fallback_auc=p.fallback_auc.mean(),fallback_ba=p.fallback_ba.mean(),clip_auc=p.clip_auc.mean(),clip_ba=p.clip_ba.mean(),
            conditional_auc=p.conditional_auc.mean(),conditional_ba=p.conditional_ba.mean(),
            common_pairs=len(common),common_auc=a.groupby(pair).auc.mean().mean(),common_ba=a.groupby(pair).balanced_accuracy.mean().mean()))
    s=pd.DataFrame(summary)
    agg=s.groupby(['training_game_count','frames_per_game','total_train_frames','subsets_per_holdout','both_class_pairs','common_pairs']).agg(
        **{col+'_mean':(col,'mean') for col in ['trained_fraction','both_class_coverage','fallback_auc','fallback_ba','clip_auc','clip_ba','conditional_auc','conditional_ba','common_auc','common_ba']},
        fallback_auc_sd=('fallback_auc','std'),fallback_ba_sd=('fallback_ba','std')).reset_index()
    output.mkdir(parents=True)
    for name,frame in [('summary',agg),('summary_by_seed',s),('metrics_by_fold',detail),('metrics_by_pair',pd.concat(by_pair,ignore_index=True)),
                       ('sample_order',pd.DataFrame(samples)),('zero_shot_baseline',clip.reset_index()),('matched_pairs',common)]:
        frame.to_csv(output/(name+'.csv'),index=False)
    cfg=dict(development_games=games,excluded_game='portal_2',encoder=encoder,schema_id=SCHEMA_ID,labels=list(LABELS),
        seeds=list(seeds),budget=budget,training_game_counts=list(counts),annotation_counts=available,
        min_per_class=5,min_games_per_class=2,classifier='existing train_classifier.fit logistic',
        sampling='all subsets of non-held-out development games; nested random frame ordering per game and seed; exact total included frames',
        primary='fixed all both-class held-out game-label pairs; use zero-shot only if supervised classifier not trainable; macro-average subsets within pair then pairs',
        conditional='available supervised results only; coverage varies; not directly comparable',
        common='pairs trainable in every subset, game count and seed; may be empty',
        numpy=np.__version__,sklearn=sklearn.__version__,
        inputs={str(p):digest(p) for p in [*features,*annotations]},
        code={Path(p).name:digest(Path(p)) for p in [__file__,sys.modules['experiments.visual.compare_annotation_budgets'].__file__,sys.modules['train_classifier'].__file__,sys.modules['data_io'].__file__,sys.modules['evaluate'].__file__,sys.modules['schema'].__file__]})
    (output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(agg.to_string(index=False));print(f'Saved {output}. No production models or inputs overwritten.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--budget',type=int,default=120)
    p.add_argument('--game-counts',nargs='+',type=int,default=[2,3,4,5])
    a=p.parse_args()
    if a.budget<=0:p.error('Budget must be positive')
    run([Path('features')/(g+'.npz') for g in DEVELOPMENT], [Path('annotations')/(g+'.csv') for g in DEVELOPMENT],a.output,a.seeds,a.budget,a.game_counts)

if __name__=='__main__': main()
