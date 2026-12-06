"""Train frozen-CLIP linear probes with game-disjoint evaluation and explicit holdouts."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from schema import LABELS,SCHEMA_ID
from data_io import load_features,load_annotations,align
from evaluate import report


def coverage(y,g,minimum,min_games):
    return all(np.sum(y==c)>=minimum and len(set(g[y==c]))>=min_games for c in [0,1])

def fit(x,y,g,kind="logistic",seed=42):
    # Equalize total weight of each game within each class, then equalize classes.
    w=np.zeros(len(y))
    for c in [0,1]:
        gs=np.unique(g[y==c])
        for game in gs:
            mask=(y==c)&(g==game);w[mask]=len(y)/(2*len(gs)*mask.sum())
    if kind == 'mlp':
        from sklearn.neural_network import MLPClassifier
        # Deliberately small, fixed architecture; same class/game weights as linear probe.
        model = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', solver='lbfgs',
                              alpha=1.0, max_iter=400, random_state=seed)
    else:
        model = LogisticRegression(C=1.0,max_iter=1000)
    return model.fit(x,y.astype(int),sample_weight=w)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',nargs='+',type=Path,required=True);p.add_argument('--annotations',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=['logistic','mlp'],default='logistic');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--holdout-games',nargs='+',default=[]);p.add_argument('--min-per-class',type=int,default=5);p.add_argument('--min-games-per-class',type=int,default=2);p.add_argument('--reviewed-only',action='store_true');a=p.parse_args()
    if a.model=='mlp':
        import inspect
        from sklearn.neural_network import MLPClassifier
        if 'sample_weight' not in inspect.signature(MLPClassifier.fit).parameters:p.error('MLP requires scikit-learn >= 1.7 for sample weights.')
    if a.min_per_class<2 or a.min_games_per_class<1:p.error('Invalid coverage thresholds')
    if a.output.exists():p.error('Use a fresh output directory.')
    table,x,m,name=load_features(a.features);d,ix=align(table,load_annotations(a.annotations),a.reviewed_only);x=x[ix];m=m[ix];g=d.game_id.to_numpy(str)
    unknown=set(a.holdout_games)-set(g)
    if unknown:p.error(f'Holdout games not in data: {unknown}')
    trainpool=~np.isin(g,a.holdout_games)
    if not trainpool.any():p.error('No training games remain.')
    train_games=sorted(set(g[trainpool]));models={};rows=[]
    # Predict each held-out game using only other development games. Reserved final games never enter CV.
    oof=d.copy();held=d.copy()
    for j,label in enumerate(LABELS):
        y=d[label].to_numpy(float);known=np.isfinite(y);tr=trainpool&known
        r=dict(label=label,positive=int(sum(y[tr]==1)),negative=int(sum(y[tr]==0)),unknown=int(sum(trainpool&~known)),positive_games=len(set(g[tr&(y==1)])),negative_games=len(set(g[tr&(y==0)])),trained=False,valid_cv_games=0)
        oof['clip_margin_'+label]=m[:,j];held['clip_margin_'+label]=m[:,j]
        oof['student_score_'+label]=np.nan;held['student_score_'+label]=np.nan
        for game in train_games:
            t=tr&(g!=game);v=trainpool&(g==game)
            if not coverage(y[t],g[t],a.min_per_class,a.min_games_per_class):continue
            model=fit(x[t],y[t],g[t],a.model,a.seed);oof.loc[v,'student_score_'+label]=model.predict_proba(x[v])[:,1];r['valid_cv_games']+=1
        if coverage(y[tr],g[tr],a.min_per_class,a.min_games_per_class):
            model=fit(x[tr],y[tr],g[tr],a.model,a.seed);models[label]=model;r['trained']=True
            if (~trainpool).any():held.loc[~trainpool,'student_score_'+label]=model.predict_proba(x[~trainpool])[:,1]
        rows.append(r)
    a.output.mkdir(parents=True)
    cov=pd.DataFrame(rows);cov.to_csv(a.output/'coverage.csv',index=False)
    report(oof.loc[trainpool]).to_csv(a.output/'cv_by_game.csv',index=False)
    oof.loc[trainpool].to_csv(a.output/'cv_predictions.csv',index=False)
    if (~trainpool).any():
        report(held.loc[~trainpool]).to_csv(a.output/'holdout_by_game.csv',index=False);held.loc[~trainpool].to_csv(a.output/'holdout_predictions.csv',index=False)
    joblib.dump(dict(models=models,probe_type=a.model,seed=a.seed,model_name=name,embedding_dim=x.shape[1],schema_id=SCHEMA_ID,labels=list(LABELS),training_games=train_games,holdout_games=a.holdout_games,min_games_per_class=a.min_games_per_class),a.output/'classifier.joblib')
    print('Probe:',a.model);print(cov.to_string(index=False));print(f'Trained {len(models)} classifiers on {train_games}. Reserved games: {a.holdout_games}.')
    print('NaN metrics mean insufficient coverage. Scores are not calibrated probabilities; provisional labels are not ground truth.')
if __name__=='__main__':main()
