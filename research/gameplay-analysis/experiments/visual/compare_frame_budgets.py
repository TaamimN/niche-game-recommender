"""Compare sampling budgets using cached CLIP embeddings; no new inference or fitting."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path
import sys
from config.workspace_paths import ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
from data_io import read_cache
from schema import LABELS, SCHEMA_ID


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan, dtype=float), where=n > 1e-12)


def top(s, i):
    s = s.copy(); s[i] = -np.inf
    if np.isnan(s).any(): return -1
    winners = np.flatnonzero(np.isclose(s, np.max(s), rtol=0, atol=1e-9))
    return int(winners[0]) if len(winners) == 1 else -1


def make_profile(v, ids, ref):
    raw = v['raw_clip'][ids].mean(axis=0, dtype=float)
    return {**{k: unit(a[ids].mean(axis=0, dtype=float)) for k,a in v.items()},
            'centered_clip': unit(unit(raw) - ref)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', nargs='+', required=True)
    p.add_argument('--classifier', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--budgets', nargs='+', type=int, default=[10,20,30,40,80,150])
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if len(set(a.games)) != len(a.games) or len(a.games)<3 or min(a.budgets+[a.repeats])<1 or len(set(a.budgets))!=len(a.budgets): p.error('Use >=3 distinct games, unique positive budgets and positive repeats')
    if a.output.exists(): p.error('Choose a fresh output directory')
    b = joblib.load(a.classifier) # trusted locally trained classifier only
    ref = np.load(a.reference, allow_pickle=False)
    labels = [l for l in LABELS if l in b['models']]
    if b.get('schema_id') != SCHEMA_ID or not labels or ref.shape != (b['embedding_dim'],) or not np.isfinite(ref).all(): raise ValueError('Invalid classifier or reference')
    data=[]; coverage=[]
    for g in a.games:
        t,x,m,name = read_cache(Path('features')/(g+'.npz'))
        if set(t.game_id)!={g} or t.session_id.nunique()!=1 or name!=b['model_name'] or x.shape[1]!=b['embedding_dim'] or len(t)<4:
            raise ValueError(f'{g}: expected one recording with matching model and >=4 frames')
        order=np.argsort(t.timestamp_s.to_numpy(), kind='stable')
        x=x[order];m=m[order]
        scores=np.column_stack([b['models'][l].predict_proba(x)[:,1] for l in labels])
        data.append({'raw_clip':x,'zero_shot':m[:,[list(LABELS).index(l) for l in labels]],'logistic':2*scores-1})
        coverage.append(dict(game_id=g,frames=len(x),query_pool_frames=len(x)-len(x)//3,reference_frames=len(x)//3,trained_on_game=g in set(b['training_games'])))
    rng=np.random.default_rng(a.seed); rows=[]
    for rep in range(a.repeats):
        # One held-out third of each recording per repeat; shared across all budgets/methods.
        splits=[]; galleries=[]
        for v in data:
            n=len(v['raw_clip']); order=rng.permutation(n); ref_ids=order[:n//3]; pool=np.sort(order[n//3:]);splits.append(pool)
            galleries.append(make_profile(v,ref_ids,ref))
        methods=list(galleries[0]); matrices={k:np.stack([g[k] for g in galleries]) for k in methods}
        for i,(g,v,pool) in enumerate(zip(a.games,data,splits)):
            for n in sorted(a.budgets):
                if n>len(pool): continue
                for sampling,ids in [('random',rng.choice(pool,n,replace=False)),('time_stratified',np.array([rng.choice(chunk) for chunk in np.array_split(pool,n)]))]:
                    q=make_profile(v,ids,ref)
                    for k in methods:
                        mat=matrices[k]; base=mat@mat[i]; new=mat@q[k]; oldtop=top(base,i); newtop=top(new,i)
                        others=np.arange(len(data))!=i
                        rows.append(dict(repeat=rep,game_id=g,budget=n,sampling=sampling,representation=k,profile_cosine=float(new[i]),mean_absolute_pair_change=float(np.mean(np.abs(base[others]-new[others]))),top_agreement=float(oldtop==newtop) if min(oldtop,newtop)>=0 else np.nan,reference_top=a.games[oldtop] if oldtop>=0 else '',sample_top=a.games[newtop] if newtop>=0 else ''))
    if not rows: raise ValueError('No eligible budgets for these caches')
    d=pd.DataFrame(rows)
    def summarize(group):
        return d.groupby(group).agg(games=('game_id','nunique'),trials=('repeat','size'),mean_profile_cosine=('profile_cosine','mean'),p05_profile_cosine=('profile_cosine',lambda x:x.quantile(.05)),mean_absolute_pair_change=('mean_absolute_pair_change','mean'),top_agreement=('top_agreement','mean'),valid_top_comparisons=('top_agreement','count')).reset_index()
    a.output.mkdir(parents=True)
    pd.DataFrame(coverage).to_csv(a.output/'coverage.csv',index=False)
    d.to_csv(a.output/'trials.csv',index=False)
    summary=summarize(['budget','sampling','representation']);summary.to_csv(a.output/'summary.csv',index=False)
    summarize(['game_id','budget','sampling','representation']).to_csv(a.output/'by_game.csv',index=False)
    cfg=dict(games=a.games,budgets=a.budgets,repeats=a.repeats,seed=a.seed,classifier=str(a.classifier),classifier_sha256=hashlib.sha256(a.classifier.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),labels=labels,training_games=list(map(str,b['training_games'])),design='Random disjoint reference third and query pool per game per repeat; fixed reference gallery within repeat, compare same-game reference query versus sampled query against other reference profiles. Random vs stratified over sorted timestamps. Larger budgets may use fewer query games. No new training or annotations.',limitations='Same recordings, potentially adjacent frames; not independent recordings or relevance validation. Fixed centering/classifier may have seen these games; reference gallery is finite and noisy. Trials not independent. Budget subsets not nested.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(pd.DataFrame(coverage).to_string(index=False));print(summary.to_string(index=False));print('Saved',a.output)

if __name__=='__main__':main()
