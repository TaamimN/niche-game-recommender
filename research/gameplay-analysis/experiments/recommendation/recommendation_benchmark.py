"""Prepare blind, covered-catalog relevance judgments; score frozen rankings.
Run from gameplay_pipeline_v2. No model training or CLIP inference.
"""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

METHODS = ['metadata','metadata_raw','metadata_centered','metadata_logistic','metadata_centered_logistic']
MATRICES = {'raw':'raw_clip_cosine.csv','centered':'centered_clip_cosine.csv','logistic':'logistic_cosine.csv'}
KEYS=['query_steam_app_id','candidate_steam_app_id']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def tokens(s): return [t.strip().lower() for t in str(s).split(',') if t.strip()]
def ranks(x):
    return (pd.Series(x).rank(method='average').to_numpy()-1)/(len(x)-1)
def matrix(p, games):
    m=pd.read_csv(p,index_col=0)
    if m.index.has_duplicates or m.columns.has_duplicates or set(m.index)!=set(m.columns) or not set(games)<=set(m.index):
        raise ValueError(f'Invalid or incomplete matrix: {p}')
    x=m.loc[games,games].to_numpy(float)
    if not np.isfinite(x).all() or not np.allclose(x,x.T,atol=1e-6) or (np.abs(x)>1.000001).any():
        raise ValueError(f'Non-finite or invalid cosine values: {p}')
    return x

def prepare(a):
    if a.output.exists(): raise ValueError('Output already exists; use a fresh benchmark directory to preserve frozen rankings.')
    c=pd.read_csv(a.catalog); v=pd.read_csv(a.batch_dir/'steam_visual_profiles.csv')
    if c.steam_app_id.isna().any() or c.steam_app_id.duplicated().any(): raise ValueError('Invalid catalog Steam IDs')
    if v.steam_app_id.isna().any() or v.steam_app_id.duplicated().any() or v.game_id.duplicated().any(): raise ValueError('Invalid visual mapping')
    c=c.set_index('steam_app_id',drop=False); v=v.sort_values('steam_app_id').reset_index(drop=True)
    ids=v.steam_app_id.astype(int).tolist(); games=v.game_id.tolist(); n=len(ids)
    if n<max(a.k+1,3): raise ValueError(f'Need at least {max(a.k+1,3)} mapped games for k={a.k}; currently {n}. Process more videos first.')
    if not set(ids)<=set(c.index): raise ValueError('Visual ID missing in catalog')
    names=c.loc[ids,'name'].astype(str).tolist()
    if names!=v.steam_name.astype(str).tolist(): raise ValueError('Catalog and visual profile names differ; check catalog snapshot')
    full=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False).fit_transform(c.combined_features.astype(str))
    x=full[c.index.get_indexer(ids)]; meta=(x@x.T).toarray()
    ms={k:matrix(a.batch_dir/f,games) for k,f in MATRICES.items()}
    rng=np.random.default_rng(a.seed); judgments=[]; rankings=[]
    for i in rng.permutation(n):
        js=np.array([j for j in range(n) if j!=i]); mr=ranks(meta[i,js]); vr={k:ranks(m[i,js]) for k,m in ms.items()}
        scores={'metadata':mr,'metadata_raw':(mr+vr['raw'])/2,'metadata_centered':(mr+vr['centered'])/2,'metadata_logistic':(mr+vr['logistic'])/2,'metadata_centered_logistic':(mr+(vr['centered']+vr['logistic'])/2)/2}
        for j in rng.permutation(js):
            judgments.append(dict(query_steam_app_id=ids[i],query_game=names[i],candidate_steam_app_id=ids[j],candidate_game=names[j],relevance='',notes=''))
        for method,vals in scores.items():
            order=sorted(range(len(js)),key=lambda z:(-vals[z],-meta[i,js[z]],ids[js[z]]))
            for rank,z in enumerate(order,1):
                rankings.append(dict(query_steam_app_id=ids[i],candidate_steam_app_id=ids[js[z]],method=method,rank=rank,score=vals[z]))
    a.output.mkdir(parents=True)
    pd.DataFrame(judgments).to_csv(a.output/'ratings.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rankings).to_csv(a.output/'rankings_key.csv',index=False)
    v[['game_id','steam_app_id','steam_name','role','n_frames','trained_on_game']].to_csv(a.output/'coverage.csv',index=False)
    sources=[a.catalog,a.batch_dir/'steam_visual_profiles.csv',a.batch_dir/'batch_config.json',*(a.batch_dir/f for f in MATRICES.values())]
    cfg=dict(k=a.k,seed=a.seed,methods=METHODS,weight=.5,n_games=n,scope='All ordered pairs of visually covered catalog games; single favorite; no niche rerank; fit TF-IDF on full catalog.',source_sha256={str(p):sha(p) for p in sources},rankings_sha256=sha(a.output/'rankings_key.csv'),rating_scale='0 none; 1 slight; 2 moderate; 3 high; blank unknown')
    (a.output/'benchmark_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'Prepared {n} queries, {len(judgments)} judgments per rater, K={a.k}. Give raters ONLY ratings.csv. Keep rankings_key.csv unchanged.')

def score(a):
    cfg=json.loads((a.benchmark/'benchmark_config.json').read_text(encoding='utf-8')); key=a.benchmark/'rankings_key.csv'
    if sha(key)!=cfg['rankings_sha256']: raise ValueError('Frozen rankings changed')
    r=pd.read_csv(key); template=pd.read_csv(a.benchmark/'ratings.csv',encoding='utf-8-sig'); expected=template[KEYS].sort_values(KEYS).reset_index(drop=True)
    if a.output.exists(): raise ValueError('Score output already exists; choose a new path')
    results=[]; diagnostics=[]; k=int(cfg['k'])
    for path in a.ratings:
        d=pd.read_csv(path,encoding='utf-8-sig'); actual=d[KEYS].sort_values(KEYS).reset_index(drop=True)
        if not actual.equals(expected): raise ValueError(f'{path}: missing, duplicate or changed pair IDs')
        # Blank means unknown; reject malformed ratings, never treat them as zero.
        raw=d.relevance.astype('string').str.strip(); missing=raw.isna()|raw.eq('').fillna(False); vals=pd.to_numeric(raw,errors='coerce')
        if ((~missing)&(~vals.isin([0,1,2,3]))).any(): raise ValueError(f'{path}: ratings must be blank or 0,1,2,3')
        d['relevance']=vals; ncomplete=0
        for q,g in d.groupby(KEYS[0]):
            if g.relevance.isna().any():
                diagnostics.append(dict(rater=path.stem,query_steam_app_id=q,status='incomplete',known=int(g.relevance.notna().sum()),total=len(g))); continue
            truth=g.set_index(KEYS[1]).relevance; total=int((truth>=2).sum()); ideal=np.sort(truth.to_numpy())[::-1][:k]; discount=np.log2(np.arange(2,k+2)); idcg=float(np.sum((2**ideal-1)/discount))
            if idcg==0:
                diagnostics.append(dict(rater=path.stem,query_steam_app_id=q,status='all_zero',known=len(g),total=len(g)));continue
            ncomplete+=1; diagnostics.append(dict(rater=path.stem,query_steam_app_id=q,status='scored',known=len(g),total=len(g)))
            for method,rr in r[r[KEYS[0]]==q].groupby('method'):
                top=rr.sort_values('rank').head(k); y=truth.loc[top[KEYS[1]]].to_numpy(); hits=int((y>=2).sum()); ndcg=float(np.sum((2**y-1)/discount)/idcg)
                results.append(dict(rater=path.stem,query_steam_app_id=q,method=method,k=k,ndcg=ndcg,precision=hits/k,recall=hits/total if total else np.nan))
        print(f'{path.name}: {ncomplete} scored queries; incomplete/all-zero queries excluded for every method')
    a.output.mkdir(parents=True); pd.DataFrame(diagnostics).to_csv(a.output/'query_coverage.csv',index=False)
    if not results: print('No complete informative queries; fill more ratings.');return
    df=pd.DataFrame(results); df.to_csv(a.output/'per_query.csv',index=False)
    summary=df.groupby(['rater','method']).agg(queries=('ndcg','size'),ndcg=('ndcg','mean'),precision=('precision','mean'),recall=('recall','mean'),recall_queries=('recall','count')).reset_index()
    summary.to_csv(a.output/'summary_by_rater.csv',index=False)
    print(summary.to_string(index=False)); print('Compare methods within each rater; ratings are not independent replications across games.')

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    b=sub.add_parser('prepare'); b.add_argument('--catalog',type=Path,required=True); b.add_argument('--batch-dir',type=Path,required=True); b.add_argument('--output',type=Path,required=True); b.add_argument('--k',type=int,default=3); b.add_argument('--seed',type=int,default=42)
    s=sub.add_parser('score'); s.add_argument('--benchmark',type=Path,required=True); s.add_argument('--ratings',type=Path,nargs='+',required=True); s.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='prepare':
        if a.k<1: p.error('k must be positive')
        prepare(a)
    else:
        if len({p.stem for p in a.ratings})!=len(a.ratings): p.error('Use unique rating filenames per rater')
        score(a)
if __name__=='__main__': main()
