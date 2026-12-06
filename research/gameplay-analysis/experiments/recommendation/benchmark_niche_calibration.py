"""Matched comparison of old and updated niche scores; reuse frozen ranking and profiles."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.recommendation.benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors
from experiments.recommendation.benchmark_multi_interest import metrics, REPRESENTATIONS
from experiments.recommendation.benchmark_niche_ranking import rank

TARGETS=(0.,.5,1.)
CONFIGS=[('weighted',w) for w in (0.,.15,.35,.50)]+[('diversified',w) for w in (0.,.15,.35,.50)]

def read_catalog(path):
    c=pd.read_csv(path)
    required={'steam_app_id','name','tags','combined_features','niche_score','review_count','positive_ratio'}
    if not required<=set(c): raise ValueError(f'{path}: missing {required-set(c)}')
    ids=pd.to_numeric(c.steam_app_id,errors='raise')
    if not np.isfinite(ids).all() or not (ids%1==0).all() or ids.duplicated().any() or (ids<=0).any(): raise ValueError('Invalid Steam IDs')
    c.steam_app_id=ids.astype(int)
    for col in ('niche_score','review_count','positive_ratio'):
        c[col]=pd.to_numeric(c[col],errors='raise')
        if not np.isfinite(c[col]).all(): raise ValueError(f'Invalid {col}')
    if not c.niche_score.between(0,1).all() or not c.positive_ratio.between(0,1).all() or (c.review_count<0).any(): raise ValueError('Out-of-range catalog values')
    return c.sort_values('steam_app_id').reset_index(drop=True)

def score_variants(old,updated,reviews):
    # Descending review-count midrank: fewest reviews -> near 1; ties share score.
    n=len(reviews)
    if n<2: raise ValueError('At least two games required')
    pct=(pd.Series(reviews).rank(method='average',ascending=False).to_numpy()-1)/(n-1)
    log=np.log1p(reviews); span=np.ptp(log)
    log_score=(log.max()-log)/span if span else np.full(n,.5)
    return {'xavier_original':old,'alex_rate_percentile':updated,'count_percentile':pct,'log_count_minmax':log_score}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('catalog','updated-catalog','profiles','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--k',type=int,default=5); a=p.parse_args()
    if a.output.exists(): p.error('Output exists; use a new versioned directory')
    if not 1<=a.k<=20: p.error('k must be 1..20')
    c=read_catalog(a.catalog); new=read_catalog(a.updated_catalog)
    if not c.steam_app_id.equals(new.steam_app_id): raise ValueError('Catalog ID sets differ; cannot isolate niche scoring')
    for col in ('name','tags','combined_features','review_count','positive_ratio'):
        if not c[col].equals(new[col]): raise ValueError(f'Catalogs differ in {col}; cannot isolate niche scoring')
    ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).str.strip().to_numpy(); keys=np.array([x.casefold() for x in names]); lookup={i:j for j,i in enumerate(ids)}
    reviews=c.review_count.to_numpy(); scores=score_variants(c.niche_score.to_numpy(),new.niche_score.to_numpy(),reviews)
    profiles=pd.read_csv(a.profiles,dtype=str)
    if not {'profile_id','triple','favorite_ids'}<=set(profiles) or profiles.empty or profiles.profile_id.duplicated().any(): raise ValueError('Invalid profile file')
    tags=[split_tags(t) if pd.notna(t) else [] for t in c.tags]; combined=c.combined_features.astype(str).map(split_tags).tolist(); tagged=np.array([bool(t) for t in tags]); tagsets=[{norm(t) for t in ts} for ts in tags]
    rows=[]; examples=[]; audit=[]; distribution=[]
    for variant,ns in scores.items():
        for target in TARGETS:
            distribution.append(dict(niche_variant=variant,target=target,n_games=len(ns),within_005=int((np.abs(ns-target)<=.05+1e-12).sum()),min=ns.min(),q10=np.quantile(ns,.1),q25=np.quantile(ns,.25),median=np.median(ns),q75=np.quantile(ns,.75),q90=np.quantile(ns,.9),max=ns.max(),unique_scores=len(np.unique(ns))))
    def run(s,avail,rep,pid,triple,y=None):
        for variant,ns in scores.items():
            for target in TARGETS:
                for mode,w in CONFIGS:
                    picks=rank(s,avail,ids,keys,ns,target,a.k,w,mode)
                    assert len(set(keys[picks]))==a.k and avail[picks].all()
                    common=dict(profile_id=pid,triple=triple,representation=rep,niche_variant=variant,method=mode,niche_weight=w,target=target)
                    if y is None:
                        for i,j in enumerate(picks,1): examples.append(dict(**common,rank=i,steam_app_id=ids[j],name=names[j],niche_score=ns[j],alex_rate_percentile=scores['alex_rate_percentile'][j],count_percentile=scores['count_percentile'][j],review_count=reviews[j],mean_similarity=s[:,j].mean()))
                    else:
                        rows.append(dict(**common,**metrics(y,avail,picks),native_target_error=float(np.abs(ns[picks]-target).mean()),rate_percentile_target_error=float(np.abs(scores['alex_rate_percentile'][picks]-target).mean()),count_percentile_target_error=float(np.abs(scores['count_percentile'][picks]-target).mean()),mean_rate_percentile=float(scores['alex_rate_percentile'][picks].mean()),mean_count_percentile=float(scores['count_percentile'][picks].mean()),mean_log_reviews=float(np.log1p(reviews[picks]).mean()),median_reviews=float(np.median(reviews[picks])),mean_similarity=float(s[:,picks].mean()),mean_max_similarity=float(s[:,picks].max(axis=0).mean())))
    for triple,group in profiles.groupby('triple',sort=True):
        fs=triple.split('+'); y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in fs]); hide=lambda t:any(blocked(t,*FAMILIES[f]) for f in fs)
        for rep in REPRESENTATIONS:
            docs=combined if rep.startswith('combined') else [sorted(set(t)) for t in tags]
            masked=[[t for t in d if not hide(t)] for d in docs]; assert not any(hide(t) for d in masked for t in d)
            audit.extend(dict(triple=triple,representation=rep,removed_token=t) for t in sorted({t for d in docs for t in d if hide(t)}))
            x=vectors(masked,rep)
            for profile in group.itertuples():
                q=np.array([lookup[int(i)] for i in profile.favorite_ids.split('|')]); avail=tagged&~np.isin(keys,keys[q]); s=np.clip((x[q]@x.T).toarray(),0,1)
                if (y[avail].sum(axis=0)==0).any(): raise ValueError('No eligible positives')
                run(s,avail,rep,profile.profile_id,triple,y)
        print(f'{triple}: {len(group)} profiles',flush=True)
    ex=[379720,413150,289070,620,367520]
    if all(i in lookup for i in ex):
        q=np.array([lookup[i] for i in ex]); avail=~np.isin(keys,keys[q])
        for rep in REPRESENTATIONS:
            x=vectors(combined if rep.startswith('combined') else [sorted(set(t)) for t in tags],rep)
            run(np.clip((x[q]@x.T).toarray(),0,1),avail,rep,'example','unmasked')
    df=pd.DataFrame(rows); group=['representation','niche_variant','method','niche_weight','target']
    cols=['precision_at_k','ndcg_at_k','interest_coverage','all_interests_hit','native_target_error','rate_percentile_target_error','count_percentile_target_error','mean_rate_percentile','mean_count_percentile','mean_log_reviews','median_reviews','mean_similarity','mean_max_similarity']
    # Verify zero-weight controls are invariant to scoring scale and target.
    z=df[df.niche_weight==0]
    if (z.groupby(['profile_id','representation','method'])[['precision_at_k','ndcg_at_k','interest_coverage','median_reviews','mean_similarity']].agg(lambda x:x.max()-x.min()).to_numpy()>1e-10).any(): raise AssertionError('Zero-weight invariance failed')
    by=df.groupby(['triple']+group)[cols].mean().reset_index(); summary=by.groupby(group)[cols].mean().reset_index()
    # Pair each encoding against old encoding at identical profile/mode/weight/target.
    key=['profile_id','representation','method','niche_weight','target']; comparable=[x for x in cols if x!='native_target_error']
    base=df[df.niche_variant=='xavier_original'].set_index(key)[comparable]; paired=df.join(base,on=key,rsuffix='_old',validate='many_to_one')
    for col in comparable: paired[col+'_delta']=paired[col]-paired[col+'_old']
    delta_cols=[x+'_delta' for x in comparable]; deltas=paired.groupby(['triple']+group)[delta_cols].mean().reset_index().groupby(group)[delta_cols].mean().reset_index()
    a.output.mkdir(parents=True)
    for name,obj in [('summary',summary),('metrics_by_triple',by),('metrics_by_profile',df),('paired_deltas',deltas),('score_distribution',pd.DataFrame(distribution)),('unmasked_examples',pd.DataFrame(examples)),('mask_audit',pd.DataFrame(audit)),('score_by_game',pd.DataFrame({'steam_app_id':ids,'name':names,'review_count':reviews,**scores}))]: obj.to_csv(a.output/(name+'.csv'),index=False)
    cfg=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),updated_catalog_sha256=hashlib.sha256(a.updated_catalog.read_bytes()).hexdigest(),profiles_sha256=hashlib.sha256(a.profiles.read_bytes()).hexdigest(),n_games=len(c),n_profiles=len(profiles),k=a.k,targets=TARGETS,configs=CONFIGS,representations=REPRESENTATIONS,variants=list(scores),candidate_pool=200,limitations='Synthetic hidden-tag relevance, not user ratings. Alex scores are read from updated catalog, not independently recomputed; release dates unavailable. Native errors are scale-specific; use common rate/count percentile target errors for comparisons. Review counts are imperfect popularity proxies; age-adjusted and total-count percentiles describe different concepts. Same profiles used for exploration; no untouched test profiles. No dislikes or visual data.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'{len(df):,} evaluations; {len(profiles)} profiles')
    print(summary[(summary.representation=='combined_original_tfidf')&(summary.method=='weighted')&(summary.niche_weight==.35)][['niche_variant','target','ndcg_at_k','rate_percentile_target_error','count_percentile_target_error','median_reviews']].to_string(index=False))
if __name__=='__main__': main()
