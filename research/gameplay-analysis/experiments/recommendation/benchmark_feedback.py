"""Closed-loop synthetic feedback benchmark; no real-user labels or visual data."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.recommendation.benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors
from experiments.recommendation.benchmark_multi_interest import metrics
from experiments.recommendation.benchmark_niche_calibration import read_catalog

POLICIES = [('exclude_only',0.),('max_penalty',.15),('max_penalty',.35),('contrastive',.35)]
SCENARIOS = ['skip_only','oracle_dislike','noisy_dislike']
TARGETS = [.5,1.]
WEIGHT=.15

def select(s, neg, eligible, ids, keys, niche, target, k, policy, strength):
    """Keep positive-based candidate pool fixed in definition; adjust scores only for explicit dislikes."""
    mx=s.max(axis=0)
    pool=np.flatnonzero(eligible)
    pool=pool[np.lexsort((ids[pool],-mx[pool]))][:200]
    if policy=='exclude_only' or neg is None:
        penalty=np.zeros(len(ids))
    elif policy=='max_penalty':
        penalty=neg.max(axis=0)
    elif policy=='contrastive':
        penalty=np.maximum(neg.max(axis=0)-mx,0)
    else:
        raise ValueError(policy)
    covered=np.zeros(s.shape[0]); picks=[]; seen=set(); match=1-np.abs(niche-target)
    for _ in range(k):
        avail=np.array([j for j in pool if keys[j] not in seen],dtype=int)
        if not len(avail): raise ValueError('Not enough distinct candidate titles')
        rel=.5*mx+.5*np.maximum(s-covered[:,None],0).mean(axis=0)
        score=np.round((1-WEIGHT)*rel+WEIGHT*match-strength*penalty,6)
        j=int(avail[np.lexsort((ids[avail],-rel[avail],-score[avail]))[0]])
        picks.append(j); seen.add(keys[j]); covered=np.maximum(covered,s[:,j])
    return np.array(picks,dtype=int)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['catalog','profiles','output']: p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--k',type=int,default=5); p.add_argument('--rounds',type=int,default=3); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists; use a new versioned directory')
    if not 1<=a.k<=20 or not 2<=a.rounds<=10: p.error('k must be 1..20, rounds 2..10')
    c=read_catalog(a.catalog); ids=c.steam_app_id.to_numpy(); names=c.name.astype(str).str.strip().to_numpy(); keys=np.array([n.casefold() for n in names]); lookup={i:j for j,i in enumerate(ids)}
    niche=c.niche_score.to_numpy(); reviews=c.review_count.to_numpy(); tags=[split_tags(t) if pd.notna(t) else [] for t in c.tags]; tagged=np.array([bool(t) for t in tags]); tagsets=[{norm(t) for t in ts} for ts in tags]
    profiles=pd.read_csv(a.profiles,dtype=str)
    if profiles.empty or profiles.profile_id.duplicated().any(): raise ValueError('Invalid profiles')
    rows=[]; sessions=[]; rankings=[]; audit=[]
    for triple, group in profiles.groupby('triple',sort=True):
        fs=triple.split('+'); y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in fs]); relevant=y.any(axis=1)
        hide=lambda t:any(blocked(t,*FAMILIES[f]) for f in fs)
        docs=[sorted(set(t)) for t in tags]; masked=[[t for t in d if not hide(t)] for d in docs]
        assert not any(hide(t) for d in masked for t in d)
        audit.extend(dict(triple=triple,removed_token=t) for t in sorted({t for d in docs for t in d if hide(t)}))
        x=vectors(masked,'tags_sqrt_idf')
        for profile in group.itertuples():
            q=np.array([lookup[int(i)] for i in profile.favorite_ids.split('|')]); base=tagged&~np.isin(keys,keys[q]); s=np.clip((x[q]@x.T).toarray(),0,1)
            if len(set(keys[base]))<a.k*a.rounds or (y[base].sum(axis=0)==0).any(): raise ValueError('Insufficient eligible candidates or positives')
            # Fixed per-profile, per-candidate noise across policies, independent of presentation order.
            seed=int.from_bytes(hashlib.sha256(f'{a.seed}:{profile.profile_id}'.encode()).digest()[:8],'little'); noise=np.random.default_rng(seed).random(len(c))
            for target in TARGETS:
                initial=None; skip_control=None
                for scenario in SCENARIOS:
                    for policy,strength in POLICIES:
                        seen=[]; dislikes=[]; round_metrics=[]
                        common=dict(profile_id=profile.profile_id,triple=triple,target=target,scenario=scenario,policy=policy,penalty_weight=strength)
                        for rnd in range(1,a.rounds+1):
                            avail=base&~np.isin(keys,keys[seen]); neg=np.clip((x[dislikes]@x.T).toarray(),0,1) if dislikes else None
                            picks=select(s,neg,avail,ids,keys,niche,target,a.k,policy,strength)
                            assert avail[picks].all() and len(set(keys[picks]))==a.k
                            if rnd==1:
                                if initial is None: initial=picks.copy()
                                assert np.array_equal(initial,picks), 'Initial ranking must be matched'
                            # Hidden labels govern simulated feedback only, never the ranker.
                            explicit=(~relevant[picks]) if scenario!='skip_only' else np.zeros(a.k,bool)
                            if scenario=='noisy_dislike': explicit=explicit|(relevant[picks]&(noise[picks]<.25))
                            received=picks[explicit]; seen.extend(picks.tolist()); dislikes.extend(received.tolist())
                            m=metrics(y,base,picks); m.update(target_error=float(np.abs(niche[picks]-target).mean()),median_reviews=float(np.median(reviews[picks])),explicit_dislikes_received=len(received),proxy_relevant_disliked=int(relevant[received].sum()),cumulative_interest_coverage=float(y[seen].any(axis=0).mean()),cumulative_relevant=int(relevant[seen].sum()))
                            rows.append(dict(**common,round=rnd,**m)); round_metrics.append(m)
                            for rank,j in enumerate(picks,1): rankings.append(dict(**common,round=rnd,rank=rank,steam_app_id=int(ids[j]),name=names[j],proxy_relevant=int(relevant[j]),explicit_dislike=int(explicit[rank-1]),niche_score=niche[j]))
                        assert len(set(keys[seen]))==a.k*a.rounds
                        if scenario=='skip_only':
                            if skip_control is None: skip_control=seen.copy()
                            assert skip_control==seen, 'Skip-only must not trigger any penalty'
                        # Measure the effect after feedback, separately from the matched first round.
                        later=round_metrics[1:]
                        sessions.append(dict(**common,later_precision=float(np.mean([m['precision_at_k'] for m in later])),later_ndcg=float(np.mean([m['ndcg_at_k'] for m in later])),later_interest_coverage=float(np.mean([m['interest_coverage'] for m in later])),later_target_error=float(np.mean([m['target_error'] for m in later])),later_median_reviews=float(np.mean([m['median_reviews'] for m in later])),total_relevant=int(relevant[seen].sum()),total_unique_titles=len(seen),final_interest_coverage=float(y[seen].any(axis=0).mean()),total_dislikes=len(dislikes),proxy_relevant_disliked=int(relevant[dislikes].sum())))
        print(f'{triple}: {len(group)} profiles',flush=True)
    df=pd.DataFrame(rows); sess=pd.DataFrame(sessions)
    group=['target','scenario','policy','penalty_weight']; measures=[c for c in sess.columns if c not in group+['profile_id','triple']]
    by=sess.groupby(['triple']+group)[measures].mean().reset_index(); summary=by.groupby(group)[measures].mean().reset_index()
    rcols=['precision_at_k','ndcg_at_k','interest_coverage','target_error','median_reviews','cumulative_interest_coverage','cumulative_relevant','explicit_dislikes_received','proxy_relevant_disliked']
    rounds=df.groupby(['triple']+group+['round'])[rcols].mean().reset_index().groupby(group+['round'])[rcols].mean().reset_index()
    base=sess[sess.policy=='exclude_only'].set_index(['profile_id','target','scenario'])[measures]; paired=sess.join(base,on=['profile_id','target','scenario'],rsuffix='_base',validate='many_to_one')
    for col in measures: paired[col+'_delta']=paired[col]-paired[col+'_base']
    deltas=paired.groupby(['triple']+group)[[c+'_delta' for c in measures]].mean().reset_index().groupby(group)[[c+'_delta' for c in measures]].mean().reset_index()
    a.output.mkdir(parents=True)
    for name,obj in [('summary',summary),('by_round',rounds),('metrics_by_profile',sess),('metrics_by_round',df),('metrics_by_triple',by),('paired_deltas',deltas),('rankings',pd.DataFrame(rankings)),('mask_audit',pd.DataFrame(audit))]: obj.to_csv(a.output/(name+'.csv'),index=False)
    cfg=dict(catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),profiles_sha256=hashlib.sha256(a.profiles.read_bytes()).hexdigest(),n_profiles=len(profiles),n_games=len(c),k=a.k,rounds=a.rounds,seed=a.seed,targets=TARGETS,policies=POLICIES,scenarios=SCENARIOS,niche_weight=WEIGHT,representation='tags_sqrt_idf',candidate_pool=200,noise_probability=.25,limitations='Exploratory synthetic tag relevance; oracle dislikes intentionally unrealistically informative; noisy dislikes can include proxy-relevant games. No positive feedback update. All displayed titles excluded from future rounds regardless of feedback. Closed-loop trajectories differ after round one. No independent users or real-world feedback. Fixed initial favorites and development profiles; no production changes.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(f'{len(sess):,} sessions; {len(df):,} rounds'); print(summary[['target','scenario','policy','penalty_weight','later_precision','later_ndcg','final_interest_coverage','later_target_error']].to_string(index=False))
if __name__=='__main__': main()
