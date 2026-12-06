"""Fresh synthetic-profile metadata ablation. No gameplay inputs or production changes."""
import argparse, hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark_metadata_baselines import FAMILIES, split_tags, norm, blocked, vectors
from benchmark_multi_interest import TRIPLES, metrics
from benchmark_niche_calibration import read_catalog

ROOT=Path(__file__).resolve().parents[2]
SEED=20261129
K=5; ROUNDS=3; PER_TRIPLE=30
TARGETS=(.5,1.)
SCENARIOS=('skip_only','oracle_dislike','noisy_dislike')
MODES=('masked','complete')
POLICIES=('A_xavier_mean','A2_xavier_niche35','B_reduced_idf_mean','C_diversified','D_diversified_niche','E_explicit_dislike')
EXPECTED={'original':'5bdb73de3e246b7b2b827241ca454ca3df9f95676e1c56d1ecf3250fe1123bb7','alex':'bbe4dc5e19e217544b379f0abfcb996c0ed1c02fcf1ea8ec72801628148080a8','development_profiles':'e6e9271bd78690bced1669c10f1ca13e708f9a24470fa2423d9e56d0ac28abfd'}
RESERVED={'dishonored','hedgewars','freedroidrpg'}
FILES=('config.json','profiles.csv','eligibility.csv','mask_audit.csv','summary.csv','metrics_by_profile.csv','metrics_by_round.csv','rankings.csv','paired_deltas.csv','adjacent_deltas.csv','bootstrap.csv')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stable_seed(*parts): return int.from_bytes(hashlib.sha256(':'.join(map(str,parts)).encode()).digest()[:8],'little')

def load(root, check=True):
    paths={'original':root/'artifacts/catalog/cleaned_games.csv','alex':root/'artifacts/catalog/cleaned_games_alex.csv','development_profiles':root/'artifacts/experiments/recommendation/multi_interest_01/profiles.csv'}
    for p in paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    hashes={k:sha(p) for k,p in paths.items()}
    if check:
        for k,h in EXPECTED.items():
            if hashes[k]!=h: raise ValueError(f'{k} fingerprint mismatch: {hashes[k]} expected {h}; stop and investigate, do not replace catalog')
    a,b=read_catalog(paths['original']),read_catalog(paths['alex'])
    if check and len(a)!=1621: raise ValueError('Expected 1621 catalog rows')
    for col in ('steam_app_id','name','tags','combined_features','review_count','positive_ratio'):
        if not a[col].equals(b[col]): raise ValueError(f'Catalog mismatch in {col}')
    old=pd.read_csv(paths['development_profiles'],dtype=str)
    if check and (len(old)!=180 or old.profile_id.duplicated().any()): raise ValueError('Unexpected development profile membership')
    old_sets={tuple(sorted(map(int,s.split('|')))) for s in old.favorite_ids}
    return a,b,old_sets,hashes

def prepare(a,old_sets,n=PER_TRIPLE):
    ids=a.steam_app_id.to_numpy(); names=a.name.astype(str).str.strip().to_numpy(); keys=np.array([v.casefold() for v in names])
    tags=[split_tags(t) if pd.notna(t) else [] for t in a.tags]
    tagsets=[{norm(t) for t in ts} for ts in tags]
    allowed=np.array([bool(t) and norm(key) not in RESERVED and int(id_)!=205100 for t,key,id_ in zip(tags,keys,ids)])
    rng=np.random.default_rng(SEED); used=set(old_sets); profiles=[]; groups=[]; eligibility=[]
    for triple in TRIPLES:
        label='+'.join(triple); y=np.column_stack([[bool(set(FAMILIES[f][0])&t) for t in tagsets] for f in triple])
        pools=[np.flatnonzero(allowed&(y.sum(axis=1)==1)&y[:,i]) for i in range(3)]
        if min(map(len,pools))<5: raise ValueError(f'{label}: too few exclusive interests')
        queries=[]
        for attempt in range(n*1000):
            if len(queries)==n: break
            single=len(queries)%3
            q=np.concatenate([rng.choice(p,size=1 if i==single else 2,replace=False) for i,p in enumerate(pools)])
            canon=tuple(sorted(map(int,ids[q])))
            if canon in used or len(set(keys[q]))!=5: continue
            base=allowed&~np.isin(keys,keys[q])
            if len(set(keys[base]))<K*ROUNDS or (y[base].sum(axis=0)==0).any(): continue
            used.add(canon); rng.shuffle(q); pid=f'fresh01:{label}:{len(queries):03d}'
            queries.append((pid,q)); profiles.append(dict(profile_id=pid,triple=label,favorite_ids='|'.join(map(str,ids[q])),favorites=' | '.join(names[q])))
        if len(queries)!=n: raise ValueError(f'{label}: unable to generate {n} unique profiles')
        eligibility.append(dict(triple=label,exclusive_counts='|'.join(map(str,map(len,pools))),positive_counts='|'.join(map(str,y[allowed].sum(axis=0))),eligible_catalog_games=int(allowed.sum()),profiles=n))
        groups.append((triple,y,queries))
    return ids,names,keys,tags,allowed,groups,pd.DataFrame(profiles),pd.DataFrame(eligibility)

def rank(s,neg,eligible,ids,keys,niche_old,niche_new,target,policy):
    mean=s.mean(axis=0); mx=s.max(axis=0)
    diverse=policy in POLICIES[3:]
    pool=np.flatnonzero(eligible); rel=mx if diverse else mean
    pool=pool[np.lexsort((ids[pool],-rel[pool]))]
    if diverse: pool=pool[:200]
    covered=np.zeros(s.shape[0]); picks=[]; chosen=set()
    penalty=neg.max(axis=0) if policy=='E_explicit_dislike' and neg is not None else np.zeros(len(ids))
    for _ in range(K):
        avail=np.array([j for j in pool if keys[j] not in chosen],dtype=int)
        if not len(avail): raise ValueError('Insufficient unique titles')
        relevance=.5*mx+.5*np.maximum(s-covered[:,None],0).mean(axis=0) if diverse else mean
        if policy=='A2_xavier_niche35': score=.65*relevance+.35*(1-np.abs(niche_old-target))
        elif policy in POLICIES[4:]: score=.85*relevance+.15*(1-np.abs(niche_new-target))-.15*penalty
        else: score=relevance
        # For D/E match historical feedback implementation rounding and tie breaks.
        score=np.round(score,6) if diverse or policy=='A2_xavier_niche35' else score
        j=int(avail[np.lexsort((ids[avail],-relevance[avail],-score[avail]))[0]])
        picks.append(j); chosen.add(keys[j]); covered=np.maximum(covered,s[:,j])
    return np.array(picks,dtype=int)

def evaluate(a,b,prepared):
    ids,names,keys,tags,allowed,groups,profiles,eligibility=prepared
    combined=a.combined_features.astype(str).map(split_tags).tolist()
    niche_old=a.niche_score.to_numpy(); niche_new=b.niche_score.to_numpy(); reviews=a.review_count.to_numpy()
    sessions=[]; rounds=[]; rankings=[]; audit=[]
    for mode in MODES:
      for triple,y,queries in groups:
        label='+'.join(triple); relevant=y.any(axis=1)
        def hide(t): return mode=='masked' and any(blocked(t,*FAMILIES[f]) for f in triple)
        matrices=[]
        for docs,rep in [(combined,'combined_original_tfidf'),([sorted(set(t)) for t in tags],'tags_sqrt_idf')]:
            masked=[[t for t in d if not hide(t)] for d in docs]
            assert not any(hide(t) for d in masked for t in d)
            for token in sorted({t for d in docs for t in d if hide(t)}): audit.append(dict(mode=mode,triple=label,representation=rep,removed_token=token))
            matrices.append(vectors(masked,rep))
        for pid,q in queries:
          base=allowed&~np.isin(keys,keys[q]); noise=np.random.default_rng(stable_seed(SEED,pid)).random(len(ids))
          sims=[np.clip((x[q]@x.T).toarray(),0,1) for x in matrices]
          for target in TARGETS:
            nofeedback={}; first={}
            for scenario in SCENARIOS:
              for policy in POLICIES:
                rep=0 if policy in POLICIES[:2] else 1; s=sims[rep]; x=matrices[rep]
                common=dict(mode=mode,profile_id=pid,triple=label,target=target,scenario=scenario,policy=policy)
                seen=[]; dislikes=[]; rm=[]
                for rnd in range(1,ROUNDS+1):
                    avail=base&~np.isin(keys,keys[seen]); neg=np.clip((x[dislikes]@x.T).toarray(),0,1) if dislikes and policy==POLICIES[-1] else None
                    picks=rank(s,neg,avail,ids,keys,niche_old,niche_new,target,policy)
                    assert avail[picks].all() and len(set(keys[picks]))==K
                    if rnd==1:
                        if policy in first: assert np.array_equal(first[policy],picks)
                        first[policy]=picks.copy()
                        if policy==POLICIES[-1]: assert np.array_equal(first[POLICIES[-2]],picks)
                    explicit=np.zeros(K,dtype=bool) if scenario=='skip_only' else ~relevant[picks]
                    if scenario=='noisy_dislike': explicit=explicit|(relevant[picks]&(noise[picks]<.25))
                    seen.extend(picks.tolist()); dislikes.extend(picks[explicit].tolist())
                    m=metrics(y,base,picks); m.update(target_error=float(np.abs(niche_new[picks]-target).mean()),median_reviews=float(np.median(reviews[picks])),cumulative_interest_coverage=float(y[seen].any(axis=0).mean()))
                    rm.append(m); rounds.append(dict(**common,round=rnd,**m))
                    for i,j in enumerate(picks): rankings.append(dict(**common,round=rnd,rank=i+1,steam_app_id=int(ids[j]),name=names[j],proxy_relevant=int(relevant[j]),explicit_dislike=int(explicit[i]),niche_score=float(niche_new[j])))
                assert len(set(keys[seen]))==K*ROUNDS
                if scenario=='skip_only': nofeedback[policy]=seen.copy()
                elif policy!=POLICIES[-1]: assert nofeedback[policy]==seen
                if scenario=='skip_only' and policy==POLICIES[-1]: assert nofeedback[POLICIES[-2]]==seen
                sessions.append(dict(**common,first_ndcg=rm[0]['ndcg_at_k'],later_ndcg=np.mean([m['ndcg_at_k'] for m in rm[1:]]),later_precision=np.mean([m['precision_at_k'] for m in rm[1:]]),later_target_error=np.mean([m['target_error'] for m in rm[1:]]),final_interest_coverage=rm[-1]['cumulative_interest_coverage'],total_relevant=int(relevant[seen].sum()),later_median_reviews=np.mean([m['median_reviews'] for m in rm[1:]])))
        print(f'{mode}: {label}: {len(queries)} fresh profiles',flush=True)
    sess=pd.DataFrame(sessions); rdf=pd.DataFrame(rounds); ranks=pd.DataFrame(rankings)
    key=['mode','profile_id','target','scenario','policy']; assert not sess.duplicated(key).any(); assert not rdf.duplicated(key+['round']).any(); assert not ranks.duplicated(key+['round','rank']).any()
    group=['mode','target','scenario','policy']; measures=[c for c in sess if c not in group+['profile_id','triple']]
    summary=sess.groupby(group)[measures].mean().reset_index()
    pairkey=['mode','profile_id','target','scenario']; base=sess[sess.policy==POLICIES[0]][pairkey+measures].rename(columns={c:c+'_base' for c in measures})
    paired=sess.merge(base,on=pairkey,validate='many_to_one')
    for c in measures: paired[c+'_delta']=paired[c]-paired[c+'_base']
    deltas=paired.groupby(group)[[c+'_delta' for c in measures]].mean().reset_index()
    # Paired comparisons against A, and incremental changes against each predeclared parent.
    parents=dict(zip(POLICIES,[POLICIES[0],POLICIES[0],POLICIES[0],POLICIES[2],POLICIES[3],POLICIES[4]]))
    increment=[]; boot=[]
    for policy,parent in parents.items():
        child=sess[sess.policy==policy]; ref=sess[sess.policy==parent][pairkey+measures].rename(columns={c:c+'_parent' for c in measures})
        df=child.merge(ref,on=pairkey,validate='one_to_one')
        for c in measures: df[c+'_delta']=df[c]-df[c+'_parent']
        df['reference_policy']=parent
        increment.append(df)
    adjacent=pd.concat(increment,ignore_index=True)
    adj_summary=adjacent.groupby(group+['reference_policy'])[[c+'_delta' for c in measures]].mean().reset_index()
    for comparison,data in [('vs_xavier',paired),('vs_parent',adjacent)]:
      for g,df in data.groupby(group):
        v=df.later_ndcg_delta.to_numpy(); rng=np.random.default_rng(stable_seed(SEED,comparison,*g)); bs=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1)
        boot.append(dict(zip(group,g),comparison=comparison,reference_policy=POLICIES[0] if comparison=='vs_xavier' else parents[g[-1]],mean_delta=float(v.mean()),lo95=float(np.quantile(bs,.025)),hi95=float(np.quantile(bs,.975)),improved=int((v>1e-12).sum()),tied=int((np.abs(v)<=1e-12).sum()),worsened=int((v< -1e-12).sum()),n_profiles=len(v)))
    return {'profiles':profiles,'eligibility':eligibility,'mask_audit':pd.DataFrame(audit,columns=['mode','triple','representation','removed_token']),'summary':summary,'metrics_by_profile':sess,'metrics_by_round':rdf,'rankings':ranks,'paired_deltas':deltas,'adjacent_deltas':adj_summary,'bootstrap':pd.DataFrame(boot)}

def package(out):
    for fn in FILES:
        if not (out/fn).is_file(): raise ValueError(f'Missing output {fn}')
    dest=out.with_name(out.name+'_results.zip')
    if dest.exists(): raise FileExistsError(f'Archive already exists: {dest}; upload it')
    with dest.open('xb') as f:
        try:
            with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for fn in FILES: z.write(out/fn,fn)
            f.flush()
            with zipfile.ZipFile(dest) as z:
                if z.testzip(): raise ValueError('ZIP CRC failed')
        except BaseException:
            f.close(); dest.unlink(missing_ok=True); raise
    print(f'Upload this results ZIP: {dest}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',nargs='?',choices=['run','preflight','package'],default='run'); args=p.parse_args()
    out=ROOT/'artifacts/experiments/recommendation/end_to_end_metadata01'; stage=out.with_name(out.name+'.inprogress')
    if args.mode=='package': package(out); return
    a,b,old,hashes=load(ROOT); prepared=prepare(a,old)
    print(f'Preflight passed: {len(a)} catalog games, {len(prepared[6])} fresh profiles, {prepared[4].sum()} eligible tagged games; no old favorite sets reused.',flush=True)
    if args.mode=='preflight': return
    if out.exists() or stage.exists() or out.with_name(out.name+'_results.zip').exists(): raise FileExistsError('Existing results or staging preserved; use package for completed outputs; investigate interrupted staging before removing it')
    data=evaluate(a,b,prepared); stage.mkdir(parents=True)
    cfg=dict(input_sha256=hashes,source_sha256={p.name:sha(p) for p in [Path(__file__),*(Path(__file__).parent/n for n in ['benchmark_metadata_baselines.py','benchmark_multi_interest.py','benchmark_niche_calibration.py','benchmark_niche_ranking.py'])]},seed=SEED,n_profiles=len(prepared[6]),n_catalog=len(a),eligible_tagged=int(prepared[4].sum()),k=K,rounds=ROUNDS,policies=POLICIES,targets=TARGETS,modes=MODES,scenarios=SCENARIOS,limitations='Fresh combinations of existing synthetic tag-derived preferences, not independent games/users. Masked condition primary; complete condition exposes relevance tags and is circular. A reconstructs Xavier TF-IDF cosine mean, not exact API or upstream execution; A2 historical niche-weight sensitivity. All seen titles excluded, no new positive feedback, fixed 200 pool for diversified methods. Niche error measured on Alex scale across policies. Bootstrap profile-level descriptive intervals; reused games and tag families create dependencies. No visual input; reserved titles excluded from eligible queries and ranked outputs.')
    for name,df in data.items(): df.to_csv(stage/(name+'.csv'),index=False)
    (stage/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8'); stage.rename(out); package(out)
    print(data['summary'].query("mode=='masked'").to_string(index=False),flush=True)
if __name__=='__main__':
    try: main()
    except (OSError,ValueError,AssertionError) as exc: print(f'ERROR: {exc}\nExisting outputs preserved.',file=sys.stderr); sys.exit(1)
