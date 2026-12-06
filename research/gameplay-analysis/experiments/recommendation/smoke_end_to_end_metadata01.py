"""Small synthetic test; does not read or modify real project artifacts."""
import tempfile
from pathlib import Path
import zipfile
import pandas as pd
import benchmark_end_to_end01 as e

def main():
    rows=[]
    for family,(aliases,_) in e.FAMILIES.items():
        for i in range(12):
            j=len(rows)+1
            tag=aliases[0]+', '+['adventure','action','casual','rpg'][i%4]+', variant'+str(i%3)
            rows.append(dict(steam_app_id=j,name=f'game{j}',tags=tag,combined_features=tag+', feature'+str(i%5),niche_score=(j%10)/10,review_count=j*10,positive_ratio=.8))
    a=pd.DataFrame(rows); b=a.copy(); b['niche_score']=1-a.niche_score
    old=e.prepare(a,set(),n=1)[6]
    old_sets={tuple(sorted(map(int,s.split('|')))) for s in old.favorite_ids}
    p=e.prepare(a,old_sets,n=2)
    assert not old_sets & {tuple(sorted(map(int,s.split('|')))) for s in p[6].favorite_ids}
    d=e.evaluate(a,b,p)
    assert len(d['profiles'])==12 and len(d['metrics_by_profile'])==12*2*2*3*6
    assert len(d['rankings'])==len(d['metrics_by_profile'])*15 and len(d['summary'])==72 and len(d['bootstrap'])==144
    adj=d['adjacent_deltas']; skip=adj[(adj.policy==e.POLICIES[-1])&(adj.scenario=='skip_only')]
    assert (skip.later_ndcg_delta==0).all()
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)/'synthetic'; out.mkdir()
        for name,df in d.items(): df.to_csv(out/(name+'.csv'),index=False)
        (out/'config.json').write_text('{}')
        e.package(out); dest=Path(t)/'synthetic_results.zip'
        with zipfile.ZipFile(dest) as z: assert z.testzip() is None and set(z.namelist())==set(e.FILES)
        try: e.package(out)
        except FileExistsError: pass
        else: raise AssertionError('Archive overwrite not prevented')
    print('Synthetic smoke test passed: fresh profiles, matched policies, unique predictions, incremental deltas, package integrity and no overwrite.')
if __name__=='__main__': main()
