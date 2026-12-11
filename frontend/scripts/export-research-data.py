"""Regenerate website data from an independently verified v04 research checkout.
Usage from frontend: python scripts/export-research-data.py PATH_TO_RESEARCH_GAMEPLAY_ANALYSIS
Requires only Python's standard library. Verify the research checkout is at the pinned commit first.
"""
import csv, hashlib, io, json, sys
from pathlib import Path
commit='ce7f9687f94f3531c82cc53ff87a3747f114249e'
prefix='research/gameplay-analysis/'
paths={'metadata':'artifacts/experiments/recommendation/metadata_baseline_01/summary.csv','interests':'artifacts/experiments/recommendation/multi_interest_01/summary.csv','feedback':'artifacts/experiments/recommendation/feedback_01/summary.csv','snapshots':'artifacts/experiments/visual/compare_snapshot12_15_a050_20261129_003250_734048/summary.csv','niche':'artifacts/experiments/recommendation/niche_guardrails_01/summary.csv',**{k:'artifacts/profiles/batch_iteration_03_verified/'+v+'_cosine.csv' for k,v in [('raw','raw_clip'),('centered','centered_clip'),('zero','zero_shot'),('logistic','logistic')]}}
def number_or_text(x):
    try: return float(x) if '.' in x or 'e' in x.lower() else int(x)
    except ValueError: return x

def main():
    root=Path(sys.argv[1]); output=Path(__file__).resolve().parents[1]/'src/research/data.ts'
    # Refuse silently changed inputs: the current generated data contains the approved blob IDs.
    old=output.read_text(encoding='utf-8'); expected=json.loads(old.split('export const sources = ',1)[1].split(' as const;',1)[0]); data={}; sources={}
    for key,path in paths.items():
        b=(root/path).read_bytes(); sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        if sha!=expected[key]['blob']: raise ValueError(f'Unexpected historical blob: {key}')
        rows=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
        if any(None in r or None in r.values() for r in rows): raise ValueError(f'Malformed rows: {key}')
        data[key]=[{k:number_or_text(v) for k,v in r.items()} for r in rows];sources[key]={'path':prefix+path,'blob':sha}
    output.write_text('// Generated from v04 research artifacts; do not hand-edit.\nexport const researchCommit = "'+commit+'";\nexport const sources = '+json.dumps(sources,indent=2)+' as const;\nexport const results = '+json.dumps(data,indent=2)+';\nexport function sourceUrl(key: keyof typeof sources) { return "https://github.com/TaamimN/niche-game-recommender/blob/"+researchCommit+"/"+sources[key].path; }\n',encoding='utf-8',newline='\n')
    print('Regenerated nine verified datasets.')
if __name__=='__main__': main()
