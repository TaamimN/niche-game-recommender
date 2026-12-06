"""Merge a completed ZIP batch annotation into a fresh full CSV, never overwrite existing reviews."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse,csv,io,zipfile
from pathlib import Path
from schema import KEYS,LABELS
from data_io import load_annotations

FIELDS=KEYS+['timestamp_s','include','review_status']+list(LABELS)+['notes']
def read(handle):
    r=csv.DictReader(handle)
    if r.fieldnames!=FIELDS: raise ValueError('Annotation columns/order do not match v2 template.')
    rows=list(r)
    if any(None in row or None in row.values() for row in rows): raise ValueError('Malformed row.')
    return rows

def key(row): return tuple(row[k] for k in KEYS)

def merge(base,updates,batch,output):
    load_annotations([base]);load_annotations([updates])
    with base.open(encoding='utf-8-sig',newline='') as f: original=read(f)
    with updates.open(encoding='utf-8-sig',newline='') as f: new=read(f)
    if batch.suffix.lower()=='.csv':
        with batch.open(encoding='utf-8-sig',newline='') as f: template=read(f)
    else:
        with zipfile.ZipFile(batch) as z:
            template=read(io.StringIO(z.read('annotation_template.csv').decode('utf-8')))
    expected={key(r):r for r in template}; incoming={key(r):r for r in new}; old={key(r):r for r in original}
    if len(expected)!=len(template) or set(incoming)!=set(expected):raise ValueError('Returned CSV must contain exactly the frame IDs from this batch.')
    for k,r in incoming.items():
        if k not in old or int(r['timestamp_s'])!=int(old[k]['timestamp_s']) or int(r['timestamp_s'])!=int(expected[k]['timestamp_s']):raise ValueError(f'Unknown key or timestamp mismatch: {k}')
        if old[k]['review_status']!='unreviewed':raise ValueError(f'Refusing to overwrite existing annotation: {k}')
        if r['review_status']=='unreviewed':raise ValueError(f'Unfinished annotation: {k}')
        if r['include']=='0' and any(r[l] for l in LABELS):raise ValueError(f'Excluded row has feature labels: {k}')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(incoming.get(key(r),r) for r in original)
    print(f'Merged {len(new)} annotations into {len(original)} rows: {output}. Original unchanged.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','updates','batch','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();merge(a.base,a.updates,a.batch,a.output)
