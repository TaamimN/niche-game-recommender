"""Permanent annotation batch evidence and on-demand rendering. No resampling."""
import csv, hashlib, io, json, re, tempfile, zipfile
from pathlib import Path
from pipeline.pack_annotation_batches import sheet
from pipeline.merge_annotation_batch import read, key, FIELDS

META=('frames_manifest.csv','annotation_template.csv','batch_info.json')
MF=['game_id','session_id','frame_id','timestamp_s','sheet','cell']

def need(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(b,fields=None):
    r=csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''))
    if fields:need(r.fieldnames==fields,'Unexpected manifest columns')
    out=list(r);need(all(None not in x and None not in x.values() for x in out),'Malformed CSV');return out
def csvbytes(rs,fields):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fields);w.writeheader();w.writerows(rs);return s.getvalue().encode('utf-8')
def plan_groups(batches):
    p=batches/'batch_plan.csv'; rr=rows(p.read_bytes());need(bool(rr),'Empty plan')
    groups={}; seen=set()
    for r in rr:
        n=int(r['batch']);need(n>0 and r['archive']==f'batch_{n:03d}.zip','Invalid batch name')
        need(re.fullmatch(r'frame_\d+\.(jpg|jpeg|png|webp)',r['frame_id'],re.I) is not None,'Unsafe frame ID')
        need(int(Path(r['frame_id']).stem.split('_')[-1])==int(r['timestamp_s']),'Frame timestamp mismatch')
        k=key(r);need(k not in seen,'Duplicate plan key');seen.add(k)
        groups.setdefault(n,[]).append({k:r[k] for k in MF})
    for n,rr in groups.items():
        need(len({(r['game_id'],r['session_id']) for r in rr})==1,'Mixed game/session batch')
        for i,r in enumerate(rr):need(r['sheet']==f'sheet_{i//9:03d}.jpg' and int(r['cell'])==i%9+1,'Unexpected sheet layout')
    return groups

def template(rr):
    return csvbytes([dict({k:r[k] for k in FIELDS[:4]},include=1,review_status='unreviewed') for r in rr],FIELDS)
def evidence(batches,n,rr,legacy=True,frames=None):
    archive=batches/f'batch_{n:03d}.zip';frames=frames or batches.parent/'frames'
    if legacy:
        with zipfile.ZipFile(archive) as z:
            need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'Corrupt or duplicate archive entries')
            need(set(z.namelist())==set(META)|{r['sheet'] for r in rr},'Unexpected archive members')
            data={k:z.read(k) for k in META}; sheet_hashes={k:digest(z.read(k)) for k in set(z.namelist())-set(META)}
        archive_hash=sha(archive)
    else:
        data={META[0]:csvbytes(rr,MF),META[1]:template(rr),META[2]:json.dumps(dict(game_id=rr[0]['game_id'],session_id=rr[0]['session_id'],batch=n,frame_count=len(rr))).encode()};sheet_hashes={};archive_hash=None
    need(rows(data[META[0]],MF)==rr,'ZIP manifest differs from plan')
    tr=read(io.StringIO(data[META[1]].decode('utf-8-sig')))
    need([(key(r),int(r['timestamp_s'])) for r in tr]==[(key(r),int(r['timestamp_s'])) for r in rr],'Template differs from plan')
    need(all(r['review_status']=='unreviewed' and r['include']=='1' and not any(r[k] for k in FIELDS[6:]) for r in tr),'Unexpected nonblank template')
    info=json.loads(data[META[2]]);need(info==dict(game_id=rr[0]['game_id'],session_id=rr[0]['session_id'],batch=n,frame_count=len(rr)),'Batch info mismatch')
    hashes={}
    for r in rr:
        p=frames/r['frame_id'];need(p.is_file() and not p.is_symlink(),f'Missing original frame: {p}');hashes[r['frame_id']]=sha(p)
    receipt={'batch':n,'metadata_sha256':{k:digest(v) for k,v in data.items()},'frame_sha256':hashes,'original_archive_sha256':archive_hash,'original_sheet_sha256':sheet_hashes,'plan_sha256':sha(batches/'batch_plan.csv'),'settings_sha256':sha(batches/'settings.json')}
    return data,receipt

def build_evidence(batches,target,legacy=True,frames=None):
    """Create only in a fresh staging directory. Original archive and plan untouched."""
    groups=plan_groups(batches);target.mkdir()
    if legacy:need({p.name for p in batches.glob('batch_*.zip')}=={f'batch_{n:03d}.zip' for n in groups},'ZIP set differs from plan')
    for n,rr in groups.items():
        data,receipt=evidence(batches,n,rr,legacy,frames)
        d=target/f'batch_{n:03d}';d.mkdir()
        for k,v in data.items():(d/k).write_bytes(v)
        (d/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return len(groups)

def checked(batches,n):
    groups=plan_groups(batches);need(n in groups,'Unknown batch number')
    rr=groups[n];d=batches/'evidence'/f'batch_{n:03d}';receipt=json.loads((d/'receipt.json').read_text(encoding='utf-8'))
    need(receipt['batch']==n and receipt['plan_sha256']==sha(batches/'batch_plan.csv') and receipt['settings_sha256']==sha(batches/'settings.json'),'Plan/settings changed')
    data={k:(d/k).read_bytes() for k in META};need({k:digest(v) for k,v in data.items()}==receipt['metadata_sha256'],'Batch metadata changed')
    need(rows(data[META[0]],MF)==rr,'Manifest differs from plan')
    tr=read(io.StringIO(data[META[1]].decode('utf-8-sig')));need([(key(r),int(r['timestamp_s'])) for r in tr]==[(key(r),int(r['timestamp_s'])) for r in rr],'Template differs from plan')
    frames=batches.parent/'frames';need(set(receipt['frame_sha256'])=={r['frame_id'] for r in rr},'Frame fingerprint membership changed')
    for name,h in receipt['frame_sha256'].items():need(sha(frames/name)==h,f'Original frame changed: {name}')
    return data,receipt,rr

def template_path(batches,n):
    checked(batches,n);return batches/'evidence'/f'batch_{n:03d}'/'annotation_template.csv'

def render(batches,n,destination):
    data,receipt,rr=checked(batches,n);settings=json.loads((batches/'settings.json').read_text(encoding='utf-8'))
    limit=int(settings['max_mib']*1048576);quality=int(settings['quality']);frames=batches.parent/'frames'
    # Keep membership and cell assignments fixed. Only JPEG quality may be lowered.
    for q in dict.fromkeys([quality]+[x for x in (85,75,65,55,45,35,25,15,5,1) if x<quality]):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for i in range(0,len(rr),9):z.writestr(rr[i]['sheet'],sheet([frames/r['frame_id'] for r in rr[i:i+9]],q))
            for k,v in data.items():z.writestr(k,v)
        payload=buf.getvalue()
        if len(payload)<=limit:break
    else:raise ValueError('Fixed batch cannot fit size limit; do not reshuffle; use a larger explicit plan limit in a future plan')
    with zipfile.ZipFile(io.BytesIO(payload)) as z:need(z.testzip() is None and all(z.read(k)==v for k,v in data.items()),'Generated batch validation failed')
    with destination.open('xb') as f:f.write(payload)
    return q

def package(batches,n):
    data,receipt,_=checked(batches,n);dest=batches/f'batch_{n:03d}.zip'
    if dest.exists():
        with zipfile.ZipFile(dest) as z:need(z.testzip() is None and all(z.read(k)==v for k,v in data.items()),'Existing upload ZIP differs from evidence')
        log=batches/f'batch_{n:03d}.render.json'; h=sha(dest)
        need(h==receipt['original_archive_sha256'] or (log.is_file() and json.loads(log.read_text(encoding='utf-8'))['sha256']==h),'Existing ZIP differs from recorded original or render')
        return dest
    with tempfile.TemporaryDirectory(dir=batches,prefix='.render_') as tmp:
        p=Path(tmp)/dest.name;q=render(batches,n,p);need(not dest.exists(),'ZIP appeared during rendering')
        # Preserve original ZIP hash in receipt; separately track regenerated bytes.
        log=batches/f'batch_{n:03d}.render.json'; log.write_text(json.dumps({'sha256':sha(p),'jpeg_quality':q},indent=2),encoding='utf-8');p.rename(dest)
    return dest
