"""Local walkthrough: one recording, one frozen encoder, one historical classifier bank."""
import argparse, base64, hashlib, io, json, math, os
from pathlib import Path
import cv2
import joblib
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

MODEL='openai/clip-vit-base-patch32'
SHA='f82632cc77e1476931e60c73bd4828c2fb6d4e4983fdfca1d73e76bd4ba9f80e'
SCHEMA='a00b36842d731a310dd81eb9c8ee30b96f260d34bb63578f24fdda4b560fb1bb'

def sample_positions(duration, count, custom):
    if custom:
        times=[float(t.strip()) for t in custom.split(',')]
    else:
        times=[duration*(i+.5)/count for i in range(count)]
    if not 2<=len(times)<=12 or any(not math.isfinite(t) or t<0 or t>=duration for t in times) or len(set(times))!=len(times):
        raise ValueError('Choose 2–12 distinct timestamps within the video duration.')
    return sorted(times)

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=6);p.add_argument('--timestamps',default='');a=p.parse_args()
    if not 2<=a.count<=12: raise ValueError('Choose 2–12 frames.')
    classifier=Path(__file__).with_name('classifier.joblib');arc=json.loads(Path(__file__).with_name('archive.json').read_text())
    if hashlib.sha256(classifier.read_bytes()).hexdigest()!=SHA:raise ValueError('Classifier checksum mismatch.')
    b=joblib.load(classifier)
    if (b['model_name'],b['schema_id'],b['embedding_dim'],b['probe_type'])!=(MODEL,SCHEMA,512,'logistic'):raise ValueError('Classifier schema mismatch.')
    labels=[l for l in b['labels'] if l in b['models']]
    if labels!=arc['labels']:raise ValueError('Archived classifier labels do not match.')
    cap=cv2.VideoCapture(str(a.source));images=[];seen=set();decoded_ids=set()
    try:
        if not cap.isOpened():raise ValueError('Cannot open selected video.')
        fps=cap.get(cv2.CAP_PROP_FPS); count=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or not math.isfinite(count) or fps<=0 or count<=0:raise ValueError('Video duration unavailable; convert video to MP4 or try another recording.')
        duration=count/fps;times=sample_positions(duration,a.count,a.timestamps)
        print(f'Recording duration approximately {duration:.1f} s; requested timestamps: {times}',flush=True)
        for sec in times:
            if not cap.set(cv2.CAP_PROP_POS_MSEC,sec*1000):raise ValueError(f'Cannot seek to {sec:.2f}s')
            ok,frame=cap.read()
            if not ok:raise ValueError(f'Cannot decode frame at {sec:.2f}s')
            pos=cap.get(cv2.CAP_PROP_POS_MSEC)/1000; idx=cap.get(cv2.CAP_PROP_POS_FRAMES)-1
            if math.isfinite(idx) and idx>=0:
                pos=idx/fps
                if idx in decoded_ids:raise ValueError('Two timestamps decoded to the same frame; choose more widely spaced timestamps.')
                decoded_ids.add(idx)
            if not math.isfinite(pos) or pos<0:pos=sec
            im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((1280,1280),Image.Resampling.LANCZOS)
            buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue();digest=hashlib.sha256(raw).hexdigest()
            if digest in seen:raise ValueError('Two frames contain identical pixels; choose different timestamps.')
            seen.add(digest);images.append((sec,pos,raw,digest))
    finally:cap.release()
    print('Loading frozen CLIP once; first run may download model weights.',flush=True)
    processor=CLIPProcessor.from_pretrained(MODEL);model=CLIPModel.from_pretrained(MODEL).eval().to('cpu')
    frames=[]
    for i,(requested,pos,raw,digest) in enumerate(images):
        with Image.open(io.BytesIO(raw)) as im:image=im.convert('RGB')
        inputs=processor(text=['gameplay screenshot'],images=[image],return_tensors='pt',padding=True)
        with torch.inference_mode():x=model(**inputs).image_embeds.float().cpu().numpy()[0]
        if x.shape!=(512,) or not np.isfinite(x).all() or abs(np.linalg.norm(x)-1)>.005:raise ValueError('Unexpected CLIP embedding.')
        predictions=[]
        for label in b['labels']:
            m=b['models'].get(label)
            if m is None:predictions.append(dict(label=label,score=None));continue
            if list(m.classes_)!=[0,1]:raise ValueError('Unexpected classifier class order.')
            w=m.coef_[0].astype(float);bias=float(m.intercept_[0]);logit=float(w@x.astype(float)+bias);score=float(m.predict_proba(x[None,:])[0,1]);check=1/(1+math.exp(-logit))
            if not math.isclose(score,check,abs_tol=1e-6):raise ValueError('Logistic computation mismatch.')
            predictions.append(dict(label=label,score=score,weights=w.tolist(),bias=bias,logit=logit))
        frames.append(dict(version=1,game='Nightreign',timestamp=pos,requested_seconds=requested,encoder=MODEL,model_revision=getattr(model.config,'_commit_hash',None),classifier_sha256=SHA,image_sha256=digest,image='data:image/png;base64,'+base64.b64encode(raw).decode('ascii'),width=image.width,height=image.height,embedding=x.tolist(),labels=predictions))
        print(f'Frame {i+1}/{len(images)}: decoded near {pos:.2f}s; 512 embedding values; {len(labels)} trained scores.',flush=True)
    matrix=np.array([[next(r['score'] for r in f['labels'] if r['label']==l) for l in labels] for f in frames]);mean=matrix.mean(axis=0);center=mean-.5
    if not np.isfinite(matrix).all() or np.any(matrix<0) or np.any(matrix>1):raise ValueError('Invalid scores.')
    result=dict(version=1,game='Nightreign',encoder=MODEL,schema_id=SCHEMA,classifier_sha256=SHA,labels=labels,frames=frames,mean=mean.tolist(),centered=center.tolist(),sampling='explicit timestamps' if a.timestamps else 'equal-duration midpoint sampling')
    a.output.parent.mkdir(parents=True,exist_ok=True);temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(result,allow_nan=False),encoding='utf-8');os.replace(temp,a.output)
    print(f'PASS: {len(frames)} frames, {matrix.shape} score matrix, {len(mean)} game-vector dimensions; private output saved.',flush=True)
if __name__=='__main__':main()
