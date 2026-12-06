import sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import finetune as f
import torch,numpy as np
from PIL import Image
from types import SimpleNamespace
from torch import nn
class Block(nn.Module):
    def forward(self,hidden_states,attention_mask=None): return hidden_states+0.1
class V(nn.Module):
    def __init__(self,tail): super().__init__(); self.tail=tail
    def forward(self,pixel_values,return_dict=True): return SimpleNamespace(pooler_output=self.tail.norm(self.tail.block(pixel_values)[:,0,:]))
def processor(images,return_tensors):
    return {'pixel_values':torch.arange(50*768,dtype=torch.float32).reshape(1,50,768).repeat(len(images),1,1)/1000}
torch.set_num_threads(2)
tail=f.Tail(Block(),nn.LayerNorm(768),nn.Linear(768,512,bias=False)); vision=V(tail)
with tempfile.TemporaryDirectory() as td:
    out=Path(td); p=out/'test.jpg'; Image.new('RGB',(20,30)).save(p)
    paths=[p]*2; hashes=[f.base.sha(p)]*2
    _,ref=f.capture(vision,tail,processor(paths,'pt')['pixel_values'])
    x=f.cache_prefix(vision,tail,processor,paths,hashes,ref,out,{'test':True}); a=np.array(x); del x
    x=f.cache_prefix(vision,tail,processor,paths,hashes,ref,out,{'test':True}); assert np.array_equal(a,x); del x
    (out/'prefix_features.npy').unlink()
    x=f.cache_prefix(vision,tail,processor,paths,hashes,ref,out,{'test':True}); assert np.array_equal(a,x); del x
    try: f.cache_prefix(vision,tail,processor,paths,hashes,-ref,out,{'test':True})
    except ValueError: pass
    else: raise AssertionError('Provenance failure not caught')
print('Cache chunk resume, assembled reuse, provenance rejection passed (mock features).')
