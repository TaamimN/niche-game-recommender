"""One frozen CLIP encoder and one set of text embeddings per run."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

from schema import LABELS

class Encoder:
    def __init__(self,name):
        import torch
        from transformers import CLIPModel,CLIPProcessor
        from PIL import Image
        self.torch=torch
        self.processor=CLIPProcessor.from_pretrained(name)
        self.model=CLIPModel.from_pretrained(name).eval().to('cpu')
        self.prompts=[p for _,pos,neg in LABELS.values() for p in (pos,neg)]
        # Full forward is compatible with the interface already used by v1.
        inputs=self.processor(text=self.prompts,images=Image.new('RGB',(224,224)),return_tensors='pt',padding=True)
        with torch.inference_mode():
            self.text=self.model(**inputs).text_embeds.float().cpu().numpy()

    def images(self,images):
        # Use one dummy text; text encoder cost no longer grows with label count.
        inputs=self.processor(text=['gameplay screenshot'],images=images,return_tensors='pt',padding=True)
        with self.torch.inference_mode():
            return self.model(**inputs).image_embeds.float().cpu().numpy()

    def margins(self,x):
        sim=x@self.text.T
        return sim[:,0::2]-sim[:,1::2]
