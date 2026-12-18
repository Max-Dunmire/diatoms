"""Offline review model. All paths relative to a versioned, local bundle."""
from pathlib import Path
import hashlib
import json
import io
import zipfile
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import get_model
from transformers import AutoModel


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def decode(blob):
    if len(blob)>32*1024**2:
        raise ValueError('Maximum file size is 32 MiB.')
    try:
        with Image.open(io.BytesIO(blob)) as im:
            if im.format not in ('JPEG','PNG') or im.mode not in ('RGB','L'):
                raise ValueError('Use a grayscale or RGB JPEG or PNG.')
            if min(im.size)<8 or max(im.size)>8192 or im.width*im.height>16_000_000 or getattr(im,'n_frames',1)!=1:
                raise ValueError('Use a single image between 8 and 8192 pixels per side, up to 16 megapixels.')
            im.verify()
        image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError('Cannot read this image.')
        return image
    except (OSError,SyntaxError,cv2.error,Image.DecompressionBombError) as exc:
        raise ValueError('Cannot read this image.') from exc


def tensor(gray,size):
    h,w=gray.shape
    a,b=[max(1,round(n*(size/max(h,w)))) for n in (h,w)]
    y,x=(size-a)//2,(size-b)//2
    padded=np.full((size,size),round(gray.mean()),dtype=np.uint8)
    padded[y:y+a,x:x+b]=cv2.resize(gray,(b,a),interpolation=cv2.INTER_AREA)
    z=torch.from_numpy(padded)[None,None].float()/255
    return (z-z.new_tensor([.485,.456,.406])[:,None,None])/z.new_tensor([.229,.224,.225])[:,None,None]


class ReviewModel:
    def __init__(self,root):
        self.root=Path(root)
        for file,expected in json.loads((self.root/'SHA256').read_text()).items():
            if digest(self.root/file)!=expected:raise ValueError('Bundle integrity check failed for '+file)
        info=json.loads((self.root/'model.json').read_text())
        self.info=info
        self._references=None
        self.labels=info['labels']
        self.links=info['links']
        self.taxonomy=info['taxonomy']
        self.temps=info['temperatures']
        weights=torch.load(self.root/'models.pt',map_location='cpu',weights_only=True)
        self.arch=info.get('arch','resnet18')
        self.cnn=get_model(self.arch,weights=None,num_classes=len(self.labels)).eval()
        self.cnn.load_state_dict(weights['cnn'])
        self.backbone=AutoModel.from_pretrained(self.root/'encoder',local_files_only=True,use_safetensors=True).eval()
        self.heads=[]
        for row in weights['heads']:
            head=nn.Sequential(nn.Linear(384,256),nn.GELU(),nn.Linear(256,len(self.labels))).eval()
            head.load_state_dict(row['model'])
            self.heads.append((head,row['mean'],row['std']))
        with np.load(self.root/'bank.npz') as bank:
            self.ids,self.classes=bank['ids'],bank['classes']
            self.features=torch.from_numpy(bank['features'])

    @torch.inference_mode()
    def predict(self,blob):
        im=decode(blob)
        z=self.backbone(pixel_values=tensor(im,224)).last_hidden_state[:,0]
        dino=torch.stack([net((z-mu)/std.clamp_min(1e-6)) for net,mu,std in self.heads]).mean(0)
        res=self.cnn(tensor(im,96))
        a,b,t=self.temps
        logits=((res/a+dino/b)*.5)[0]
        if not torch.isfinite(logits).all():
            raise ValueError('Unable to score this image.')
        ranks=logits.argsort(descending=True,stable=True)[:5].tolist()
        similarity=(self.features@nn.functional.normalize(z,dim=1)[0]).numpy()
        choices=[]
        for j in ranks:
            label=self.labels[j]
            ids=np.flatnonzero(self.classes==j)
            ref=int(self.ids[ids[similarity[ids].argmax()]])
            choices.append(dict(label=label,reference=ref,guide=self.links.get(label),**self.taxonomy[label]))
        return choices,logits.numpy()

    def references(self,choices):
        # Keep the central directory for all 41k training crops across queries.
        if self._references is None:
            self._references=zipfile.ZipFile(self.root/'references.zip')
        return [self._references.read(str(c['reference'])+'.png') for c in choices]

    def close(self):
        if self._references is not None:
            self._references.close()
            self._references=None
