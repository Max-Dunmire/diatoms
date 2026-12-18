"""Local, uncalibrated evaluation preview for exported Phase 2 models."""
import argparse
import io
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from phase2 import predict, load_best
from prepare import resize

def decode(blob):
    if len(blob)>32*1024**2:
        raise ValueError('File exceeds 32 MiB')
    try:
        with Image.open(io.BytesIO(blob)) as im:
            if im.format not in ('JPEG','PNG') or im.mode not in ('RGB','L'):
                raise ValueError('Expected RGB or grayscale JPEG or PNG')
            if min(im.size)<8 or max(im.size)>8192 or im.width*im.height>16000000:
                raise ValueError('Unsupported crop dimensions')
            if getattr(im,'n_frames',1)!=1:
                raise ValueError('Single image required')
            im.verify()
        gray=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('Cannot decode crop')
    except (OSError, SyntaxError, cv2.error, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid image') from exc
    return torch.from_numpy(resize(gray))[None,None]

def shortlist(model,best,blob):
    # Same logits as validation. Do not interpret the uncalibrated softmax as confidence.
    logits=predict(model,decode(blob),best['config'],best['meta'])[0]
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite model output')
    labels=best['meta']['labels']
    return dict(candidates=[labels[i] for i in logits.argsort(descending=True,stable=True)[:5]],
                review=True,warning='Research preview. External validation and calibration pending. Scale unknown.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('image',type=Path)
    args=parser.parse_args()
    print(json.dumps(shortlist(*load_best(args.run,'cpu'),args.image.read_bytes()),indent=2))
