"""Run in data/baselines after stage_baselines.py and copying this file there."""
import json
from pathlib import Path
import sys
from importlib.metadata import version
import torch
from torch import nn

import architectures
import phase2
from prepare import sha

DEIT = Path('data/deit-small.safetensors')
DINO = Path('data/dino')
DEIT_SHA = '1e747b4a8d0df2cfbd3c450e8c97685d867448ab0c2ddbfb34b6885f5cb23e5b'
DINO_SHA = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'


class DinoClassifier(nn.Module):
    def __init__(self, c, pretrained):
        super().__init__()
        from transformers import Dinov2Model, Dinov2Config
        if pretrained:
            assert sha(DINO/'model.safetensors') == DINO_SHA
            self.encoder, info = Dinov2Model.from_pretrained(
                DINO, local_files_only=True, output_loading_info=True)
            assert not any(info.values()), info
        else:
            self.encoder = Dinov2Model(Dinov2Config.from_pretrained(DINO, local_files_only=True))
        assert len(self.encoder.encoder.layer)==12
        if c['blocks'] < 12:
            self.encoder.requires_grad_(False)
            if c['blocks']:
                for block in self.encoder.encoder.layer[-c['blocks']:]:
                    block.requires_grad_(True)
                self.encoder.layernorm.requires_grad_(True)
        self.head = nn.Linear(384,101)

    def forward(self, x):
        return self.head(self.encoder(pixel_values=x).last_hidden_state[:,0])

    def groups(self, c):
        return [dict(params=[p for p in self.encoder.parameters() if p.requires_grad]),
                dict(params=self.head.parameters(),lr=c['head_lr'])]


def build(c, pretrained=False):
    if c['arch']=='dinov2_small':
        return DinoClassifier(c, pretrained)
    if c['arch']=='deit_small_patch16':
        from timm.models.vision_transformer import VisionTransformer
        from safetensors.torch import load_file
        net = VisionTransformer(img_size=224,patch_size=16,embed_dim=384,depth=12,
                                num_heads=6,num_classes=101)
        if pretrained:
            assert sha(DEIT)==DEIT_SHA
            state = load_file(DEIT)
            state.update({'head.weight':net.head.weight.detach(),'head.bias':net.head.bias.detach()})
            net.load_state_dict(state)
        return net
    return architectures.build(c,pretrained)


def recipes():
    conv = architectures.configs()['P4-02']
    ctrl = json.loads(Path('control.json').read_text())
    assert phase2.RECIPES['P2-00'] | conv == {k:v for k,v in ctrl.items() if k not in ('code','seed','recipe')}
    base = dict(phase2.RECIPES['P2-06'],batch=128)
    dino = dict(base,arch='dinov2_small',init='dinov2',checkpoint=DINO_SHA,
                lr=1e-5,head_lr=1e-3,config_sha=sha(DINO/'config.json'),transformers=version('transformers'))
    return {
        'B2-DeiT':dict(base,arch='deit_small_patch16',lr=.0001,checkpoint=DEIT_SHA,timm=version('timm')),
        'B2-Frozen':dict(dino,blocks=0),
        'B2-Partial':dict(dino,blocks=2),
        'B2-Full':dict(dino,blocks=12),
        'B3-CE':conv,
        'B3-Focal':dict(conv,loss='focal',gamma=2),
        'B3-Balanced':dict(conv,balanced=True),
        'B3-Contrast':dict(conv,contrast=.10),
    }


if __name__=='__main__':
    if len(sys.argv)<4 or sys.argv[1] not in ('train','verify','validate') or sys.argv[2]!='--recipe':
        raise SystemExit('Development only. Use train, validate or verify --recipe ID --seed N')
    name = sys.argv[3]
    phase2.TABLE = Path('manifests/active.csv.gz')
    phase2.META = Path('manifests/active-224.json')
    phase2.CACHE = Path('data/crops-224.npy')
    meta = json.loads(phase2.META.read_text())
    assert meta['size']==224 and meta['protocol']=='parent-v1-cal12'
    phase2.RECIPES[name] = dict(recipes()[name],resolution=224,runner_sha=sha(Path(__file__)))
    phase2.model_for = build
    phase2.main()
