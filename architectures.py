"""Matched 96 px grouped comparisons. Use this entry point for reloads too."""
import json
from pathlib import Path
import sys
import torch
from torch import nn
import torchvision
import phase2
from grouped import DATA, INFO
from prepare import sha

MODELS = {'P4-02':'convnext_tiny','P4-04':'efficientnet_b0','P4-05':'resnet50'}


def build(c, pretrained=False):
    arch = c['arch']
    if arch not in MODELS.values():
        raise ValueError(arch)
    weights = c['weights'] if pretrained else None
    net = torchvision.models.get_model(arch,weights=weights)
    if arch=='resnet50':
        net.fc = nn.Linear(net.fc.in_features,101)
    else:
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features,101)
    return net


def configs():
    return {key:dict(phase2.RECIPES['P2-06'],arch=arch,weights='IMAGENET1K_V1',
                     architecture_sha=sha(Path(__file__))) for key,arch in MODELS.items()}


def check():
    # No optimization or weight downloads. Check the installed weight enum and
    # exact preprocessing/forward/reload path on a fixed training batch.
    phase2.TABLE = DATA
    meta = json.loads(INFO.read_text())
    assert sha(DATA)==meta['manifest_sha']
    x,_,_ = phase2.dataset(meta,'train','cpu')
    sample = x[:2].clone()
    del x
    rows = []
    for key,recipe in configs().items():
        if phase2.STOP.exists():
            return
        c = {**phase2.RECIPES['P2-00'],**recipe}
        torch.manual_seed(42)
        weight = torchvision.models.get_model_weights(c['arch'])[c['weights']]
        model = build(c)
        with torch.no_grad():
            scores = phase2.fixed_scores(model,sample,c,meta)
            assert scores.shape==(2,101) and torch.isfinite(scores).all()
            other = build(c)
            other.load_state_dict(model.state_dict())
            torch.testing.assert_close(phase2.fixed_scores(other,sample,c,meta),scores)
        rows.append(dict(recipe=key,arch=c['arch'],planned_weights=str(weight),
                         parameters=sum(p.numel() for p in model.parameters()),
                         random_cpu_replay=True,torchvision=torchvision.__version__))
        del model,other
    Path('reports/P4-readiness.json').write_text(json.dumps(rows,indent=2))
    print(rows)


if __name__=='__main__':
    if sys.argv[1:]==['check']:
        check()
    else:
        if sys.argv[1] not in ('smoke','train','verify','validate','infer'):
            raise ValueError('Development runs only')
        phase2.TABLE,phase2.META = DATA,INFO
        phase2.RECIPES = configs() | {'P2-00':phase2.RECIPES['P2-00']}
        if sys.argv[sys.argv.index('--recipe')+1] not in MODELS:
            raise ValueError('Unknown candidate')
        phase2.model_for = build
        phase2.main()
