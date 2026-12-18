"""P4-03. Match architecture, optimizer, 96px crops and parent-disjoint splits."""
import sys
from pathlib import Path
import torch
from timm.models.vision_transformer import VisionTransformer
from safetensors.torch import load_file
import phase2
from grouped import DATA, INFO
from prepare import sha

WEIGHTS=Path('data/deit-small.safetensors')
CHECKSUM='1e747b4a8d0df2cfbd3c450e8c97685d867448ab0c2ddbfb34b6885f5cb23e5b'
RECIPES={'P4-03a':'scratch','P4-03b':'imagenet'}

def build(c,pretrained=False):
    net=VisionTransformer(img_size=96,patch_size=16,embed_dim=384,depth=12,
                          num_heads=6,num_classes=101)
    if pretrained and c['init']=='imagenet':
        assert sha(WEIGHTS)==CHECKSUM
        state=load_file(WEIGHTS)
        # Interpolate the original 14 x 14 positions to the 6 x 6 grid.
        pos=state['pos_embed']
        patch=pos[:,1:].transpose(1,2).reshape(1,384,14,14)
        patch=torch.nn.functional.interpolate(patch,size=(6,6),mode='bicubic',
                                               align_corners=False,antialias=True)
        state['pos_embed']=torch.cat([pos[:,:1],patch.flatten(2).transpose(1,2)],dim=1)
        state.update({'head.weight':net.head.weight.detach(),'head.bias':net.head.bias.detach()})
        net.load_state_dict(state)
    return net

if __name__=='__main__':
    if sys.argv[1]=='check':
        outputs=[]
        for flag in (False, True):
            model=build({'init':'imagenet' if flag else 'scratch'},flag).eval()
            with torch.no_grad():
                y=model(torch.zeros(2,3,96,96))
                assert torch.isfinite(y).all() and y.shape==(2,101)
                outputs.append(y)
            print(flag,sum(p.numel() for p in model.parameters()))
        assert not torch.allclose(outputs[0],outputs[1])
    else:
        assert sys.argv[1] in ('train','verify','validate')
        assert sys.argv[sys.argv.index('--recipe')+1] in RECIPES
        phase2.TABLE,phase2.META=DATA,INFO
        for key,init in RECIPES.items():
            phase2.RECIPES[key]=dict(phase2.RECIPES['P2-06'],arch='deit_small_patch16',
                init=init,lr=0.0001,batch=128,trial_sha=sha(Path(__file__)),
                checkpoint=CHECKSUM if init=='imagenet' else None)
        phase2.model_for=build
        phase2.main()
