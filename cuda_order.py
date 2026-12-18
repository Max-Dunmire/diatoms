"""Isolated P2-00 diagnostic. Reuse the runner with Phase 1 CUDA permutations."""
import phase2
import torch
from pathlib import Path

phase2.RECIPES['P2-00cuda']={'order':'cuda','diagnostic_sha':phase2.sha(Path(__file__))}
seed_cpu=phase2.seed_all
def cuda_seed(seed):
    seed_cpu(seed)
    return torch.Generator(device='cuda').manual_seed(seed)

if __name__=='__main__':
    import sys
    if '--recipe' not in sys.argv or sys.argv[sys.argv.index('--recipe')+1]!='P2-00cuda':
        raise SystemExit('Specify --recipe P2-00cuda')
    if sys.argv[1]=='train':
        phase2.seed_all=cuda_seed
        randperm=torch.randperm
        def permutation(n,**kwargs):
            if 'generator' in kwargs:
                kwargs['device']=kwargs['generator'].device
            return randperm(n,**kwargs)
        torch.randperm=permutation
    phase2.main()
