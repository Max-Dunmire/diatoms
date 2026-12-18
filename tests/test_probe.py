import unittest
import torch
from probe import make_head
from verify_probe import replay


class Probe(unittest.TestCase):
    def test_replay(self):
        for kind in ['linear','mlp']:
            net = make_head(kind,3)
            x = torch.randn(7,384)
            ck = dict(cfg=dict(head=kind),mean=torch.ones(384),std=torch.full((384,),2.),
                      best=dict(scores=net((x-1)/2).detach(),model=net.state_dict()))
            replay(ck,x)
            ck['best']['scores'][2,1] += .1
            with self.assertRaises(AssertionError):
                replay(ck,x)
