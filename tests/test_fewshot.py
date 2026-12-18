import unittest
import numpy as np
from fewshot import eligible, sample, similarities


class Episodes(unittest.TestCase):
    def test_disjoint(self):
        a = eligible()
        s,q = sample(a,np.random.default_rng(42))
        self.assertEqual(len(set(s.flatten())),100)
        self.assertFalse(set(a.parent[s.flatten()]) & set(a.parent[q]))
        self.assertEqual(a.species[q].nunique(),10)
        self.assertTrue((a.reserve=='development').all())
        self.assertTrue((a.species.to_numpy()[s]==a.species.to_numpy()[q,None]).all())

    def test_rank(self):
        x = np.eye(3)
        scores = similarities(x,np.repeat(x[:,None],5,axis=1))
        for m in scores.values():
            np.testing.assert_allclose(m,x)
