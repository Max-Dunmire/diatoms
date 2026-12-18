import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from paired import align
from rejection_review import examples
from learning_curve import DATA, NESTED, LEVELS, paths, subset
from prepare import sha
import phase2


class DevelopmentChecks(unittest.TestCase):
    def test_alignment(self):
        d = pd.DataFrame(dict(annotation_id=[1,2]))
        f = dict(specimen=np.array([2,1]),truth=np.array([0,1]))
        np.testing.assert_array_equal(align(f,d,[1,0]),[1,0])
        with self.assertRaises(ValueError):
            align(f,d,[0,1])

    def test_examples(self):
        d = pd.DataFrame(dict(annotation_id=range(9),entropy=np.arange(9)[::-1]))
        self.assertEqual(examples(d).annotation_id.tolist(),[6,4,2])

    def test_nested(self):
        d = pd.read_csv(DATA)
        nested = pd.read_csv(NESTED)
        for pct in LEVELS[:-1]:
            table, info = paths(pct)
            meta = json.loads(info.read_text())
            self.assertEqual(sha(table),meta['manifest_sha'])
            s = pd.read_csv(table)
            pd.testing.assert_frame_equal(s,subset(d,nested,pct)[s.columns])
            held = d.split!='train'
            pd.testing.assert_frame_equal(s[held],d.loc[held,s.columns])
            self.assertEqual(s.query("split=='train'").species.value_counts().loc[
                meta['labels']].tolist(),meta['counts'])
        with patch.object(phase2,'TABLE',paths('10')[0]):
            m = json.loads(paths('10')[1].read_text())
            x,y,_ = phase2.dataset(m,'train','cpu')
            self.assertEqual(len(y),4137)
            self.assertAlmostEqual(float(x.double().mean()/255),m['mean'],places=10)
            self.assertAlmostEqual(float(x.double().std()/255),m['std'],places=10)
        nested.loc[0,'100'] = 0
        with self.assertRaises(AssertionError):
            subset(d,nested,'10')

    def test_hierarchy(self):
        from hierarchy import mapping, marginal
        data = pd.DataFrame(dict(species=['A a','A b','B c'],genus=['A','A','B'],
                                 type=['1','1','2']))
        table = mapping(data,data,pd.Index(data.species))
        p = np.array([[.3,.3,.4],[.3,.3,.4]])
        result = marginal(p,np.array([0,2]),table.genus)
        self.assertEqual((result['recovered'],result['lost']),(1,1))
        with self.assertRaises(ValueError):
            mapping(data,data.assign(genus='C'),pd.Index(data.species))
