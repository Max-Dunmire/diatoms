import unittest
import pandas as pd
from partitions import parent, TABLE

class Protocol(unittest.TestCase):
    def test_frozen(self):
        d = pd.read_csv(TABLE)
        g = pd.read_csv('manifests/parent-v1.csv')
        self.assertTrue(g.annotation_id.equals(d.annotation_id))
        self.assertTrue(parent(d.image_filename).equals(g.parent))
        self.assertEqual(g.groupby('parent').grouped.nunique().max(),1)
        self.assertEqual(g.groupby('image_id').grouped.nunique().max(),1)
        self.assertEqual(d[g.grouped=='train'].species.nunique(),101)
        for k,split in [('official',d.split),('parent',g.grouped)]:
            x = pd.read_csv(f'manifests/{k}-nested42.csv')
            self.assertTrue(x.annotation_id.is_unique)
            self.assertEqual(set(x.annotation_id),set(d[split=='train'].annotation_id))
            self.assertTrue((x.iloc[:,2:].diff(axis=1).iloc[:,1:]>=0).all().all())
            self.assertEqual(x[x['1']==1].species.nunique(),101)
            self.assertTrue(x['100'].eq(1).all())
