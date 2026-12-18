import unittest
import numpy as np
from shift import bootstrap
from retrieval import votes
from frozen import source

class Shift(unittest.TestCase):
    def test_group_calibration(self):
        d=source()
        self.assertEqual(d.groupby('parent').grouped.nunique().max(),1)
        self.assertEqual(d.groupby('grouped').size().to_dict(),
            {'train':41352,'val':10755,'calibration':2751,'test':12736})
        self.assertEqual(d[d.grouped=='val'].species.nunique(),101)
    def test_resampling(self):
        r=np.array([[0,1],[0,1],[1,0],[1,0]])
        a,b=bootstrap(np.array([0,0,1,1]),[r,r[:,::-1]],['a','a','b','b'],2,50)
        np.testing.assert_allclose(a,1)
        np.testing.assert_allclose(b[:,0],0)
        np.testing.assert_allclose(b[:,1],1)
    def test_votes(self):
        ids=np.array([[0,1,2,3,4]])
        labels=np.array([2,0,1,1,0])
        self.assertEqual(votes(ids,labels,3,5).argmax(),0)
        self.assertEqual(votes(ids,labels,3,1).argmax(),2)
