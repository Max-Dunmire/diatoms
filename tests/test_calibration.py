import unittest
from calibration import *

class Check(unittest.TestCase):
    def test_temperature(self):
        x=np.array([[8,0]]*4)
        y=np.array([0,0,0,1])
        t=temperature(x,y)
        m=calibration(x,y,t)
        self.assertAlmostEqual(t,8/np.log(3))
        self.assertAlmostEqual(m['ece'],0)
        self.assertAlmostEqual(m['brier'],.375)
        self.assertLess(m['nll'],calibration(x,y,1)['nll'])
    def test_unknown(self):
        for score,auc in [([0,0],.5),([1,2],1),([-1,-1],0)]:
            m=curves([0,0],score,[True,False])
            self.assertAlmostEqual(m['auroc'],auc)
            self.assertEqual(m['risk'][0],.5)
            self.assertTrue(np.isnan(m['risk'][-1]))
            self.assertEqual(m['unknown_accept'][-1],0)
