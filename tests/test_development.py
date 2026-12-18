import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import numpy as np
import pandas as pd
from morphology_screen import perturb
from probe import features
from evaluate_grouped import load

class Development(unittest.TestCase):
    def test_transform(self):
        x=np.zeros((3,96,96),dtype='uint8')
        x[:,1,10]=255
        variants=dict(perturb(x))
        self.assertEqual(len(variants),9)
        np.testing.assert_array_equal(variants['90'][:,85,1],255)
        np.testing.assert_array_equal(x,variants['original'])
        self.assertTrue(all(arr.shape==x.shape and arr.dtype==x.dtype for arr in variants.values()))

    def test_align_by_id(self):
        frame=pd.DataFrame(dict(annotation_id=[2,1],species=['a','b']))
        nested=pd.DataFrame({'annotation_id':[1,2],'species':['b','a'],'10':[0,1]})
        with patch('probe.read',return_value=(frame,None,np.array([1,2]),None)),patch('probe.pd.read_csv',return_value=nested):
            train,_,data,_=features(None,10)
            np.testing.assert_array_equal(data,[1])
            self.assertEqual(train.species.tolist(),['a'])

    def test_misordered_validation(self):
        frame=pd.DataFrame(dict(annotation_id=[2,1],image_id=[7,8]))
        with tempfile.TemporaryDirectory() as path:
            np.savez(Path(path)/'validation.npz',specimen=[1,2],truth=[0,1],source=[7,8],logits=np.zeros((2,2)))
            with self.assertRaises(AssertionError):load(Path(path),frame,[0,1])
