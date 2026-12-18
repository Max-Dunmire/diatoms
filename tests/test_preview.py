import io
import unittest
import numpy as np
from PIL import Image
from assistant import decode
from frozen import fit

def example(mode='L',size=(56,18),fmt='PNG'):
    buf=io.BytesIO()
    Image.new(mode,size,150 if mode=='L' else (150,150,150)).save(buf,fmt)
    return buf.getvalue()

class InputChecks(unittest.TestCase):
    def test_valid(self):
        for mode in ('L','RGB'):
            for fmt in ('PNG','JPEG'):
                x=decode(example(mode,fmt=fmt))
                self.assertEqual(x.shape,(1,1,96,96))
                self.assertTrue((x==150).all())
    def test_invalid(self):
        for blob in [b'garbage',example(size=(1,2)),example(fmt='GIF'),example()[:24]]:
            with self.assertRaises(ValueError):
                decode(blob)
    def test_patch(self):
        for h,w in [(1,400),(400,1),(200,200)]:
            x,m=fit(np.ones((h,w),dtype=np.uint8))
            self.assertEqual(x.shape,(224,224))
            self.assertTrue(m.any())
            self.assertEqual(m.all(),h==w)
