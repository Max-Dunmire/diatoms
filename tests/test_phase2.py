import unittest
import numpy as np
from prepare import resize
from metrics import metrics


class Checks(unittest.TestCase):
    def test_missing_prediction(self):
        m = metrics([0, 0, 1, 2], [[3,2,1],[2,3,1],[1,3,2],[2,3,1]], [99,100,300])
        np.testing.assert_allclose(m['precision'], [1,1/3,0])
        np.testing.assert_allclose(m['recall'], [.5,1,0])
        self.assertAlmostEqual(m['macro_f1'], (2/3+.5)/3)
        self.assertEqual(m['rare']['recall'], .5)
        self.assertEqual(m['top1'], .5)
        self.assertEqual(m['top3'], 1)

    def test_padding(self):
        x = np.tile(np.arange(96, dtype=np.uint8), (2,1))
        y = resize(x)
        np.testing.assert_array_equal(y[47:49], x)
        self.assertTrue((y[:47] == 48).all())

import tempfile
from pathlib import Path
import torch
import phase2 as p


class Runner(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.c = p.RECIPES['P2-00']
        self.meta = dict(mean=.5,std=.25)

    def test_reload_and_rng(self):
        g = p.seed_all(42)
        model = p.model_for(self.c)
        opt = torch.optim.AdamW(model.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,12)
        scaler = torch.amp.GradScaler('cuda',enabled=False)
        x = torch.randint(256,(3,1,96,96),dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            p.save(folder/'best.pt',dict(model=model.state_dict(),fixed=x,config=self.c,
                                         scores=p.fixed_scores(model,x,self.c,self.meta),meta=self.meta))
            p.load_best(folder,'cpu')
            p.save(folder/'last.pt',p.snapshot(model,opt,sched,scaler,g))
            expected = torch.randperm(100,generator=g),torch.rand(2),np.random.rand(),p.random.random()
            p.restore(torch.load(folder/'last.pt',weights_only=False,map_location='cpu'),
                      model,opt,sched,scaler,g)
            actual = torch.randperm(100,generator=g),torch.rand(2),np.random.rand(),p.random.random()
            for a,b in zip(actual,expected):
                np.testing.assert_equal(np.asarray(a),np.asarray(b))

    def test_recipes(self):
        x = torch.randint(256,(8,1,96,96),dtype=torch.uint8)
        for key,patch in p.RECIPES.items():
            c = self.c | patch
            model = p.model_for(c)
            z = p.transform(x,c,self.meta,True)
            self.assertEqual(z.shape[1],model.conv1.in_channels)
            self.assertEqual(model.fc.out_features,101)
            self.assertEqual(model.conv1.weight.requires_grad,not c['freeze'])
            if key=='P2-02':
                for a,b in zip(z,p.transform(x,c,self.meta)):
                    self.assertTrue(any(torch.equal(a,b.rot90(k,(-2,-1))) for k in range(4)))

    def test_manifest(self):
        meta = p.json.loads(p.META.read_text())
        self.assertEqual(p.sha(p.TABLE),meta['manifest_sha'])
        self.assertEqual(p.sha(p.CACHE),meta['cache_sha'])
        df = p.pd.read_csv(p.TABLE)
        self.assertTrue(df.annotation_id.is_unique and df.cutout_filename.is_unique)
        self.assertTrue((df.species==df.label).all())
        self.assertTrue((df.subset==df.split).all())
        counts = np.array(meta['counts'])
        self.assertEqual([(counts<100).sum(),((counts>=100)&(counts<300)).sum(),(counts>=300).sum()],
                         [33,42,26])
        self.assertEqual(df.groupby('split').size().to_dict(),dict(train=40526,val=13531,test=13537))

    def test_export_corruption(self):
        from bundle import bundle
        import tarfile
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'example'
            (folder/'smoke').mkdir(parents=True)
            (folder/'smoke/smoke.json').write_text('{}')
            bundle(folder,False)
            with tarfile.open(folder.with_suffix('.tar')) as t:
                t.extractall(Path(d)/'received',filter='data')
            dest = Path(d)/'received/example'
            bundle(dest,True)
            (dest/'smoke/smoke.json').write_text('changed')
            with self.assertRaises(AssertionError):
                bundle(dest,True)

    def test_pairing(self):
        from compare import report
        def example(f1):
            return dict(macro_f1=f1,top3=1,rare=dict(recall=0))
        runs = {('P2-04',s):example(.3) for s in (42,43,44)}
        runs.update({('P2-05b',s):example(.31+.01*(s-42)) for s in (42,43,44)})
        self.assertIn('+2.00 ± 1.00 pp',report(runs))
