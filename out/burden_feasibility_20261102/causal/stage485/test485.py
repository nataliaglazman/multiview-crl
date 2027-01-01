import unittest

import numpy as np
import score485 as s
import design485 as d


class Checks(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(485)

    def test_separation(self):
        r=self.rng
        z=r.normal(size=(2,90,24))
        z[1,:,:12]=z[0,:,:12]
        q=np.eye(24)[:,12:]
        h=np.arange(90)>52
        y=np.hstack([z[0,:,:1],z[0,:,:1]])
        z[:,:,12:]=r.normal(size=(2,90,12))
        z[:,:,1:12]=z[0,:,1:12]
        # Use a rotation to avoid constant residual coordinates.
        rot=np.linalg.qr(r.normal(size=(24,24)))[0]
        x=z@rot
        qs=(rot.T@q,)*2
        clean=d.project(x,qs)
        np.testing.assert_allclose(clean,z[:,:,:12]@rot[:12],atol=1e-12)
        np.testing.assert_allclose(s.direct(clean)["correlation"],1)
        self.assertGreater(s.direct(clean)["correlation"][0],s.direct(x)["correlation"][0])
        np.testing.assert_allclose(s.direct(x)["correlation"][0],
                                   np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(*x.transpose(0,2,1))]))
        for target,value in [(0,0.),(15,1.)]:
            for v in (0,1):
                z[v,:,target]=y[:,0]
                for f in (h,~h):
                    t=y[f,0]-y[f,0].mean()
                    z[v,f]-=np.outer(t,t@z[v,f]/(t@t))
                    z[v,f,target]=t
            g=s.geometry(z@rot,y,h,np.ones(1))[0]
            self.assertAlmostEqual(s.signal_fraction(g,qs),value)

    def test_controls(self):
        x=self.rng.normal(size=(2,50,40))*np.arange(1,41)
        q=np.linalg.qr(self.rng.normal(size=(40,6)))[0]
        for tag,j,qs in d.controls(q,d.axes(x),x,5):
            if tag=="matched":
                self.assertAlmostEqual(((x@q)**2).sum(),((x@qs[0])**2).sum(),places=7)

    def test_volunteers(self):
        d0={"scanner":np.tile(np.arange(20)[None,:,None,None],(2,1,15,1)),
            "motion":np.arange(147)[None,:,None,None]}
        reps=np.arange(0,18,2)
        coverage={k:0 for k in ("scanner","motion","repeat")}
        for scan,mot,t in d.split_volunteers(d0,reps):
            for arr,kind in [(scan,"scanner"),(mot,"motion")]:
                np.testing.assert_equal(arr[0,:,0,0],np.flatnonzero(~t[kind]))
            np.testing.assert_equal(t["repeat"],t["scanner"][reps])
            for k in t:
                coverage[k]+=t[k].astype(int)
        for x in coverage.values():
            np.testing.assert_equal(x,1)

    def test_shift(self):
        x=self.rng.normal(size=(2,55,40))
        delta=self.rng.normal(size=(2,18,15,40))
        q=np.linalg.qr(self.rng.normal(size=(40,5)))[0]
        t=np.eye(40)-q@q.T
        expected=np.mean([np.square(a@t).sum(2).mean(1)/(2*(b@t).var(0).sum()) for a,b in zip(delta,x)],0)
        np.testing.assert_allclose(expected,d.shift(delta,x,(q,q)))
        with self.assertRaisesRegex(ValueError,'dependent directions'):
            d.fixed(delta,delta[:1],x)
        arms=d.fixed(delta,self.rng.normal(size=(1,50,1,40)),x)
        self.assertEqual(arms["joint8"][0].shape[1],11)

    def test_data(self):
        h,y,w,f,_,rows=d.N.D.people()
        self.assertEqual(y.shape,(982,506))
        ds,sel=d.differences([self.rng.normal(size=(n,2)) for n in [601,165]],rows)
        self.assertEqual(ds["repeat"].shape,(2,9,15,2))
        self.assertEqual(ds["scanner"].shape,(2,20,15,2))
        self.assertEqual(ds["motion"].shape,(1,147,1,2))
        self.assertEqual(len(sel),len(set(sel)))
        self.assertEqual([h[k].sum() for k,_ in f],[230,211,216,214,217])


if __name__=="__main__":
    unittest.main()
