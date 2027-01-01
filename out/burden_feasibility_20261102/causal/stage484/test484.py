import unittest
import numpy as np
import analysis484 as a


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_entropy(self):
        self.assertAlmostEqual(a.spectrum(np.ones((12,4))*np.arange(12)[:,None])["bits"],0.)
        self.assertAlmostEqual(a.spectrum(np.vstack([np.eye(8),-np.eye(8)]))["bits"],3.)
        g = self.rng.normal(size=(6000,4))
        self.assertLess(abs(a.continuous(g)-2*np.log2(2*np.pi*np.e)),.18)
        self.assertAlmostEqual(a.continuous(g*2)-a.continuous(g),4.)
        q = np.arange(32)[:,None] >> np.arange(5) & 1
        self.assertAlmostEqual(a.signs(q,np.arange(5)[None,:]),5.)

    def test_invariance(self):
        z = self.rng.normal(size=(120,20))
        val = a.spectrum(a.scaled(z))["bits"]
        self.assertAlmostEqual(val,a.spectrum(a.scaled(z*np.arange(1,21)+3))["bits"])
        lam = np.linalg.eigvalsh(np.corrcoef(z.T))/20
        self.assertAlmostEqual(val,-np.sum(lam*np.log2(lam)))

    def test_distance(self):
        x,ref = self.rng.normal(size=(120,12)), self.rng.normal(size=(80,12))
        q = np.arange(120).reshape(20,6)
        dt = a.shifts(x,ref,q,[q[:,0]])
        xx = x/ref.std(0)
        rr = ref/ref.std(0)
        denom = np.mean((rr[:,None]-rr[None,:])**2)
        other = np.mean([np.mean((xx[q[:,i]]-xx[q[:,j]])**2,axis=1)
                         for i in range(6) for j in range(i+1,6)],0)/denom
        np.testing.assert_allclose(dt["standard"],other)
        self.assertAlmostEqual(a.paired(np.stack([other,2*other]))["ratio"][2],2.)

    def test_read(self):
        x = self.rng.normal(size=(120,1,40))
        y = x+np.eye(4,40)*10
        np.testing.assert_equal(a.decode(y),np.ones(120))
        np.testing.assert_equal(a.decode(np.repeat(x,4,axis=1)),np.full(120,.25))
        self.assertGreater(a.brightness(y[:,0],x[:,0,2]),.99)

    def test_design(self):
        p,at,rows = a.scans.scans()
        self.assertEqual(len(at[p["held"]]),272)
        for v in a.VIEWS:
            g=a.grouping(rows,v)
            self.assertEqual(g["scanner"][0].shape,(20,6))
            self.assertEqual(g["repeat"][0].shape,(9,6))
            self.assertEqual(g["scanner"][2].shape,(20,4))


if __name__=="__main__":
    unittest.main()
