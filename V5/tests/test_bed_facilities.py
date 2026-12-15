"""Synthetic ground truth and negative controls for the track slab classes."""
import unittest
import json
import numpy as np
from src.bed_facilities import detect_bed

def scene(mode="both", scale=1., seed=4, tilt=.021, grade=.008, spacing=.6):
    # Ground truth for visible points only. The bearers run across the full
    # centre or stand in pairs. Fasteners and outboard features remain unlabelled.
    rng=np.random.default_rng(seed)
    s,x=np.meshgrid(np.arange(.005,1.8,.01), np.arange(-1.45,1.45,.012))
    s,x=s.ravel(),x.ravel()
    d=.28+grade*(s-.9)
    shoulder=(abs(x)>.425)&(abs(x)<1.0)
    active=abs((s%spacing)-.5*spacing)<.12
    if mode=="continuous":
        raised=active&(abs(x)<1.0)
    elif mode=="both":
        raised=active&shoulder
    elif mode=="one":
        raised=active&shoulder&(x>0)
    elif mode=="strip":
        raised=shoulder
    elif mode=="bolts":
        raised=active&(abs(abs(x)-.56)<.02)
    else:
        raised=np.zeros(len(s),bool)
    d[raised]-=.048
    d[abs(x)>1.17]+=.06
    truth=np.where(raised,1,np.where(abs(x)<=1.17,2,0))
    fastener=(abs(abs(x)-.58)<.04)&(abs(s%spacing-.5*spacing)<.065)
    d[fastener]=.176
    truth[fastener]=0
    d+=rng.normal(scale=.001,size=d.size)
    u=(x-.18)*scale
    h=(-2.24+x*tilt-d)*scale
    p=dict(s=s*scale,u=u,h=h)
    profile=dict(rail_heads_uh=[[(x-.18)*scale, (-2.24+x*tilt)*scale] for x in (-.75,.75)])
    return p,profile,truth


class BedFacilitiesTests(unittest.TestCase):
    def detect(self, p, info, scale=1., excluded=None):
        mask = np.zeros(len(p["s"]), bool)
        blocked = mask if excluded is None else excluded
        sleeper, bed, stats = detect_bed(p, 5*scale, info, blocked, mask)
        self.assertEqual(sleeper.dtype, np.bool_)
        self.assertEqual(bed.dtype, np.bool_)
        self.assertEqual(sleeper.shape, mask.shape)
        self.assertFalse(np.any(sleeper & bed))
        self.assertFalse(np.any((sleeper | bed) & blocked))
        self.assertTrue(stats["sleeper_note"] and stats["bed_note"])
        json.dumps(stats, allow_nan=False)
        return sleeper, bed, stats

    def test_paired_only_and_continuous_sleeper(self):
        for mode, n in (("both",0), ("continuous",3)):
            with self.subTest(mode=mode):
                p, info, truth = scene(mode)
                for v in p.values():
                    v.flags.writeable = False
                a,b,d = self.detect(p, info)
                self.assertEqual(d["sleeper_bands"], 3)
                self.assertEqual(d["sleeper_cross_bands"], n)
                for k,selected in enumerate((a,b), 1):
                    self.assertFalse(np.any(selected & (truth!=k)))
                    self.assertGreater(selected.sum(), .95 * (truth==k).sum())

    def test_no_invented_sleepers_on_flat_floor_single_side_bolts_or_ridges(self):
        for mode in ("none","one","bolts","strip"):
            with self.subTest(mode=mode):
                p, info, truth = scene(mode)
                a,b,_ = self.detect(p,info)
                self.assertFalse(a.any())
                self.assertGreater(b.sum(), .94*(truth==2).sum())
                self.assertFalse(np.any(b&(truth!=2)))

    def test_graded_canted_changed_spacing_and_shuffled_rows(self):
        p,info,truth = scene("continuous", tilt=.064, grade=-.018, spacing=.67)
        a,b,_ = self.detect(p,info)
        self.assertGreater(a.sum(), .90*(truth==1).sum())
        self.assertGreater(b.sum(), .95*(truth==2).sum())
        self.assertFalse(np.any((a&(truth!=1)) | (b&(truth!=2))))
        order = np.random.default_rng(39).permutation(len(truth))
        p2 = {k:v[order] for k,v in p.items()}
        c,d,_ = self.detect(p2,info)
        np.testing.assert_array_equal(c,a[order])
        np.testing.assert_array_equal(d,b[order])

    def test_scale_invariance_and_exclusion_of_already_assigned_rails_or_lining(self):
        p,info,truth = scene()
        a,b,_ = self.detect(p,info)
        q,info2,_ = scene(scale=1000.)
        c,d,_ = self.detect(q,info2,scale=1000.)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        rails = np.arange(len(truth))%9==0
        lining = np.arange(len(truth))%13==0
        c,d,_ = detect_bed(p,5,info,rails,lining)
        self.assertFalse(np.any((c|d)&(rails|lining)))
        self.assertTrue(np.any(c) and np.any(d))

    def test_without_reliable_rail_pair_or_widespread_slab_return_empty_masks(self):
        p,info,_ = scene()
        for bad in ({},{"rail_heads_uh":[[0.,-2.],[.2,-2.]]},
                    {"rail_heads_uh":[[0.,-2.],[1.5,-2.5]]}):
            a,b,_ = self.detect(p,bad)
            self.assertFalse(a.any() or b.any())
        for mask in (p["u"]>.6, p["u"]>5., p["s"]<.04, p["u"]<-.9):
            a,b,_ = self.detect({k:v[mask] for k,v in p.items()},info)
            self.assertFalse(a.any() or b.any())

    def test_cancel_and_invalid_geometry(self):
        p,info,_ = scene()
        m = np.zeros(len(p["s"]),bool)
        for stop in ([True],[False,True],[False,False,True]):
            with self.assertRaises(InterruptedError):
                detect_bed(p,5,info,m,m,iter(stop).__next__)
        with self.assertRaises(ValueError):
            detect_bed(p,5,info,m[1:],m)
        p["h"][10] = np.nan
        with self.assertRaises(ValueError):
            detect_bed(p,5,info,m,m)


if __name__ == "__main__":
    unittest.main()
