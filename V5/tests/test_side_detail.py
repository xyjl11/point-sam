import unittest

import numpy as np

from src.projection import BACKGROUND, raster_ppm
from src.side_detail import render_detail_ppm, side_fit_bounds, wall_bounds, wall_mask


class WallDetailTest(unittest.TestCase):
    def test_orientation_and_fitted_width(self):
        p={"u":np.array([-3.,-1.25,-.01,0.,.01,1.25,3.]),
           "h":np.ones(7)}
        np.testing.assert_array_equal(np.flatnonzero(wall_mask(p,"left",section_width=5.)),[5,6])
        np.testing.assert_array_equal(np.flatnonzero(wall_mask(p,"right",section_width=5.)),[0,1])
        np.testing.assert_array_equal(np.flatnonzero(wall_mask(p,"left")),[4,5,6])
        np.testing.assert_array_equal(np.flatnonzero(wall_mask(p,"right")),[0,1,2])
        self.assertIsNone(wall_mask(p,"section"))
        self.assertIsNone(wall_bounds("overview"))

    def test_custom_double_constraint_unchanged_under_zoom(self):
        p={"u":np.array([-2.,-2.2,-2.1,-2.1,2.1]),"h":np.array([.50,.60,.55,2.,.55])}
        forward=(-2.2,-2.,.50,.60)
        reverse=(-2.,-2.2,.60,.50)
        self.assertEqual(wall_bounds("custom",reverse),forward)
        np.testing.assert_array_equal(wall_mask(p,"custom",reverse),[1,1,1,0,0])
        self.assertFalse(wall_mask(p,"custom",None).any())
        self.assertTrue(np.isfinite(side_fit_bounds(p,(1,2),wall=wall_bounds("custom",None))).all())
        with self.assertRaises(ValueError):wall_bounds("custom",(1,2,np.nan,1))

    def test_fit_keeps_window_on_current_section_and_user_band(self):
        p={"h":np.array([-.4,.2,40.,np.nan])}
        full=side_fit_bounds(p,(0,.4))
        band=side_fit_bounds(p,(0,.4),mask=np.array([True,True,False,False]))
        manual=side_fit_bounds(p,(0,.4),wall=(-2.,-1.,-.8,.4))
        self.assertGreater(full[3],40)
        self.assertLess(band[3],1)
        self.assertEqual(band[:2],manual[:2])
        self.assertLess(manual[2],-.8);self.assertGreater(manual[3],.4)
        np.testing.assert_allclose(side_fit_bounds(p,(0,.4),mask=np.full(4,False)),full)
        with self.assertRaises(ValueError):side_fit_bounds(p,(1,0))

    def test_small_feature_survives_large_source_and_wall_overlap(self):
        n=780_001
        p={"u":np.full(n,2.),"s":np.full(n,-10.),"h":np.zeros(n)}
        # Odd row would be discarded by the old one-in-two overview stride.
        p["s"][9999]=.5
        p["h"][9999]=.6
        p["s"][10000]=.2
        p["h"][10000]=.3
        p["u"][10000]=-2.
        m=wall_mask(p,"left",section_width=5.)
        args=(71,61,(0.,1.,0.,1.))
        ppm=render_detail_ppm(p,*args,mask=m)
        expected=raster_ppm(np.array([.5]),np.array([.6]),*args)
        self.assertEqual(ppm,expected)
        rgb=np.frombuffer(ppm.split(b"\n",3)[3],np.uint8).reshape(61,71,3)
        self.assertFalse(np.array_equal(rgb[24,35],BACKGROUND))
        self.assertTrue(np.array_equal(rgb[42,14],BACKGROUND))

    def test_masked_block_render_matches_filtered_reference(self):
        rng=np.random.default_rng(30)
        p={k:rng.normal(size=1_100_003) for k in ("s","h","u")}
        m=wall_mask(p,"custom",(-1.,-.25,-.2,.5))
        bounds=(-.5,.8,-.1,.35)
        self.assertEqual(render_detail_ppm(p,90,45,bounds,m),
                         raster_ppm(p["s"][m],p["h"][m],90,45,bounds))
        with self.assertRaises(ValueError):render_detail_ppm(p,90,45,bounds,m[1:])


if __name__=="__main__":
    unittest.main()
