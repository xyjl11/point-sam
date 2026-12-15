"""Deterministic wall equipment tests independent of the real tunnel scans."""
import json
import unittest

import numpy as np

from src.wall_facilities import detect_wall


def grid(s, u, h):
    return np.array(np.meshgrid(s, u, h, indexing="ij")).reshape(3, -1).T


def fixture(scale=1., mirror=False, returns=True):
    """An isolated box, a rack with two arms, an unbroken cable and a lining."""
    blocks = [grid(np.linspace(.33, .67, 32), [2.35], np.linspace(.12, .55, 40))]
    if returns:
        blocks.append(grid([.33, .67], np.linspace(2.35, 2.46, 12), np.linspace(.12, .55, 35)))
    box = np.vstack(blocks)
    rack = grid(np.linspace(1.23, 1.262, 7), np.linspace(2.04, 2.38, 36), [-.42,-.41,-.23,-.22])
    cable = grid(np.linspace(0., 1.8, 320), [2.18,2.19], [-.14,-.13])
    wall = grid(np.linspace(0., 1.8, 55), [2.5], [0.])
    parts = [box,rack,cable,wall]
    s,u,h = np.vstack(parts).T
    if mirror:
        u *= -1.
    p = dict(s=scale*(s+15.), u=scale*(u-.14), h=scale*(h+.07))
    kind = np.repeat([3,2,1,4], [len(v) for v in parts])
    return p, 5.*scale, dict(center_uh=[-.14*scale, .07*scale], radius=2.5*scale), kind


def run_scene(p, width, fit, kind):
    return detect_wall(p, width, fit, kind == 1, kind == 4)


class WallFacilityTests(unittest.TestCase):
    def test_rack_and_box_surfaces_are_disjoint_and_scaled(self):
        for scale, mirror in [(1.,False), (.1,True), (1000.,False)]:
            with self.subTest(scale=scale):
                p, width, fit, kind = fixture(scale, mirror)
                for v in p.values():
                    v.flags.writeable = False
                b, x, stats = run_scene(p, width, fit, kind)
                self.assertEqual(b.dtype, np.bool_)
                self.assertEqual(x.dtype, np.bool_)
                self.assertGreater(b.sum(), (kind == 2).sum()*.90)
                self.assertGreater(x.sum(), (kind == 3).sum()*.90)
                self.assertTrue((kind[b] == 2).all())
                self.assertTrue((kind[x] == 3).all())
                self.assertEqual(stats["cabinet_groups"], 1)
                json.dumps(stats, ensure_ascii=False, allow_nan=False)

    def test_a_flat_sign_is_not_a_cabinet(self):
        b,x,_ = run_scene(*fixture(returns=False))
        self.assertFalse(x.any())
        self.assertTrue(b.any())

    def test_no_wall_fit_or_empty_data(self):
        p, w, fit, k = fixture()
        for arg in [(p,w,{},k), ({n:a[:0] for n,a in p.items()},w,fit,k[:0])]:
            b,x,stats = run_scene(*arg)
            self.assertFalse(b.any() or x.any())
            self.assertIn("bracket_note",stats)
            self.assertIn("cabinet_note",stats)

    def test_panel_longitudinal_tray_and_multiple_unmasked_cables(self):
        for points in [
            grid(np.linspace(0.,1.8,160), [2.05], np.linspace(-1.3,1.3,160)),
            grid(np.linspace(0.,1.8,160), np.linspace(1.98,2.39,30), [-.44,-.43]),
            grid(np.linspace(0.,1.8,160), [2.05,2.09,2.31,2.35], [-.4,-.39,.32,.42])
        ]:
            s,u,h = points.T
            m = np.zeros_like(s,dtype=bool)
            b,x,_ = detect_wall(dict(s=s,u=u,h=h),5.,dict(center_uh=[0.,0.],radius=2.5),m,m)
            self.assertFalse(b.any() or x.any())

    def test_row_order_cancellation_validation_and_notes(self):
        p, w, fit, k = fixture()
        b,x,_ = run_scene(p,w,fit,k)
        order = np.random.default_rng(20).permutation(len(k))
        new = {n:v[order] for n,v in p.items()}
        new["_target"] = k[order]==1
        bn,xn,stats = run_scene(new,w,fit,k[order])
        np.testing.assert_array_equal(bn, b[order])
        np.testing.assert_array_equal(xn, x[order])
        self.assertIn("未预选",stats["bracket_note"])
        self.assertIn("未确认",stats["cabinet_note"])
        with self.assertRaises(InterruptedError):
            detect_wall(p,w,fit,k==1,k==4,cancelled=lambda:True)
        with self.assertRaises(ValueError):
            detect_wall(p,w,fit,k[:-1]==1,k==4)
        p["s"][0]=np.nan
        with self.assertRaises(ValueError):
            run_scene(p,w,fit,k)


if __name__ == "__main__":
    unittest.main()
