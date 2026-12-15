"""Seed-free pipe geometry, input integrity and physical separation."""
import json
import unittest

import numpy as np

from src.pipe_facilities import detect_pipes


def cloud(length=.4, scale=1., add=True):
    rng = np.random.default_rng(232)
    shapes = []
    stations = np.linspace(0,length,max(40,int(220*length)))
    def arc(u,h,r,s,tilt=0.):
        t = np.linspace(-1.32,1.32,23)
        ss,a=np.meshgrid(s,t)
        return np.stack([ss,u-np.sign(u)*r*np.cos(a),h+r*np.sin(a)+ss*tilt],-1).reshape(-1,3)
    if add:
        shapes.extend([arc(-2.15,.50,.019,stations),arc(-2.17,.40,.021,stations),
                       arc(2.24,-.85,.017,stations,-.08)])
    expected = sum(map(len,shapes))
    shapes.append(arc(.68,-1.88,.038,stations))  # rail corridor
    shapes.append(arc(2.,1.1,.029,stations[:7]))  # local bracket
    for side in (-1,1):
        ss,h=np.meshgrid(stations,np.linspace(-1.95,1.95,540))
        u=np.sqrt(2.5**2-h**2)*side
        shapes.append(np.stack([ss,u,h],-1).reshape(-1,3))
    ss,h=np.meshgrid(stations,np.linspace(.2,.26,35))  # small vertical plate
    shapes.append(np.stack([ss,np.full_like(h,1.7),h],-1).reshape(-1,3))
    data = np.vstack(shapes)
    data[:,1:]+=rng.normal(0,.0005,(len(data),2))
    data *= scale
    return dict(s=data[:,0],u=data[:,1],h=data[:,2],id=1+np.arange(len(data))),expected


class PipeTests(unittest.TestCase):
    def test_three_tilted_and_parallel_cables(self):
        p,n=cloud()
        original={k:v.copy() for k,v in p.items()}
        sel,info=detect_pipes(p,5.)
        self.assertEqual(sel.dtype,np.bool_)
        self.assertGreater(sel[:n].mean(),.95)
        self.assertFalse(sel[n:].any())
        self.assertEqual(info["pipe_groups"],3)
        self.assertEqual(sum(info["pipe_points_by_side"].values()),sel.sum())
        json.dumps(info,allow_nan=False)
        for key in p:
            np.testing.assert_array_equal(p[key],original[key])

    def test_no_pipe_rejects_walls_plate_track_and_bracket(self):
        p,_=cloud(add=False)
        result,_=detect_pipes(p)
        self.assertFalse(result.any())

    def test_row_order_and_unit_scale(self):
        p,n=cloud(length=.8)
        expected,_=detect_pipes(p,5.)
        order=np.random.default_rng(71).permutation(len(expected))
        other={k:(v[order] if k=="id" else 1000*v[order]) for k,v in p.items()}
        sel,details=detect_pipes(other,5000.)
        np.testing.assert_array_equal(sel,expected[order])
        self.assertEqual(details["pipe_windows"],2)
        self.assertGreater(expected[:n].mean(),.95)
        self.assertFalse(expected[n:].any())

    def test_shadow_of_lining_is_not_a_standalone_pipe(self):
        p,n=cloud()
        # Isolate the arc well outside the wall so the observed cross-section
        # under it has no supporting returns farther out.
        p["u"][:n]-=np.sign(p["u"][:n])*(-.48)
        sel,_=detect_pipes(p,5.)
        self.assertFalse(sel[:n].any())

    def test_cancellation_and_invalid_inputs(self):
        p,n=cloud()
        with self.assertRaises(InterruptedError):
            detect_pipes(p,5.,lambda: True)
        with self.assertRaises(ValueError):
            detect_pipes(dict(p,id=np.arange(n)),5.)
        p["h"][0]=np.nan
        with self.assertRaises(ValueError):
            detect_pipes(p,5.)
        empty=dict(s=[],u=[],h=[])
        self.assertEqual(detect_pipes(empty)[0].size,0)
        same=dict(s=np.ones(500),u=np.full(500,2.1),h=np.arange(500)*.002)
        self.assertFalse(detect_pipes(same,5.)[0].any())


if __name__=="__main__":
    unittest.main()
