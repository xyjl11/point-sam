import json
import unittest

import numpy as np

from src.alignment import fit_alignment, frame_at, project, s_bounds_for_bbox


def tunnel(curve):
    # Known 3-D tube, with rings normal to true local tangent. Start far from origin.
    distance = np.linspace(-50.,50.,241)
    az = np.deg2rad(41)
    e = np.array([np.cos(az),np.sin(az),0.])
    f = np.array([-e[1],e[0],0.])
    up = np.array([0.,0.,1.]); origin=np.array([34.,-190.,27.])
    theta=np.linspace(0.,2*np.pi,240,endpoint=False)
    centers=[]; points=[]; ts=[]
    for q in distance:
        y = (.0018*q*q if curve else 0.)
        z = .075*q+(.0005*q*q if curve else 0.)
        t=e+f*(.0036*q if curve else 0.)+up*(.075+(.001*q if curve else 0.))
        t/=np.linalg.norm(t)
        l=np.cross(up,t); l/=np.linalg.norm(l); v=np.cross(t,l)
        c=origin+q*e+y*f+z*up
        centers.append(c); ts.append(t)
        points.append(c+2.7*np.cos(theta[:,None])*l+2.5*np.sin(theta[:,None])*v)
    return np.array(centers),np.array(ts),np.array(points)


class AlignmentTest(unittest.TestCase):
    def test_straight_with_sign_and_without_stations(self):
        centers,t,wall=tunnel(False)
        xyz=wall.reshape(-1,3).T
        for hint in (None, {"origin":centers[120,:2].tolist(),"direction":[-1.,0.],
                             "method":"survey"}):
            m=fit_alignment(*xyz,hint)
            self.assertEqual(m["status"],"fitted")
            m=json.loads(json.dumps(m, allow_nan=False))
            ss,_,_=project(m,*centers[120])
            c,n,l,v=frame_at(m,ss)
            axis_error=np.rad2deg(np.arccos(np.clip(abs(n@t[120]),0.,1.)))
            self.assertLess(axis_error,.3)
            self.assertGreater(v[2],0)
            if hint:
                self.assertLess(n[0],0)
            s,u,h=project(m,*wall[120].T)
            self.assertLess(np.ptp(s),.03)
            self.assertLess(np.linalg.norm(c-centers[120]),.08)
            np.testing.assert_allclose(np.stack((n,l,v))@np.stack((n,l,v)).T,np.eye(3),atol=1e-12)
            np.testing.assert_allclose(np.cross(n,l),v,atol=1e-12)

    def test_curved_and_sloped_normal_sections(self):
        centers,t,wall=tunnel(True)
        m=fit_alignment(*wall.reshape(-1,3).T)
        self.assertEqual(m["kind"],"curve")
        for i in (30,70,120,170,210):
            phase,u,h=project(m,*wall[i].T)
            c,n,l,v=frame_at(m,np.median(phase))
            self.assertLess(np.ptp(phase),.13)
            self.assertLess(np.rad2deg(np.arccos(np.clip(abs(n@t[i]),0.,1.))),1.5)
            np.testing.assert_allclose(l@n,0,atol=1e-13)
            # A true local-plane offset must map to the same s, both signs.
            pt=c+.85*l-1.4*v
            roundtrip=project(m,*pt)
            np.testing.assert_allclose(roundtrip,[np.median(phase),.85,-1.4],atol=2e-7)

    def test_conservative_bounds_rotated_and_outside_support(self):
        rng=np.random.default_rng(38)
        for curved in (True,False):
            _,_,wall=tunnel(curved)
            m=fit_alignment(*wall.reshape(-1,3).T)
            base=np.vstack([wall[::20,0],[[300.,12.,140.],[-230.,80.,-10.]]])
            half=rng.uniform(.01,15,size=base.shape)
            lo,hi=base-half,base+half
            a,b=s_bounds_for_bbox(m,lo,hi)
            for i in range(len(a)):
                p=rng.uniform(lo[i],hi[i],size=(90,3))
                s,_,_=project(m,*p.T)
                self.assertGreaterEqual(s.min(),a[i])
                self.assertLessEqual(s.max(),b[i])
                np.testing.assert_allclose((a[i],b[i]),s_bounds_for_bbox(m,lo[i],hi[i]))

    def test_sparse_or_solid_is_flagged(self):
        for xyz in (np.zeros((5,3)),np.random.default_rng(8).uniform(-1,1,size=(8000,3))*[50,2.5,2.5]):
            hint={"origin":[9.,5.],"direction":[0.,1.],"method":"survey"}
            m=fit_alignment(*xyz.T,hint)
            self.assertEqual(m["status"],"fallback")
            np.testing.assert_allclose(project(m,7.,6.,3.),[1.,2.,3.])


if __name__=="__main__":
    unittest.main()
