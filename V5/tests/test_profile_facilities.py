"""Synthetic geometry invariants. Not measurements of real annotation accuracy."""
import json
import unittest

from src.profile_facilities import detect_profile
import numpy as np


def stress_profile(seed, occluded=0, scale=1.):
    """Independent analytical surfaces with known class masks, including negatives."""
    rng = np.random.default_rng(seed)
    sections = []
    def sweep(u, h, target, stations=53, start=0., end=1.8):
        u, h = np.broadcast_arrays(u, h)
        s = np.linspace(start, end, stations)
        rows = np.column_stack((np.repeat(s, u.size), np.tile(u, stations),
                                np.tile(h, stations), np.full(stations*u.size, target)))
        sections.append(rows)

    x0, y0 = rng.uniform(-.26,.26,2)
    t = np.deg2rad(np.arange(-138.,138.,.22))
    phase = rng.uniform(0.,2*np.pi)
    radius = 2.78 + .020*np.sin(3*t+phase) + .007*np.cos(5*t)
    sweep(x0+radius*np.sin(t), y0+radius*np.cos(t), 4)
    # Thin accessories on the inside of the lining and a horizontal floor.
    for angle in (-109., -59., -12., 35., 84., 111.):
        j = np.abs(np.rad2deg(t)-angle)<.95
        d = radius[j]-.022
        sweep(x0+d*np.sin(t[j]), y0+d*np.cos(t[j]), 0, stations=27, start=.14, end=1.24)
    sweep(np.linspace(-1.8,1.8,200), -2.50, 0)

    axis = rng.uniform(-.28,.28)
    separation = rng.uniform(1.475,1.528)
    for n, sign in enumerate((-1,1)):
        x = axis+sign*separation/2
        y = -2.18+sign*.008
        sweep(x+np.linspace(-.034,.034,20), y, 5)
        sweep(x-sign*.034, y-np.linspace(.004,.039,12), 5)
        if n>=occluded:
            sweep(x-sign*.009, y-np.linspace(.061,.135,23), 5)
            foot = np.linspace(.012,.070,30)
            sweep(x-sign*foot, y-.15-.236*foot, 5)
            # Short lateral projections beside the web and an isolated pad
            # return, on the opposite side from the visible foot.
            sweep(x+sign*.020, y-np.linspace(.083,.126,20), 0, 8, .73, .80)
            sweep(x+sign*np.linspace(.032,.067,16), y-.169, 0, 10, .57, .67)
    a = np.concatenate(sections)
    rng.shuffle(a)
    a[:,1:3] += rng.normal(0,.0011,(len(a),2))
    a[:,1:3] += a[:,:1]*[.0008,-.0012]
    return dict(s=a[:,0]*scale, u=a[:,1]*scale, h=a[:,2]*scale, id=np.arange(len(a))+1), a[:,3]


def synthetic(rails=2, extent=.4, scale=1, shift=.28, seed=1):
    gen=np.random.default_rng(seed)
    s=np.linspace(0,extent,60)
    u0,h0=-.23,-.22
    def arrange(x,y,cl):
        return np.column_stack([np.repeat(s,len(x)), np.tile(x,len(s)), np.tile(y,len(s)), np.full(len(x)*len(s),cl)])
    t=np.radians(np.arange(-129.,138.,.5))
    x=u0+2.74*np.sin(t)
    y=h0+2.74*np.cos(t)
    top=np.linspace(-.032,.032,20)
    web=np.linspace(.053,.13,20)
    foot=np.linspace(-.061,.061,25)
    floor=np.linspace(-1.6,1.5,250)
    parts=[arrange(x,y,1), arrange(floor,np.full_like(floor,-2.51),0)]
    for side in (-1,1)[:rails]:
        xx=side*.75+shift
        yy=-2.22+side*.009
        parts.append(arrange(xx+np.r_[top,web*0+.008,foot],yy-np.r_[top*0,web,.165+abs(foot)*.1],2))
    parts.append(arrange(x[100:175]+.21,y[100:175],0))
    parts.append(arrange(np.full(45,1.31),np.linspace(-2.4,-1.6,45),0))
    a=np.concatenate(parts)
    gen.shuffle(a)
    s,u,h,c=a.T
    u += gen.normal(0,.0007,len(u))
    h += gen.normal(0,.0007,len(h))
    return dict(s=s*scale,u=u*scale,h=h*scale,id=np.arange(len(s))+1),c


class ProfileFacilitiesTests(unittest.TestCase):
    def test_deformed_lining_takes_curved_toe_and_limits_attachments(self):
        for seed in (4, 11, 22):
            part, truth = stress_profile(seed)
            lining, _, info = detect_profile(part, 5.)
            self.assertGreater(info["local_sectors"], 240)
            self.assertGreater((lining & (truth==4)).sum(), .98*(truth==4).sum())
            self.assertLess((lining & (truth!=4)).sum(), .005*lining.sum())

    def test_rail_foot_and_fasteners_with_one_web_obscured(self):
        for blocked in (0,1):
            part, truth = stress_profile(103, occluded=blocked, scale=1000)
            _, rails, info = detect_profile(part, 5000.)
            self.assertEqual(info['rail_visible_webs'], 2-blocked)
            self.assertGreater((rails & (truth==5)).sum(), .95*(truth==5).sum())
            self.assertLess((rails & (truth!=5)).sum(), .01*rails.sum())

    def test_two_unsubstantiated_heads_are_not_a_pair(self):
        part, _ = stress_profile(103, occluded=2)
        _, rails, info = detect_profile(part, 5.)
        self.assertNotIn('rail_heads_uh', info)
        self.assertFalse(rails.any())

    def test_rail_gap_under_scanner_keeps_both_ends(self):
        part, truth = stress_profile(102)
        visible = (truth!=5) | (part['s']<.44) | (part['s']>1.36)
        part = {k:v[visible] for k,v in part.items()}
        _, rails, info = detect_profile(part, 5.)
        self.assertEqual(info['rail_visible_webs'], 2)
        self.assertGreater((rails & (truth[visible]==5)).sum(), .95*(truth[visible]==5).sum())

    def test_curved_wall_and_two_rails_do_not_select_cables_or_floor(self):
        part, truth = synthetic()
        original = {k:v.copy() for k,v in part.items()}
        lining, rails, d = detect_profile(part,5.)
        self.assertEqual(lining.dtype,np.bool_)
        self.assertEqual(rails.dtype,np.bool_)
        self.assertFalse((lining&rails).any())
        self.assertFalse((lining&(truth!=1)).any())
        self.assertFalse((rails&(truth!=2)).any())
        self.assertGreater(lining.sum(), .96*(truth==1).sum())
        self.assertGreater(rails.sum(), .95*(truth==2).sum())
        self.assertAlmostEqual(d['radius'],2.74,delta=.015)
        self.assertAlmostEqual(d['rail_head_spacing'],1.5,delta=.02)
        json.dumps(d,allow_nan=False)
        for k in part:
            np.testing.assert_array_equal(original[k],part[k])

    def test_missing_or_single_rail_has_no_paired_output(self):
        for n in (0,1):
            part,_=synthetic(n)
            lining, rails, d=detect_profile(part,5.)
            self.assertGreater(lining.sum(),0)
            self.assertFalse(rails.any())
            self.assertNotIn("rail_heads_uh",d)

    def test_sparse_or_discontinuous_rails_rejected(self):
        part, truth=synthetic()
        part['s'][truth==2] *= .15
        self.assertFalse(detect_profile(part,5.)[1].any())
        part, truth=synthetic()
        # The otherwise good profiles are too close for a rail pair.
        part['u'][(part['u']>0)&(truth==2)] -= .55
        self.assertFalse(detect_profile(part,5.)[1].any())

    def test_missing_arc_does_not_grow_a_wall_from_a_flat_slab(self):
        p,y=synthetic()
        flat={k:v[y!=1] for k,v in p.items()}
        lining,rails,_=detect_profile(flat,5.)
        self.assertFalse(lining.any())
        self.assertGreater(rails.sum(),0)

    def test_rescaling_and_no_width(self):
        p,_=synthetic(shift=-.25)
        q,_=synthetic(shift=-.25,scale=1000)
        for width in (5.,None):
            a,b,d=detect_profile(p,width)
            x,y,info=detect_profile(q,None if width is None else width*1000)
            self.assertGreater(b.sum(),0)
            np.testing.assert_array_equal(a,x)
            np.testing.assert_array_equal(b,y)
            self.assertAlmostEqual(d['radius'],info['radius']/1000,delta=.00001)

    def test_no_points_or_single_chainage(self):
        p,_=synthetic()
        p['s'][:]=3.
        for x in (p,{k:v[:0] for k,v in p.items()}):
            a,b,d=detect_profile(x)
            self.assertEqual(a.shape,x["id"].shape)
            self.assertFalse(a.any() or b.any())
            self.assertTrue(d['rail_note'] and d['lining_note'])

    def test_large_section_deterministic_with_bounded_fit_sample(self):
        p,_=synthetic()
        p={k:np.tile(v,14) for k,v in p.items()}
        p['id']=np.arange(len(p['s']),dtype=np.uint32)+1
        x,y,d=detect_profile(p,5.)
        a,b,info=detect_profile(p,5.)
        self.assertEqual(info,d)
        self.assertTrue(a.any() and b.any())
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,y)
        # A copy of the same point at another original row has the same geometry.
        self.assertTrue(np.all(a.reshape(14,-1)==a.reshape(14,-1)[:1]))
        self.assertTrue(np.all(b.reshape(14,-1)==b.reshape(14,-1)[:1]))

    def test_invalid_arrays_and_cancellation(self):
        p,_=synthetic()
        with self.assertRaises(InterruptedError):
            detect_profile(p,5.,lambda:True)
        checks=iter((False,False,True))
        with self.assertRaises(InterruptedError):
            detect_profile(p,5.,lambda:next(checks))
        with self.assertRaises(ValueError):
            detect_profile(dict(p,s=p['s'][:-1]))
        p['h'][23]=np.inf
        with self.assertRaises(ValueError):
            detect_profile(p,5.)
