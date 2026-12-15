import unittest

import numpy as np

from src.projection import raster_ppm
from src.selection import (CLASS_COLORS, SELECTION_COLOR, circle_mask, combine_masks,
                           overlay_ppm, rectangle_mask, selected_ids)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        # The section order differs from source order. Duplicated XYZ can
        # belong to two distinct input records. The opposite wall is in the
        # same side-view pixels as the target pipe.
        self.p = {"s": np.array([2., 2.5, 2.5, 3., 3.1, 2.5, 2.5]),
                  "u": np.array([1.0, 1., 1., 1.125, 1., -1., 1.]),
                  "h": np.array([.4, .4, .4, .4, .4, .4, .62]),
                  "z": np.full(7, 350.),
                  "id": np.array([30, 3, 5, 4, 9, 99, 20], np.uint32)}

    def test_circle_uses_local_height_and_closed_interval(self):
        result = circle_mask(self.p, (1.,.4), .125, (2.,3.))
        np.testing.assert_array_equal(selected_ids(self.p,result), [3,4,5,30])
        result2 = circle_mask(self.p, (1.,.4), .125, (3.,2.))
        np.testing.assert_array_equal(result,result2)
        with self.assertRaises(ValueError):
            circle_mask(self.p,(0,0),0)

    def test_dual_frames_intersect_then_constrain_to_segment(self):
        side = (3.,2.,.6,.3)
        cross = (1.125,.9,.45,.35)
        result = rectangle_mask(self.p,side,cross,(2.4,2.8))
        np.testing.assert_array_equal(selected_ids(self.p,result),[3,5])
        self.assertTrue(rectangle_mask(self.p,side,None)[5])
        self.assertFalse(rectangle_mask(self.p,side,cross)[5])
        self.assertFalse(rectangle_mask(self.p,side,(0.,2.,.61,.9)).any())
        with self.assertRaises(ValueError):
            rectangle_mask(self.p)

    def test_edit_is_immutable_and_matches_point_ids(self):
        all_ = rectangle_mask(self.p,(2.,3.1,.2,.8),(.3,1.5,.2,.8))
        pipe = circle_mask(self.p,(1.,.4),.1,(2.,3.))
        extra = all_ & ~pipe
        combined = combine_masks(pipe,extra,"add")
        shortened = combine_masks(combined,extra,"subtract")
        np.testing.assert_equal(shortened,pipe)
        np.testing.assert_equal(combined,all_)
        np.testing.assert_equal(combine_masks(None,pipe,"subtract"),np.zeros(7,bool))
        copied = combine_masks(None,pipe)
        copied[:] = False
        self.assertTrue(pipe.any())
        with self.assertRaises(ValueError):
            combine_masks(pipe,extra[:2],"add")
        with self.assertRaises(ValueError):
            combine_masks(None,np.array([0,1],np.int16))

    def test_empty_and_invalid_preview_identity(self):
        self.assertEqual(len(circle_mask({k:v[:0] for k,v in self.p.items()},(1,1),.1)),0)
        self.assertEqual(len(selected_ids(self.p,np.zeros(7,bool))),0)
        bad = dict(self.p,id=np.array([0,1,2,3,4,5,6],np.uint32))
        with self.assertRaises(ValueError):
            circle_mask(bad,(0,0),1)
        with self.assertRaises(ValueError):
            selected_ids(bad,np.ones(7,bool))
        # Defensive uniqueness if a caller ever duplicates a section row.
        repeated = dict(self.p,id=np.array([3,4,3,4,2,4,2]))
        np.testing.assert_equal(selected_ids(repeated,np.ones(7,bool)),[2,3,4])

    def test_overlay_projection_priorities_and_full_resolution(self):
        x=np.array([0.,4.,2.,2.,2.,5.,1.,3.])
        y=np.array([0.,4.,2.,2.,2.,3.,0.,1.])
        bounds=(0.,4.,0.,4.)
        # Background uses no points; labels must still appear from original rows.
        base=raster_ppm(x[:0],y[:0],5,5,bounds)
        labels=np.array([1,2,1,3,2,3,3,0],np.uint8)
        picks=np.array([False,False,False,False,True,False,False,True])
        initial=labels.copy()
        new=overlay_ppm(base,x,y,5,5,bounds,labels,picks)
        img=lambda ppm:np.frombuffer(ppm.split(b"\n",3)[3],np.uint8).reshape(5,5,3)
        pal=lambda c:list(bytes.fromhex(c[1:]))
        out=img(new)
        np.testing.assert_equal(out[4,0],pal(CLASS_COLORS[1]))
        np.testing.assert_equal(out[0,4],pal(CLASS_COLORS[2]))
        np.testing.assert_equal(out[4,1],pal(CLASS_COLORS[3]))
        np.testing.assert_equal(out[2,2],pal(SELECTION_COLOR))
        np.testing.assert_equal(out[3,3],pal(SELECTION_COLOR))
        np.testing.assert_equal(out[1,4],img(base)[1,4])  # Outside point not clamped to edge
        np.testing.assert_equal(labels,initial)
        cls_only=overlay_ppm(base,x,y,5,5,bounds,labels,None)
        np.testing.assert_equal(img(cls_only)[2,2],pal(CLASS_COLORS[3]))
        self.assertIs(overlay_ppm(base,x,y,5,5,bounds,None,None),base)
        with self.assertRaises(ValueError):
            overlay_ppm(base,x,y,5,5,bounds,labels[:-1],picks)

    def test_chunked_result_even_with_reversed_point_order(self):
        n=575013
        s=np.linspace(0.,10.,n)
        p={"s":s,"u":np.sin(s),"h":np.cos(s),"id":np.arange(n,0,-1,dtype=np.uint32)}
        m=circle_mask(p,(.5,.6),.5,(2.,9.))
        oracle=(np.square(p["u"]-.5)+np.square(p["h"]-.6)<=.25)&(s>=2.)&(s<=9.)
        np.testing.assert_equal(m,oracle)
        np.testing.assert_equal(selected_ids(p,m),p["id"][oracle][::-1])


if __name__=="__main__":
    unittest.main()
