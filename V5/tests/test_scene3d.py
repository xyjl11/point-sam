import unittest
from unittest.mock import patch

import numpy as np

from src.scene3d import (BLOCK, Camera, interaction_scene, pixels_per_unit,
                         prepare_scene, project_scene, render_scene, view_basis)
from src.selection import CLASS_COLORS, SELECTION_CODE, SELECTION_COLOR


def cloud(xyz,ids=None):
    p=np.asarray(xyz,float).reshape(-1,3)
    return dict(x=p[:,0],y=p[:,1],z=p[:,2],id=np.asarray(ids if ids is not None else
                                                         np.arange(1,len(p)+1),np.uint32))


def image(ppm,w,h):
    head=f"P6\n{w} {h}\n255\n".encode()
    assert ppm[:len(head)]==head
    return np.frombuffer(ppm,offset=len(head),dtype=np.uint8).reshape(h,w,3)


class Scene3DTests(unittest.TestCase):
    def test_dense_selection_has_priority_without_hiding_rare_classes(self):
        n=360000
        i=np.arange(n)
        p=dict(x=i,y=i%19,z=i%23,id=2**37-i)
        lab=np.full(n,4,np.uint8)
        lab[-2:]=3
        pending=i<190000
        scene=prepare_scene(p,lab,pending)
        self.assertEqual(scene.class_counts[4],n-2)
        self.assertEqual(scene.candidate_count,190000)
        self.assertEqual(scene.marked_count,n)
        one=prepare_scene(p,lab,pending,marked_limit=1)
        self.assertEqual(one.codes.tolist(),[SELECTION_CODE])
        draft=interaction_scene(scene)
        tiny=interaction_scene(scene,low_memory=True)
        self.assertLess(tiny.sample_count,draft.sample_count)
        self.assertLess(draft.sample_count,scene.sample_count)
        for sample in (scene,draft,tiny):
            self.assertGreaterEqual(np.count_nonzero(sample.codes==SELECTION_CODE),sample.sample_count*.75)
            self.assertEqual(np.count_nonzero(sample.codes==3),2)
            np.testing.assert_array_equal(sample.ids,p["id"][sample.rows])
            np.testing.assert_array_equal(sample.world_center,scene.world_center)
            self.assertEqual(sample.radius,scene.radius)
            self.assertEqual(sample.class_counts,scene.class_counts)
            self.assertEqual(sample.candidate_count,scene.candidate_count)
        np.testing.assert_array_equal(draft.rows,interaction_scene(scene).rows)
        self.assertIs(interaction_scene(one),one)

    def test_block_sampling_is_exact_for_lazy_wall_and_overlapping_labels(self):
        i=np.arange(BLOCK*2+27)
        p=dict(x=i,y=i%3,z=i%9,id=9*i+4)
        lab=(i%8).astype(np.uint8)
        cand=i%5==0
        wall=(i%7!=0)&((i<BLOCK)|(i>=2*BLOCK))  # Completely empty middle block.
        calls=[]
        def visible(sl):
            calls.append(sl)
            self.assertLessEqual(sl.stop-sl.start,BLOCK)
            return wall[sl]
        for layer,only in ((None,False),(None,True),(0,False),(5,False)):
            calls.clear()
            sample=prepare_scene(p,lab,cand,visible,layer=layer,marked_only=only,
                                 marked_limit=75,background_limit=29)
            self.assertLessEqual(len(calls),6)
            self.assertEqual(sample.total_count,wall.sum())
            self.assertEqual(sample.candidate_count,(cand&wall).sum())
            self.assertEqual(sample.marked_count,((cand|(lab!=0))&wall).sum())
            self.assertEqual(sample.class_counts,{k:int(((lab==k)&wall).sum()) for k in range(1,8)})
            mask=wall.copy()
            if layer is not None:mask&=cand if layer==0 else lab==layer
            elif only:mask&=cand|(lab!=0)
            self.assertTrue(mask[sample.rows].all())
            np.testing.assert_array_equal(sample.ids,p["id"][sample.rows])
            expected=lab if layer==5 else np.where(cand,SELECTION_CODE,lab)
            np.testing.assert_array_equal(sample.codes,expected[sample.rows])
            self.assertEqual(len(np.unique(sample.ids)),sample.sample_count)
            self.assertEqual(sample.world_center[0],(i[mask].max()+i[mask].min())*.5)
            # Sampling is independent of the worker's block size.
            with patch("src.scene3d.BLOCK",17001):
                other=prepare_scene(p,lab,cand,wall,layer=layer,marked_only=only,
                                    marked_limit=75,background_limit=29)
            np.testing.assert_array_equal(sample.ids,other.ids)

    def test_cancelled_prepare_does_not_read_the_next_wall_block(self):
        i=np.arange(2*BLOCK+15)
        p=dict(x=i,y=i,z=i,id=i+1)
        calls=[]
        def visible(sl):
            calls.append(sl)
            return np.ones(sl.stop-sl.start,bool)
        with self.assertRaises(InterruptedError):
            prepare_scene(p,eligible=visible,cancelled=lambda:len(calls)>0)
        self.assertEqual(len(calls),1)

    def test_raster_block_boundaries_keep_depth_colors_and_large_original_ids(self):
        i=np.arange(56000)
        p=dict(x=i%19,y=(i//19)%121,z=i%53,id=i+2**38)
        scene=prepare_scene(p,(i%8).astype(np.uint8),i%21==0)
        args=(scene,311,195,Camera(73,-5,1.35,16,-4))
        with patch("src.scene3d._DRAW_BLOCK",100000):
            ppm,ids=render_scene(*args,return_ids=True)
        with patch("src.scene3d._DRAW_BLOCK",1701),patch("src.scene3d.BLOCK",9237):
            ppm2,ids2=render_scene(*args,return_ids=True)
        self.assertEqual(ppm,ppm2)
        self.assertGreater(ids.max(),2**38)
        np.testing.assert_array_equal(ids,ids2)

    def test_true_xyz_in_a_single_rigid_frame(self):
        # Deliberately unrelated unwrapped s/u/h. Rotation and translation keep the XYZ distances.
        off=np.array([3300000,1356000,-200],float)
        xyz=off+np.array([[0,0,0],[.031,.096,.021],[2.3,.4,1.5]])
        p=cloud(xyz,[55,17,953])
        p.update(s=np.array([0.,1.,100.]),u=np.zeros(3),h=np.zeros(3))
        frame=(off,[0,1,0],[-1,0,0],[0,0,1])
        s=prepare_scene(p,frame=frame)
        np.testing.assert_allclose(s.xyz,(xyz[s.rows]-s.world_center)@s.basis.T,atol=5e-7)
        np.testing.assert_allclose(np.linalg.norm(s.xyz[1]-s.xyz[0]),np.linalg.norm(xyz[1]-xyz[0]),atol=5e-7)
        np.testing.assert_array_equal(s.ids,p["id"])

    def test_visibility_exact_counts_and_candidate_overrides_only_its_row(self):
        p=cloud([[i,0,i/7] for i in range(9)],[91,11,77,42,16,98,2,4,1])
        lab=np.array([0,1,2,3,0,1,3,2,0],np.uint8)
        cand=np.array([0,0,1,0,0,1,0,1,0],bool)
        keep=np.array([1,1,1,1,1,1,1,0,0],bool)
        s=prepare_scene(p,lab,cand,keep)
        self.assertEqual((s.total_count,s.sample_count,s.marked_count,s.candidate_count),(7,7,5,2))
        self.assertEqual(s.class_counts,{1:2,2:1,3:2,4:0,5:0,6:0,7:0})
        np.testing.assert_array_equal(s.codes,np.where(cand[s.rows],SELECTION_CODE,lab[s.rows]))
        np.testing.assert_array_equal(s.ids,p['id'][s.rows])
        np.testing.assert_array_equal(np.sort(s.rows),np.flatnonzero(keep))
        z=prepare_scene(p,lab,cand,keep,marked_only=True)
        np.testing.assert_array_equal(np.sort(z.rows),[1,2,3,5,6])
        self.assertEqual((z.total_count,z.marked_count),(7,5))

    def test_marked_only_fits_the_marked_geometry_and_empty_scene(self):
        p=cloud([[-100,4,0],[0,0,0],[1,0,0],[60,2,0]])
        lab=np.array([0,2,2,0],np.uint8)
        a=prepare_scene(p,lab);b=prepare_scene(p,lab,marked_only=True)
        self.assertLess(b.radius,a.radius/10)
        np.testing.assert_allclose(b.world_center,[.5,0,0])
        e=prepare_scene(p,marked_only=True)
        self.assertEqual((e.total_count,e.sample_count),(4,0))
        ppm,ids=render_scene(e,12,11,return_ids=True)
        self.assertEqual(image(ppm,12,11).shape,(11,12,3));self.assertFalse(np.any(ids))
        empty=prepare_scene(cloud([]))
        render_scene(empty,1,1)
        self.assertEqual(empty.sample_count,0)

    def test_bounded_deterministic_background_and_rare_labels(self):
        p=cloud(np.arange(3000).reshape(1000,3))
        lab=np.zeros(1000,np.uint8);lab[:500]=1;lab[998]=3
        c=np.zeros(1000,bool);c[800]=1
        a=prepare_scene(p,lab,c,background_limit=19,marked_limit=11)
        b=prepare_scene(p,lab,c,background_limit=19,marked_limit=11)
        self.assertEqual(a.sample_count,30)
        self.assertEqual(np.count_nonzero(a.codes==SELECTION_CODE),1)
        self.assertEqual(np.count_nonzero(a.codes==3),1)
        self.assertEqual(np.count_nonzero(a.codes==1),9)
        np.testing.assert_array_equal(a.ids,b.ids)
        self.assertEqual(len(np.unique(a.rows)),30)
        self.assertEqual(a.marked_count,502)

    def test_metric_projection_rotations_pan_and_zoom(self):
        p=cloud([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        scene=prepare_scene(p)
        x,y,d=project_scene(scene,200,100,Camera(0,0))
        self.assertAlmostEqual(x[1]-x[0],y[0]-y[3],places=4)
        for w,h,zoom in ((200,100,1.),(409,221,4.),(189,291,.38)):
            cam=Camera(0,0,zoom)
            sx,sy,_=project_scene(scene,w,h,cam)
            self.assertAlmostEqual(float(sx[1]-sx[0]),pixels_per_unit(scene,w,h,cam),places=4)
            self.assertAlmostEqual(float(sy[0]-sy[3]),pixels_per_unit(scene,w,h,cam),places=4)
        self.assertGreater(d[0],d[2])
        xx,yy,dd=project_scene(scene,200,100,Camera(0,0,2,17,-11))
        np.testing.assert_allclose(xx,99.5+(x-99.5)*2+17,atol=2e-5)
        np.testing.assert_allclose(yy,49.5+(y-49.5)*2-11,atol=2e-5)
        np.testing.assert_array_equal(d,dd)
        for a,e in ((180,0),(0,90),(-90,0),(85.7,52)):
            b=view_basis(a,e);np.testing.assert_allclose(b@b.T,np.eye(3),atol=1e-7)
            np.testing.assert_allclose(np.cross(b[0],b[1]),b[2],atol=1e-7)

    def test_nearer_background_occludes_label_rotating_reveals_it(self):
        p=cloud([[0,-1,0],[0,1,0]],[333,1])
        s=prepare_scene(p,np.array([0,1],np.uint8))
        ppm,k=render_scene(s,81,81,Camera(0,0),return_ids=True)
        self.assertEqual(k[40,40],333)
        self.assertFalse(np.array_equal(image(ppm,81,81)[40,40],list(bytes.fromhex(CLASS_COLORS[1][1:]))))
        ppm,k=render_scene(s,81,81,Camera(180,0),return_ids=True)
        self.assertEqual(k[40,40],1)
        np.testing.assert_array_equal(image(ppm,81,81)[40,40],list(bytes.fromhex(CLASS_COLORS[1][1:])))

    def test_all_class_colors_and_equal_depth_candidate_tie(self):
        p=cloud([[0,0,0],[1,0,0],[2,0,0],[3,0,0],[3,0,0]],[41,8,15,1,4])
        labels=np.array([1,2,3,2,3],np.uint8);cand=np.array([0,0,0,0,1],bool)
        s=prepare_scene(p,labels,cand);ppm,k=render_scene(s,201,141,Camera(0,0),return_ids=True)
        rgb=image(ppm,201,141)
        for id,color in [(41,CLASS_COLORS[1]),(8,CLASS_COLORS[2]),(15,CLASS_COLORS[3]),(4,SELECTION_COLOR)]:
            mask=(k==id);self.assertTrue(mask.any())
            self.assertTrue(np.all(rgb[mask]==np.frombuffer(bytes.fromhex(color[1:]),np.uint8)))
        self.assertFalse((k==1).any())

    def test_invalid_frame_and_stale_shapes_are_not_drawn(self):
        p=cloud([[1,2,3],[4,5,6]])
        for args in (dict(frame=np.zeros((4,3))),dict(labels=np.zeros(1,np.uint8)),
                     dict(candidate=np.zeros(2,np.uint8)),dict(eligible=np.zeros(3,bool))):
            with self.assertRaises(ValueError):prepare_scene(p,**args)
        p["s"]=p["x"];p["u"]=p["y"];p["h"]=p["z"]
        del p["x"]
        with self.assertRaises(ValueError):prepare_scene(p)


if __name__=="__main__":unittest.main()
