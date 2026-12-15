"""Headless controller, navigation and asynchronous stale-frame tests."""
from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.scene3d import BLOCK, Camera, LOW_BACKGROUND_LIMIT, LOW_MARKED_LIMIT, prepare_scene, project_scene
from src.scene3d_ui import Scene3DWindow, _Job, _LatestFrame, _prepare, _zoom_at
from src.selection import SELECTION_CODE
from src.side_detail import wall_mask


class Var:
    def __init__(self,value=None): self.value=value
    def get(self): return self.value
    def set(self,value): self.value=value


class LatestFrameTests(unittest.TestCase):
    def worker(self,prepare,render):
        worker=_LatestFrame(prepare,render)
        def stop():
            worker.close()
            worker.thread.join(2)
            self.assertFalse(worker.thread.is_alive())
        self.addCleanup(stop)
        return worker

    def wait_packet(self, worker):
        end=time.monotonic()+3
        while time.monotonic()<end:
            result=worker.take()
            if result is not None:return result
            time.sleep(.002)
        self.fail("renderer did not publish a frame")

    def job(self,snap,serial):return _Job(serial,snap,80,48,Camera(yaw=serial))

    def test_interaction_is_cached_per_snapshot_then_final_reuses_original_scene(self):
        x=np.arange(115000,dtype=float)
        part=dict(x=x,y=x,z=x,id=x.astype(np.int64)+9000000)
        scene=prepare_scene(part,candidate=x<51000)
        prepare=Mock(return_value=scene)
        worker=self.worker(prepare,lambda *args:b"pixels")
        def draw(snap,serial,interactive):
            worker.submit(replace(self.job(snap,serial),interactive=interactive))
            job,shown,_,error=self.wait_packet(worker)
            self.assertIsNone(error)
            self.assertEqual(job.serial,serial)
            self.assertEqual(shown.candidate_count,51000)
            return shown
        snap=NS(low_memory=False)
        preview=draw(snap,1,True)
        self.assertLess(preview.sample_count,scene.sample_count)
        self.assertIs(draw(snap,2,True),preview)
        self.assertIs(draw(snap,3,False),scene)
        self.assertEqual(prepare.call_count,1)
        smaller=draw(NS(low_memory=True),4,True)
        self.assertLess(smaller.sample_count,preview.sample_count)
        self.assertEqual(prepare.call_count,2)

    def test_overlapping_edits_same_numeric_keys_use_latest_snapshot(self):
        # Equal numeric keys simulate the Python allocator recycling a mask id.
        a,b=NS(key=7,name="old"),NS(key=7,name="new")
        begun,go=Event(),Event()
        def render(scene,*_):
            if scene=="old":
                begun.set()
                if not go.wait(2):raise RuntimeError("blocked")
            return scene.encode()
        prepare=Mock(side_effect=lambda snap:snap.name)
        worker=self.worker(prepare,render)
        worker.submit(self.job(a,1));self.assertTrue(begun.wait(2))
        worker.submit(self.job(b,2));go.set()
        job,scene,ppm,error=self.wait_packet(worker)
        self.assertIs(job.snap,b);self.assertEqual((scene,ppm,error),("new",b"new",None))
        self.assertEqual(prepare.call_count,2)

    def test_camera_coalesced_after_expensive_prepare_and_scene_reused(self):
        snap=object();begun,go=Event(),Event()
        def prepare(s):
            begun.set()
            if not go.wait(2):raise RuntimeError("blocked")
            return "geometry"
        prepare=Mock(side_effect=prepare)
        render=Mock(return_value=b"pixels")
        worker=self.worker(prepare,render)
        worker.submit(self.job(snap,1));self.assertTrue(begun.wait(2))
        for version in range(2,16):worker.submit(self.job(snap,version))
        go.set()
        self.assertEqual(self.wait_packet(worker)[0].serial,15)
        worker.submit(self.job(snap,16))
        self.assertEqual(self.wait_packet(worker)[0].serial,16)
        self.assertEqual(prepare.call_count,1)
        self.assertEqual([c.args[-1].yaw for c in render.call_args_list],[15,16])

    def test_invalidation_while_preparing_never_renders_old_section(self):
        begun,go=Event(),Event()
        def prepare(s):
            if s=="old":
                begun.set()
                if not go.wait(2):raise RuntimeError("blocked")
            return s
        render=Mock(return_value=b"pixels")
        worker=self.worker(prepare,render)
        worker.submit(self.job("old",1));self.assertTrue(begun.wait(2))
        worker.invalidate();worker.submit(self.job("new",2));go.set()
        packet=self.wait_packet(worker)
        self.assertEqual((packet[0].serial,packet[1]),(2,"new"))
        self.assertEqual(render.call_count,1)

    def test_errors_can_recover(self):
        prepare=Mock(side_effect=[MemoryError(),"success"])
        worker=self.worker(prepare,lambda *args:b"pixels")
        worker.submit(self.job(object(),1))
        _,_,_,error=self.wait_packet(worker)
        self.assertIn("内存",error)
        worker.submit(self.job(object(),2))
        _,scene,_,error=self.wait_packet(worker)
        self.assertEqual(scene,"success");self.assertIsNone(error)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.part=p={"id":np.arange(1,5),"u":np.array([1.,2.,-2.,2.1]),
                     "h":np.array([0.,1.,1.,3.])}
        self.ed=NS(part=p,labels=np.array([0,1,2,3]),candidate=np.array([0,1,0,0],bool),n=1)
        self.v=v=NS(root=Mock(),source="line10-A.pts",current_interval=(4.,6.),current_section=p,
                    cloud=NS(is_preview=False,alignment={}),editor=self.ed,side_region=(1.5,2.5,0.,2.),
                    _active_side_mode=Mock(return_value="custom"),_wall_width=Mock(return_value=5),
                    count_var=Var("区段内 4 点"))
        self.c=c=Scene3DWindow(v)
        c.window=Mock();c._worker=Mock();c.marked_only=Var(False)
        c.scope=Var();c.status=Var();c.candidate_text=Var();c.class_text={};c.canvas=Mock()
        c.canvas.winfo_width.return_value=640;c.canvas.winfo_height.return_value=400

    def test_low_memory_new_snapshot_and_wall_masks_bounded_on_worker(self):
        n=3*BLOCK+17
        i=np.arange(n)
        self.part.update(id=n-i,x=i,y=i,z=i,u=np.full(n,2.),h=np.ones(n))
        self.ed.labels=None
        self.ed.candidate=i%2==0
        self.ed.n=int(self.ed.candidate.sum())
        c=self.c
        c.sync()
        original=c._snap
        self.v.low_memory=True
        with patch("src.scene3d_ui.wall_mask",wraps=wall_mask) as mask, \
             patch("src.scene3d_ui.frame_at",return_value=np.vstack([np.zeros(3),np.eye(3)])):
            c.sync()
            self.assertIsNot(c._snap,original)
            self.assertIs(c._snap.part,self.part)
            self.assertIs(c._snap.candidate,self.ed.candidate)
            self.assertTrue(c._snap.low_memory)
            mask.assert_not_called()
            scene=_prepare(c._snap)
            self.assertTrue(0<mask.call_count<=8)
            self.assertTrue(all(len(call.args[0]["u"])<=BLOCK for call in mask.call_args_list))
            self.assertEqual(scene.sample_count,LOW_BACKGROUND_LIMIT+LOW_MARKED_LIMIT)
            self.assertEqual(scene.total_count,n)
            self.assertEqual(scene.candidate_count,self.ed.n)
            self.assertEqual(np.count_nonzero(scene.codes==SELECTION_CODE),LOW_MARKED_LIMIT)
            np.testing.assert_array_equal(scene.ids,self.part["id"][scene.rows])

    def test_drag_release_and_wheel_pause_refine_and_dispose_timers(self):
        c=self.c
        c.sync()
        latest=lambda:c._worker.submit.call_args.args[0]
        self.assertFalse(latest().interactive)
        c._start(NS(x=10,y=10),"rotate")
        c._motion(NS(x=26,y=33))
        moving=latest()
        self.assertTrue(moving.interactive)
        c._stop(None)
        self.assertFalse(latest().interactive)
        self.assertEqual(latest().camera,moving.camera)
        self.assertIs(latest().snap,moving.snap)
        self.assertIsNone(c._refine_id)
        c._wheel(NS(x=350,y=130,delta=120))
        self.assertTrue(latest().interactive)
        delay,refine=c.root.after.call_args.args
        self.assertGreater(delay,0)
        refine()
        self.assertFalse(latest().interactive)
        self.assertIsNone(c._refine_id)
        c._wheel(NS(x=20,y=190,delta=-120))
        timer=c._refine_id
        c.close()
        c.root.after_cancel.assert_called_with(timer)
        self.assertIsNone(c._refine_id)

    def test_scope_masks_and_original_arrays_are_preserved(self):
        snap=self.c._capture()
        self.assertIs(snap.labels,self.ed.labels);self.assertIs(snap.candidate,self.ed.candidate)
        with patch("src.scene3d_ui.frame_at",return_value="frame") as frame, \
             patch("src.scene3d_ui.prepare_scene",return_value="scene") as prepare:
            self.assertEqual(_prepare(snap),"scene")
            args=prepare.call_args.args
            self.assertIs(args[0],self.part)
            np.testing.assert_array_equal(args[3],[False,True,False,False])
            self.assertEqual(prepare.call_args.kwargs,{"frame":"frame","marked_only":False})
            frame.assert_called_once_with(self.v.cloud.alignment,5.)
        self.ed.part=self.part.copy()
        snap=self.c._capture();self.assertIsNone(snap.labels);self.assertIsNone(snap.candidate)
        self.v.cloud.is_preview=True
        self.assertIsNone(self.c._capture())

    def test_overview_tracks_current_section_and_example_uses_shared_mask(self):
        self.v._active_side_mode.return_value="overview"
        snap=self.c._capture();self.assertEqual(snap.mode,"section");self.assertIsNone(snap.region)
        self.v._active_side_mode.return_value="example"
        snap=self.c._capture()
        sentinel=object()
        with patch("src.viewer._side_wall_mask",return_value=sentinel) as mask, \
             patch("src.scene3d_ui.frame_at"),patch("src.scene3d_ui.prepare_scene") as prepare:
            _prepare(snap)
            mask.assert_called_once_with(self.part);self.assertIs(prepare.call_args.args[3],sentinel)

    def test_edits_keep_camera_while_wall_change_and_focus_reset_it(self):
        c=self.c;c.sync()
        old=c._snap
        hand=Camera(yaw=-62.,zoom=2.5,pan_y=14.)
        c.camera=hand;c.sync();self.assertIs(c._snap,old)
        self.ed.labels=self.ed.labels.copy();c.sync()
        self.assertIsNot(c._snap,old);self.assertEqual(c.camera,hand)
        old=c._snap;self.v._active_side_mode.return_value="right";c.sync()
        self.assertEqual(c._snap.width,5);self.assertNotEqual(c._snap.geometry,old.geometry)
        self.assertEqual(c.camera,Camera())
        c.camera=hand;c.marked_only.set(True);c.toggle_marked()
        self.assertTrue(c._snap.marked);self.assertEqual(c.camera,Camera())

    def test_solo_layer_tracks_original_ids_with_pending_on_top_of_saved_class(self):
        self.part.update(x=np.arange(4.),y=np.ones(4),z=np.arange(4.)*.3)
        self.v._active_side_mode.return_value="section"
        c=self.c
        expected=self.ed.labels.copy()
        pending=self.ed.candidate.copy()
        with patch("src.scene3d_ui.frame_at",return_value=np.vstack([np.zeros(3),np.eye(3)])):
            c.sync()
            full=_prepare(c._snap)
            c.camera=Camera(yaw=-22.,elevation=5.,zoom=3.,pan_x=12.)
            for key,identifier,code in ((0,2,SELECTION_CODE),(1,2,1),(2,3,2),(3,4,3)):
                c.isolate(key)
                self.assertEqual(c.camera,Camera(yaw=-22.,elevation=5.))
                layer=_prepare(c._snap)
                self.assertEqual(layer.ids.tolist(),[identifier])
                self.assertEqual(layer.rows.tolist(),[identifier-1])
                self.assertEqual(layer.codes.tolist(),[code])
                self.assertEqual(layer.class_counts,full.class_counts)
                self.assertEqual(layer.candidate_count,full.candidate_count)
                self.assertEqual(layer.total_count,full.total_count)
                self.assertEqual(layer.marked_count,full.marked_count)
            c.isolate(3)
            self.assertIsNone(c.layer)
            self.assertEqual(_prepare(c._snap).ids.tolist(),full.ids.tolist())
        np.testing.assert_array_equal(self.ed.labels,expected)
        np.testing.assert_array_equal(self.ed.candidate,pending)

    def test_solo_obeys_wall_mask_empty_scope_and_source_changes(self):
        self.part.update(x=np.arange(4.),y=np.ones(4),z=np.arange(4.)*.3)
        c=self.c
        with patch("src.scene3d_ui.frame_at",return_value=np.vstack([np.zeros(3),np.eye(3)])):
            c.isolate(2)
            scene=_prepare(c._snap)
            self.assertEqual(scene.total_count,1)
            self.assertEqual(scene.sample_count,0)
            self.assertEqual(scene.candidate_count,1)
            self.assertEqual(scene.class_counts[1],1)
            self.assertEqual(scene.class_counts[2],0)
            c.isolate(0)
            self.assertEqual(_prepare(c._snap).ids.tolist(),[2])
            self.ed.n=0
            c.sync()
            self.assertEqual(_prepare(c._snap).sample_count,0)
            self.v.source="other.pts"
            c.sync()
            self.assertIsNone(c.layer)
            self.assertIsNone(c._snap.layer)
            with self.assertRaises(ValueError):
                c.isolate(9)

    def test_solo_is_not_a_post_sample_crop(self):
        # If a single class dominates, ordinary drawing reduces it to 160,000
        # or fewer. Every class counter still describes the complete wall.
        n=300000
        x=np.arange(n,dtype=float)
        self.part.update(id=np.arange(n,0,-1),x=x,y=x,z=x,u=x,h=x)
        self.v._active_side_mode.return_value="section"
        self.ed.labels=np.full(n,4,np.uint8)
        self.ed.labels[-1]=7
        self.ed.candidate=np.zeros(n,bool)
        self.ed.candidate[::2]=True
        self.ed.n=n//2
        with patch("src.scene3d_ui.frame_at",return_value=np.vstack([np.zeros(3),np.eye(3)])):
            self.c.isolate(4)
            layer=_prepare(self.c._snap)
            self.assertEqual(layer.sample_count,160000)
            self.assertEqual(layer.class_counts[4],n-1)
            self.assertEqual(layer.class_counts[7],1)
            self.assertEqual(layer.marked_count,n)
            self.assertEqual(layer.candidate_count,n//2)
            self.assertTrue((layer.codes==4).all())
            self.assertTrue((layer.ids==self.part["id"][layer.rows]).all())
            self.c.isolate(7)
            self.assertEqual(_prepare(self.c._snap).ids.tolist(),[1])

    def test_window_shortcuts_fit_and_restore_without_editing(self):
        c=self.c
        c.sync()
        def key(k,state=0):
            return c._shortcut(NS(keysym=k,state=state))
        for k,pair in (("1",(28,16)),("2",(-90,0)),("3",(0,0)),("4",(0,90))):
            self.assertEqual(key(k),"break")
            self.assertEqual((c.camera.yaw,c.camera.elevation),pair)
        self.assertIsNone(key("1",state=0x4))
        self.assertIsNone(key("1",state=0x20000))
        self.assertEqual(c.camera.elevation,90)
        c.camera=Camera(yaw=60.,elevation=33.,pan_x=5.,zoom=6.)
        key("f")
        self.assertEqual(c.camera,Camera(yaw=60.,elevation=33.))
        key("R")
        self.assertEqual(c.camera,Camera())
        c.marked_only.set(True)
        c.isolate(4)
        key("0")
        self.assertFalse(c.marked_only.get())
        self.assertIsNone(c._snap.layer)
        c.isolate(1)
        c.show_neighborhood=Var(True)
        c.toggle_background()
        self.assertIsNone(c.layer)
        self.assertEqual(c._snap.mode,"section")

    def test_stale_frame_or_wrong_surface_size_cannot_install_pixels(self):
        c=self.c;c.sync();snap=c._snap
        # A separate object with identical content must still be rejected.
        with patch("src.scene3d_ui.tk.PhotoImage") as photo:
            c._paint(_Job(3,replace(snap),640,400,Camera()),None,b"",None)
            c._paint(_Job(3,snap,800,400,Camera()),None,b"",None)
            c.rendered_version=6
            c._paint(_Job(4,snap,640,400,Camera()),None,b"",None)
            photo.assert_not_called()

    def test_new_source_and_failure_remain_correct_during_resizing(self):
        c=self.c;c.sync();self.v.current_section=None;c.sync()
        self.assertIsNone(c.scene);self.assertIn("line10-A",c.scope.get())
        self.v.source="line10-B.pts";self.v.current_interval=None;self.v.cloud=None;c.sync()
        self.assertIn("line10-B",c.scope.get());self.assertNotIn("line10-A",c.scope.get())
        self.v.last_error="PTS 校验失败";c.sync()
        self.assertEqual(c.last_error,"PTS 校验失败")
        c._apply_size()
        self.assertEqual(c.last_error,"PTS 校验失败");self.assertIn("校验失败",c.status.get())
        self.v.cloud=NS(is_preview=False,alignment={});self.v.current_interval=(7.,8.)
        self.v.count_var.set("区段读取失败");self.v.last_error="区段不存在";c.sync()
        self.assertIn("7.00",c.scope.get());self.assertIn("区段读取失败",c.scope.get())

    def test_wheel_keeps_anchor_and_drag_keeps_original_arrays(self):
        initial=Camera(zoom=2.,pan_x=4.,pan_y=-1.)
        cam=_zoom_at(initial,1.5,32.,80.)
        self.assertEqual((cam.zoom,cam.pan_x,cam.pan_y),(3.,-10.,-41.5))
        self.assertEqual(_zoom_at(cam,1e10,0,0).zoom,96.)
        self.assertEqual(_zoom_at(cam,1e-10,0,0).zoom,.125)
        c=self.c;c.sync();expected=self.ed.labels.copy()
        c._start(NS(x=100,y=100),"rotate");c._motion(NS(x=120,y=125));c._stop(None)
        self.assertNotEqual(c.camera.yaw,Camera().yaw)
        c._start(NS(x=0,y=0),"pan");c._motion(NS(x=15,y=21));c._stop(None)
        self.assertEqual((c.camera.pan_x,c.camera.pan_y),(15,21))
        np.testing.assert_array_equal(self.ed.labels,expected)

    def test_scale_bar_matches_projected_original_distances_before_and_after_zoom(self):
        part={"id":np.array([1,2]),"s":np.array([0.,1.]),"u":np.zeros(2),"h":np.zeros(2)}
        scene=prepare_scene(part)
        for zoom in (.3,1.,2.,5.2):
            job=_Job(1,None,640,400,Camera(yaw=0.,elevation=0.,zoom=zoom))
            x,_,_=project_scene(scene,job.w,job.h,job.camera)
            cv=Mock()
            self.c._scale_bar(cv,job,scene)
            left,_,_,_,right,_,_,_=cv.create_line.call_args.args
            label=cv.create_text.call_args.kwargs["text"]
            units=float(label.split()[0])
            self.assertIn("源坐标单位",label)
            self.assertAlmostEqual(right-left,units*(x[1]-x[0]),places=3)
            self.assertLessEqual(right-left,130.+1e-6)


if __name__=="__main__":
    unittest.main()
