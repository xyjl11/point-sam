"""UI state tests use lightweight controls; no display server needed."""
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.viewer import (DEFAULT_SOURCE, LINE10_SHA256, Viewer, _DEMO_D, _DEMO_O,
                        _demo_frame, _last_source, _remember_source, _side_wall_mask)


def ui():
    v=Viewer.__new__(Viewer)
    v.root=Mock()
    v._closed=False
    v._events=queue.Queue()
    v._seq=dict(open=4,section=2,thin=2,cross=2,side=2)
    v.progress={}
    v.source=Path("other.pts")
    v._remember_selected=False
    v._example=False
    v._reading=""
    v.cloud=v.current_section=v.current_interval=None
    v._bound=dict(side=None,cross=None)
    v._base=dict(side=None,cross=None)
    v._held={}
    v._image={}
    v._section_preview=v.quick_preview_interval=v._refine_caption=None
    v.cross_detail="awaiting"
    v._schedule=Mock()
    v._empty=Mock()
    for key in ("range_var","state_var","src_var","count_var","frame_var","example_button","direction_button"):
        setattr(v,key,Mock())
    def set_interval(a,b,**_):
        v.current_interval=(a,b)
        v.current_section=None
    v.set_interval=set_interval
    return v


def cloud(is_preview=False):
    return SimpleNamespace(count=100, is_preview=is_preview, cache_hit=False,
        fingerprint="",alignment={"status":"fitted","quality":{"support_s":[0,8]}},
        overview=(np.arange(11.),np.arange(11.)),s_range=(-5.,15.),
        project_xyz=lambda x,y,z:(x+2,y+1,z-1))


class ViewerLoadingTests(unittest.TestCase):
    def test_quick_section_visible_before_full_and_discards_stale_results(self):
        v=ui()
        v.cloud=cloud()
        v.current_interval=(11,11.4)
        v._cache_msg="cache"
        v._canvas={"cross":Mock()}
        v._paint=lambda k,ppm,*_:v._image.update({k:ppm})
        def schedule(k,unused):
            v._seq[k]+=1
        v._schedule=schedule
        thin={"s":np.array([11.2]),"h":np.array([1.]),"u":np.array([2.])}
        # Identical-shaped data from the previous request cannot replace the current interval.
        v._events.put((("thin",1),{"u":np.array([99.])},None))
        v._events.put((("thin",2),thin,None))
        v._poll()
        self.assertIs(v._section_preview,thin)
        self.assertIsNone(v.current_section)
        base=(-2,2,-2,2)
        bitmap=("preview image",base,base,80,80,"section_preview")
        v._events.put((("cross",3),bitmap,None))
        v._poll()
        self.assertEqual(v.cross_detail,"section_preview")
        self.assertEqual(v.quick_preview_interval,(11,11.4))
        self.assertIn("预览",v.count_var.set.call_args.args[0])
        full={**thin,"id":np.array([42]),"x":np.array([3.])}
        v._events.put((("section",2),full,None))
        v._events.put((("thin",2),thin,None))
        v._events.put((("cross",3),bitmap,None))
        v._poll()
        self.assertIs(v.current_section,full)
        self.assertIsNone(v._section_preview)
        self.assertNotIn("cross",v._image)
        self.assertIn("cross",v._held)
        v._events.put((("cross",4),("full image",base,base,80,80,"full"),None))
        v._poll()
        self.assertEqual(v.cross_detail,"full")
        self.assertEqual(v._image["cross"],"full image")

    def test_preview_then_final_tracks_physical_location(self):
        v=ui()
        p=cloud(True)
        f=cloud()
        f.alignment={**p.alignment,"revision":2}
        v._events.put((("preview",4),p,None))
        v._poll()
        self.assertIs(v.cloud,p)
        self.assertIn("抽样",v.src_var.set.call_args.args[0])
        # While indexing, user has moved to 6-7. Final fitted coordinates at
        # the same source point are 2 units farther along.
        v.current_interval=(6.,7.)
        v.current_section={k:np.array([6.5]) for k in ("s","x","y","z")}
        v._events.put((("open",4),f,None))
        v._poll()
        self.assertEqual(v.current_interval,(8.,9.))
        self.assertIs(v.cloud,f)
        self.assertNotIn("抽样",v.src_var.set.call_args.args[0])

    def test_saved_interval_yields_to_user_navigation_during_preview(self):
        for how in ("direct","untouched","moved","read_pending"):
            with self.subTest(how=how):
                v=ui()
                ed=v.editor=Mock()
                ed.mode="browse"; ed.labels=None; ed.n=0
                ed.allow_leave.return_value=True
                ed.attach.return_value=(1.,2.)
                v.set_interval=Viewer.set_interval.__get__(v,Viewer)
                v.side_hint=v.width_var=Mock()
                v._frame_status=v._wait_for_section=v._show_interval=Mock()
                v._workers={"section":Mock(),"thin":Mock()}
                p=cloud(True); f=cloud()
                p.alignment=dict(status="fitted",kind="line",origin=[0.,0.],
                                 direction=[1.,0.],line=[0.,0.,0.,0.])
                f.alignment={**p.alignment,"revision":2}
                if how!="direct":
                    v._activate(p,True)
                    self.assertFalse(getattr(v,"_preview_navigated",False))
                if how in ("moved","read_pending"):
                    v.set_interval(6.,7.)
                    self.assertTrue(v._preview_navigated)
                    if how=="moved":
                        v.current_section={k:np.array([6.5]) for k in ("s","x","y","z")}
                v._activate(f,False)
                self.assertEqual(v.current_interval,(8.,9.) if how in ("moved","read_pending") else (1.,2.))

    def test_stale_preview_and_invalid_cloud_never_published_as_full(self):
        v=ui()
        v._events.put((("preview",3),cloud(True),None))
        v._poll()
        self.assertIsNone(v.cloud)
        v._events.put((("preview",4),cloud(True),None))
        v._events.put((("open",4),None,"invalid test source"))
        v._events.put((("section",2),{"s":np.array([12])},None))
        v._poll()
        self.assertIsNone(v.cloud)
        self.assertIsNone(v.current_section)
        self.assertEqual(v.last_error,"invalid test source")
        v.example_button.state.assert_called_with(["disabled"])

    def test_geometry_label_and_endpoint_warning(self):
        v=ui()
        v.cloud=cloud()
        v.current_interval=(1,2)
        v._frame_status()
        self.assertIn("垂直",v.frame_var.set.call_args.args[0])
        v.current_interval=(8,9)
        v._frame_status()
        self.assertIn("延伸",v.frame_var.set.call_args.args[0])
        v.cloud.alignment={"status":"fallback"}
        v._frame_status()
        self.assertIn("原高",v.frame_var.set.call_args.args[0])

    def test_landmark_transforms_from_original_xyz(self):
        c=cloud()
        c.fingerprint=LINE10_SHA256
        s,u,h0,h1=_demo_frame(c)
        dx,dy=_DEMO_D
        px=_DEMO_O[0]+5*dx+2.07*dy
        py=_DEMO_O[1]+5*dy-2.07*dx
        self.assertAlmostEqual(s,px+2)
        self.assertAlmostEqual(u,py+1)
        self.assertAlmostEqual(h0,.25)
        self.assertAlmostEqual(h1,.91)
        np.testing.assert_array_equal(_side_wall_mask({"x":np.array([px,_DEMO_O[0]]),
                                                      "y":np.array([py,_DEMO_O[1]])}),[True,False])

    def test_direction_dialog_uses_local_tangent_and_marks_preview(self):
        v=ui()
        v.cloud=cloud(True)
        v.cloud.alignment=dict(status="fitted",kind="line",method="三维直线",
                               direction=[1.,0.],origin=[0.,0.],line=[0.,0.,0.,.1],
                               quality={"support_s":[0.,12.]})
        v.current_interval=(4.8,5.2)
        with patch("src.viewer.messagebox.showinfo") as show:
            v.show_direction()
        msg=show.call_args.args[1]
        self.assertIn("0.99504, 0.00000, 0.09950",msg)
        self.assertIn("+5.71°",msg)
        self.assertIn("抽样",msg)

    def test_startup_preference_and_missing_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=root/"projects"
            target=root/"隧道数据.pts"
            self.assertEqual(_last_source(cfg),DEFAULT_SOURCE)
            target.write_text("1\n0 0 0 0\n")
            _remember_source(cfg,target)
            self.assertEqual(_last_source(cfg),target)
            target.unlink()
            self.assertEqual(_last_source(cfg),DEFAULT_SOURCE)
            (cfg/"viewer_settings.json").write_text("invalid")
            self.assertEqual(_last_source(cfg),DEFAULT_SOURCE)

    def test_first_start_waits_for_user_but_explicit_files_still_load(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "bundled.pts"
            v = ui()
            v.demo = False
            v._canvas = {"side": Mock(), "cross": Mock()}
            v._cancel_open = Mock()
            v.side_hint = Mock()
            v._workers = {"open": Mock()}
            with patch("src.viewer.DEFAULT_SOURCE", missing):
                v.load(missing)
                self.assertIn("Ctrl+O", v.state_var.set.call_args.args[0])
                v._workers["open"].put.assert_not_called()
                v.load(Path(folder) / "other.pts")
                v._workers["open"].put.assert_called_once()


if __name__=="__main__":
    unittest.main()
