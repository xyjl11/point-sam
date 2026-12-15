"""Point-SAM handoff, navigation races and protection of the annotator state."""
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.sam_controls import _Pending
from src.viewer import Viewer, _side_wall_mask


class SamControlsTest(unittest.TestCase):
    def setUp(self):
        v = self.v = Viewer.__new__(Viewer)
        v.root = Mock()
        v._closed = False
        v._events = queue.Queue()
        v._seq = dict(open=2, section=4, sam=0)
        v.current_interval = (7., 7.2)
        v.source = Path("new source.pts")
        v.cloud = SimpleNamespace(is_preview=False, fingerprint="e"*64, alignment={"quality":{"median_section_width":4}})
        v.current_section = dict(s=np.array([7.,7.1,7.12,7.2]), u=np.array([-1.8,-.5,1.75,2.]),
                                 h=np.array([0.,.2,.1,1.]), x=np.arange(4.), y=np.arange(4.), id=np.array([380,5,56,27]))
        v.side_mode, v.side_region, v._example = "custom", (1.,2.,-.3,.3), False
        v.editor = Mock()
        v.editor.mode = "browse"
        v._workers = {"sam":Mock()}
        v.state_var, v.sam_button = Mock(), Mock()
        self.proc = Mock()
        self.proc.poll.return_value = None
        self.path = Path("snapshot under lab.npz")
        for key in ("write_snapshot","launch_trial","discard_snapshot"):
            p = patch("src.sam_bridge."+key)
            setattr(self,key,p.start()); self.addCleanup(p.stop)
        self.launch_trial.return_value = self.proc
        self.write_snapshot.return_value = self.path
        self.channel=Path("test-return-channel")
        for key in ("open_channel","pending_request","release_channel","close_channel"):
            p=patch("src.sam_return."+key)
            setattr(self,key,p.start());self.addCleanup(p.stop)
        self.open_channel.return_value=self.channel
        self.pending_request.return_value=None

    def queued(self):
        return self.v._workers["sam"].put.call_args.args

    def finish(self, tag, run):
        try:
            value=run()
            self.v._events.put((tag,value,None))
        except Exception as exc:
            self.v._events.put((tag,None,str(exc)))
        self.v._poll()

    def test_current_selection_only_pending_then_click_deduplicates(self):
        v=self.v
        self.assertTrue(v.open_sam_trial())
        self.assertFalse(v.open_sam_trial())
        self.write_snapshot.assert_not_called()
        self.finish(*self.queued())
        self.assertIs(self.write_snapshot.call_args.args[0],v.current_section)
        np.testing.assert_array_equal(self.write_snapshot.call_args.args[1],[False,False,True,False])
        self.assertEqual(self.write_snapshot.call_args.kwargs,dict(
            source_path=v.source, source_sha256=v.cloud.fingerprint,
            interval=v.current_interval, mode="custom", bounds=v.side_region))
        self.launch_trial.assert_called_once_with(self.path,return_dir=self.channel)
        self.assertFalse(v.open_sam_trial())
        self.proc.poll.return_value=0
        self.assertTrue(v.open_sam_trial())
        self.v.editor.assert_not_called()
        self.v.editor.commit.assert_not_called()
        self.v.editor.save.assert_not_called()

    def test_snapshot_rejected_after_mode_change_or_after_file_change(self):
        v=self.v
        v.open_sam_trial()
        tag,run=self.queued()
        run()  # File finished, worker notification still queued.
        v.side_region=(.3,2.5,.9,2.)
        v._events.put((tag,None,None))
        v._poll()
        self.launch_trial.assert_not_called()
        self.discard_snapshot.assert_called_once_with(self.path)
        v.open_sam_trial()
        tag,run=self.queued()
        v._seq["open"]+=1;v.source=Path("other.pts")
        v._sync_sam()
        self.finish(tag,run)
        self.assertEqual(self.write_snapshot.call_count,1)
        self.launch_trial.assert_not_called()

    def test_preview_loading_picking_empty_and_closed_do_not_launch(self):
        v=self.v
        original=v.current_section
        for attr,value in (("current_section",None), ("current_section",{"s":[]}),
                            ("_closed",True), ("_picking_band",True), ("current_interval",None)):
            old=getattr(v,attr,None)
            setattr(v,attr,value)
            self.assertFalse(v.open_sam_trial(),attr)
            setattr(v,attr,old)
        v.cloud.is_preview=True
        v.current_section=original
        self.assertFalse(v.open_sam_trial())
        self.v._workers["sam"].put.assert_not_called()

    def test_overview_left_right_and_demo_use_same_full_points_as_side_view(self):
        v=self.v
        for mode in ("overview","left","right","example"):
            with self.subTest(mode=mode):
                v.side_mode=mode;v._example=(mode=="example")
                self.assertTrue(v.open_sam_trial())
                self.finish(*self.queued())
                args,kw=self.write_snapshot.call_args
                if mode=="overview":
                    self.assertEqual(kw["mode"],"section")
                    self.assertIsNone(args[1]);self.assertIsNone(kw["bounds"])
                elif mode=="example":
                    np.testing.assert_array_equal(args[1],_side_wall_mask(v.current_section))
                else:
                    np.testing.assert_array_equal(args[1],v.view_side_mask(v.current_section))
                    self.assertEqual(kw["bounds"][0:2],(1.,np.inf) if mode=="left" else (-np.inf,-1.))

    def test_worker_or_launch_failure_leaves_main_window_available(self):
        v=self.v
        self.write_snapshot.side_effect=ValueError("请缩短区段")
        v.open_sam_trial();self.finish(*self.queued())
        self.assertIn("缩短区段",v.state_var.set.call_args.args[0])
        self.launch_trial.assert_not_called()
        self.write_snapshot.side_effect=None
        self.launch_trial.side_effect=FileNotFoundError("独立环境未找到")
        v.open_sam_trial();self.finish(*self.queued())
        self.assertIn("独立环境未找到",v.state_var.set.call_args.args[0])
        self.discard_snapshot.assert_called_once_with(self.path)
        self.assertTrue(v.open_sam_trial())

    def test_child_failure_reports_its_own_log_without_closing_main(self):
        v=self.v
        v.open_sam_trial();self.finish(*self.queued())
        self.proc.poll.return_value=2
        v._poll_sam_windows(force=True)
        self.assertIn(str(self.path.with_suffix(".log")),v.state_var.set.call_args.args[0])
        self.assertFalse(v._closed)
        self.assertTrue(v.open_sam_trial())

    def test_user_ready_message_from_child_log_keeps_underlying_trace_out_of_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.path=Path(tmp)/"roi.npz";self.write_snapshot.return_value=self.path
            self.v.open_sam_trial();self.finish(*self.queued())
            log=self.path.with_suffix(".log")
            log.write_text("irrelevant traceback\n"*260+"试验未启动 · 内存不足，请缩小壁带。"+"测"*280+"\n",
                           encoding="utf-8")
            self.proc.poll.return_value=2
            self.v._poll_sam_windows(force=True)
            text=self.v.state_var.set.call_args.args[0]
            self.assertIn("内存不足，请缩小壁带",text)
            self.assertIn(str(log),text)
            self.assertNotIn("traceback",text)
            self.assertLess(len(text),240+len(str(log)))

    def test_locked_unpublished_snapshot_on_navigation_does_not_stop_tk_poll(self):
        v=self.v
        self.discard_snapshot.side_effect=PermissionError("file in use")
        v.open_sam_trial()
        tag,run=self.queued()
        run()
        # Simulate a wall change between worker publication and Tk delivery.
        v.side_region=(.3,2.5,.9,2.)
        v._events.put((tag,None,None))
        v._poll()
        self.launch_trial.assert_not_called()
        v.root.after.assert_called_with(12,v._poll)
        v._poll()
        self.assertIn(str(self.path),v.sam_last_cleanup_warning)
        self.assertIn("清理",v.state_var.set.call_args.args[0])
        self.assertTrue(v.open_sam_trial())

    def test_locked_snapshot_does_not_mask_launch_error_or_stop_tk_poll(self):
        v=self.v
        self.launch_trial.side_effect=FileNotFoundError("缺少试验解释器")
        self.discard_snapshot.side_effect=PermissionError("file in use")
        v.open_sam_trial();self.finish(*self.queued())
        text=v.state_var.set.call_args.args[0]
        self.assertIn("缺少试验解释器",text)
        self.assertIn(str(self.path),text)
        self.assertIn("清理",text)
        v.root.after.assert_called_with(12,v._poll)
        self.assertTrue(v.open_sam_trial())

    def test_close_or_navigation_while_writer_is_running_discards_new_file(self):
        entered,done=threading.Event(),threading.Event()
        req=_Pending("before",self.discard_snapshot)
        def build():
            entered.set()
            done.wait(timeout=2)
            return self.path
        worker=threading.Thread(target=req.prepare,args=(build,))
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=2))
            req.cancel()
        finally:
            done.set();worker.join(timeout=2)
        self.assertIsNone(req.take())
        self.discard_snapshot.assert_called_once_with(self.path)
