"""Export UI state, including cooperative exit and edits during a background task."""
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.annotations import AnnotationStore
from src.export_ui import ExportPanel


class UIValue:
    def __init__(self):
        self.value = ""
        self.thread = threading.current_thread()

    def set(self, value):
        assert self.thread is threading.current_thread(), "widget updated outside Tk thread"
        self.value = value


class TestExportPanel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.store = AnnotationStore(self.tmp, "a"*64, 4)
        source = self.tmp/"原.pTs"
        viewer = SimpleNamespace(source=source, export_root=self.tmp/"CSV",
                                 cloud=SimpleNamespace(is_preview=False, fingerprint=self.store.fingerprint, count=4))
        self.p = p = ExportPanel.__new__(ExportPanel)
        p.editor = SimpleNamespace(v=viewer, store=self.store, n=2)
        p._closed = p.busy = False
        p.last_result = p._events = p._stop = None
        p.status = UIValue()
        p.path = UIValue()
        p.frame, p.result_row, p.dismiss_button = Mock(), Mock(), Mock()
        p.cancel_button, p.button = Mock(), Mock()
        p.progress = MockProgress()

    def wait(self, test):
        until = time.monotonic()+4
        while not test():
            self.assertLess(time.monotonic(),until,"worker did not finish")
            self.p.poll()
            time.sleep(.003)

    def test_preview_mismatched_source_and_yellow_only_do_not_export(self):
        p = self.p
        with patch("src.export_csv.export_labeled_points") as backend:
            p.editor.v.cloud.is_preview = True
            p.refresh()
            p.button.state.assert_called_with(["disabled"])
            self.assertFalse(p.start())
            p.editor.v.cloud.is_preview = False
            p.editor.v.cloud.fingerprint = "b"*64
            self.assertFalse(p.start())
            p.editor.v.cloud.fingerprint = self.store.fingerprint
            self.assertFalse(p.start())
            self.assertIn("黄色候选",p.status.value)
            backend.assert_not_called()

    def test_snapshot_source_and_path_are_fixed_during_edits_and_switch(self):
        p, s = self.p, self.store
        s.assign([1,4],3)
        go = threading.Event()
        entered = threading.Event()
        seen = {}
        original_source = p.editor.v.source
        expected = SimpleNamespace(count=2, class_counts={1:0,2:0,3:2,4:0,5:0,6:0,7:0}, csv_path=self.tmp/"已标.csv",
                                   directory=self.tmp)

        def backend(source, labels, fingerprint, count, destination, *, progress, cancelled):
            progress(.25, "正在核对")
            entered.set()
            if not go.wait(3): raise RuntimeError("test timed out")
            seen.update(source=source, labels=labels.tolist(), fingerprint=fingerprint, count=count,
                        destination=destination, stopped=cancelled())
            return expected

        with patch("src.export_csv.export_labeled_points", side_effect=backend):
            try:
                self.assertTrue(p.start())
                self.assertTrue(entered.wait(2))
                p.poll()
                self.assertIn("25%",p.status.value)
                self.assertFalse(p.start())
                s.assign([1,2],1)
                p.editor.v.source=self.tmp/"另一份.pts"
                p.editor.store=None
                p.refresh()
            finally:
                go.set()
            self.wait(lambda: not p.busy)
        self.assertIs(p.last_result,expected)
        self.assertEqual(p.path.value,str(expected.csv_path))
        self.assertEqual(seen,dict(source=original_source, labels=[3,0,0,3], fingerprint="a"*64,
                                   count=4, destination=self.tmp/"CSV",stopped=False))
        self.assertTrue(s.dirty)
        self.assertIn("箱柜 2",p.status.value)
        self.assertIn("衬砌 0",p.status.value)
        self.assertIn("轨道 0",p.status.value)

    def test_cancel_and_failure_leave_labels_and_engine_usable(self):
        p = self.p
        self.store.assign([1],1)
        def backend(*args, progress, cancelled):
            until = time.monotonic()+2
            while not cancelled() and time.monotonic()<until:
                time.sleep(.002)
            if not cancelled(): raise AssertionError("cancellation was not forwarded")
            raise InterruptedError("stop")

        with patch("src.export_csv.export_labeled_points",side_effect=backend):
            self.assertTrue(p.start())
            p.cancel()
            self.wait(lambda: not p.busy)
        self.assertIsNone(p.last_result)
        self.assertIn("已取消",p.status.value)
        with patch("src.export_csv.export_labeled_points",side_effect=ValueError("指纹不一致")):
            self.assertTrue(p.start())
            self.wait(lambda: not p.busy)
        self.assertIn("指纹不一致",p.status.value)
        self.assertTrue(self.store.dirty)
        self.assertEqual(self.store.get([1]).item(),1)

    def test_close_requests_cleanup_without_callbacks_to_destroyed_widgets(self):
        p = self.p
        self.store.assign([2],2)
        stopped = threading.Event()
        def backend(*args, progress, cancelled):
            until = time.monotonic()+2
            while not cancelled() and time.monotonic()<until:
                time.sleep(.002)
            if cancelled(): stopped.set()
            raise InterruptedError()
        with patch("src.export_csv.export_labeled_points",side_effect=backend):
            self.assertTrue(p.start())
            p.shutdown()
            self.assertTrue(stopped.wait(2))
            p._events=Mock()
            p._events.get_nowait.side_effect=queue.Empty()
            p.poll()
            p._events.get_nowait.assert_not_called()


class MockProgress(dict):
    def pack(self, **kwargs): pass
    def pack_forget(self): pass


if __name__=="__main__":
    unittest.main()
