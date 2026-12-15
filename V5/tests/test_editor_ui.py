"""Exercise annotation state transitions without native mouse or window access."""
import tempfile
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.editor_ui import Editor, OPS, CLASSES
from src.annotations import AnnotationStore
from src.viewer import Viewer


class Var:
    def __init__(self,v=None): self.v=v
    def get(self): return self.v
    def set(self,v): self.v=v


class EditorTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        e=self.e=Editor.__new__(Editor)
        e.root=tmp.name
        e.part=dict(s=np.array([2.1,2.2,2.3]),u=np.array([0.,1.,2.]),h=np.array([0.,1.,2.]),
                    id=np.array([48,22,7],dtype=np.uint32))
        e.store=AnnotationStore(tmp.name,"1"*64,50)
        e.v=SimpleNamespace(root=Mock(),cloud=SimpleNamespace(is_preview=False),_canvas={},_example=False,
                            current_interval=(2.,2.4),current_section=e.part,cross_detail="full",
                            _bound={"cross":(-4.,4.,-3.,3.)},_schedule=Mock())
        e.mode="pipe"; e.store_error=""; e.paint_bounds={}
        e.candidate=e.labels=e.drag=None; e.history=[]; e.rects={}; e.n=0
        e.op_var=Var(OPS["replace"]); e.category_var=Var(CLASSES[1]); e.hint=Var(); e.stats=Var()
        e.commit_button=e.clear_button=e.undo_button=e.save_button=Mock()

    def test_refine_undo_commit_save_restore(self):
        e=self.e
        e.accept_mask(np.array([True,True,False]))
        e.set_op("subtract")
        e.accept_mask(np.array([False,True,False]))
        self.assertEqual(e.n,1)
        self.assertTrue(e.undo())
        self.assertEqual(e.n,2)
        self.assertTrue(e.commit())
        np.testing.assert_array_equal(e.store.get(e.part["id"]),[1,1,0])
        self.assertTrue(e.save())
        other=AnnotationStore(e.root,"1"*64,50)
        self.assertEqual(tuple(other.interval),(2,2.4))
        np.testing.assert_array_equal(other.get(e.part["id"]),[1,1,0])
        self.assertTrue(e.undo())
        np.testing.assert_array_equal(e.store.get(e.part["id"]),0)
        self.assertTrue(e.store.dirty)

    def test_preview_or_stale_section_cannot_commit(self):
        e=self.e
        e.accept_mask(np.ones(3,dtype=bool))
        e.v.cross_detail="section_preview"
        self.assertFalse(e.commit())
        e.v.cross_detail="full"; e.v.current_section=dict(e.part)
        self.assertFalse(e.commit())
        e.v.current_section=e.part; e.v.cloud.is_preview=True
        self.assertFalse(e.commit())
        self.assertFalse(e.store.dirty)

    def test_unsaved_labels_and_unconfirmed_preview_guards(self):
        e=self.e
        e.accept_mask(np.array([True,False,False]))
        with patch("src.editor_ui.messagebox.askyesno",return_value=False):
            self.assertFalse(e.allow_leave())
            self.assertFalse(e.allow_close())
        e.commit()
        with patch("src.editor_ui.messagebox.askyesnocancel",return_value=None):
            self.assertFalse(e.allow_close())
        with patch("src.editor_ui.messagebox.askyesnocancel",return_value=True):
            self.assertTrue(e.allow_close())
        self.assertFalse(e.store.dirty)

    def test_close_cancels_only_own_tcl_timers_after_guard(self):
        # Use real Tcl after IDs without opening a window or requiring a screen.
        interp=tk.Tcl()
        obj=Viewer.__new__(Viewer)
        obj.root=Mock()
        obj.root.after_cancel=interp.after_cancel
        obj.editor=Mock()
        obj.editor.allow_close.side_effect=[False,True]
        obj._closed=False
        obj._cancel_open=Mock()
        worker=Mock()
        obj._workers={"open":worker}
        obj._poll_timer=interp.after(60000,lambda:None)
        obj._after={k:interp.after(60000,lambda:None) for k in ("side","cross")}
        other=interp.after(60000,lambda:None)
        self.addCleanup(interp.after_cancel,other)
        obj.close()
        self.assertFalse(obj._closed)
        self.assertEqual(len(interp.tk.call("after","info")),4)
        obj.close()
        obj.close()
        self.assertIsNone(obj._poll_timer)
        self.assertFalse(obj._after)
        self.assertEqual(tuple(interp.tk.call("after","info")),(other,))
        obj.root.destroy.assert_called_once()
        worker.close.assert_called_once()


if __name__=="__main__":
    unittest.main()
