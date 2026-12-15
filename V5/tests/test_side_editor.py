"""Wall detail selection, preview lifecycle and original-label isolation."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.annotations import AnnotationStore
from src.editor_ui import CLASSES, OPS, Editor


class Variable:
    def __init__(self,value=None): self.value=value
    def get(self): return self.value
    def set(self,value): self.value=value


class SideEditorTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        e=self.e=Editor.__new__(Editor)
        p=e.part={"s":np.array([4.1,4.1,4.1,4.1,4.1,4.1]),
                  "u":np.array([-2.,2.,2.12,1.4,.1,2.]),
                  "h":np.array([.2,.2,.2,.2,.2,1.]),
                  "id":np.array([10,16,23,32,48,52],dtype=np.uint32)}
        e.v=SimpleNamespace(root=Mock(),cloud=SimpleNamespace(is_preview=False),
                            _example=False,side_mode="custom",_canvas={"side":Mock(),"cross":Mock()},
                            _bound={"side":(4.,4.4,-2.,2.),"cross":(-4.,4.,-2.,2.)},_base={},
                            current_section=p,current_interval=(4.,4.4),cross_detail="full",_schedule=Mock())
        # Only points within both transverse and height limits are in the side plot.
        e.v.view_side_mask=lambda part: (part["u"]>=1.9)&(part["u"]<=2.2)&(part["h"]<=.4)
        e.store=AnnotationStore(temp.name,"f"*64,60)
        e.candidate=e.drag=e.labels=None; e.rects={}; e.n=0; e.history=[]
        e.store_error="";e.paint_bounds=dict(e.v._bound);e.mode="box"
        e.op_var=Variable(OPS["replace"]); e.category_var=Variable(CLASSES[1]); e.mode_var=Variable()
        e.hint=Variable();e.stats=Variable()
        e.commit_button=e.clear_button=e.undo_button=e.save_button=Mock()
        e.pixels=lambda k:(500,380)
        e._axis_world=lambda k,x,y: (5.,3.) if k=="side" else (4.,3.)

    def finish(self,k,low):
        e=self.e
        e.drag=(k,60,23,low,e.v._bound[k],e.part)
        e.finish(k,SimpleNamespace(x=140,y=110))

    def test_two_wide_boxes_and_circle_cannot_select_hidden_wall_or_height(self):
        e=self.e
        self.finish("side",(3.,-2.))
        self.finish("cross",(-4.,-2.))
        np.testing.assert_array_equal(e.candidate,[0,1,1,0,0,0])
        self.assertTrue(e.commit())
        np.testing.assert_array_equal(e.store.get(e.part["id"]),[0,1,1,0,0,0])
        # A deliberately oversized circle covers the opposite wall geometrically.
        e.mode="pipe";self.finish("cross",(0.,0.))
        np.testing.assert_array_equal(e.candidate,[0,1,1,0,0,0])
        e.set_op("subtract");self.finish("cross",(0.,0.))
        self.assertEqual(e.n,0)
        self.assertTrue(e.undo())
        self.assertEqual(e.n,2)

    def test_switch_guard_preserves_on_cancel_and_never_changes_labels(self):
        e=self.e
        e.store.assign([10],2)
        e.accept_mask(np.ones(6,dtype=bool))
        self.finish("side",(3.,-2.))
        with patch("src.editor_ui.messagebox.askyesno",return_value=False):
            self.assertFalse(e.before_side_change())
        self.assertIn("side",e.rects); self.assertEqual(e.n,2)
        self.assertFalse(e.commit())  # A half-finished gesture blocks the old selection.
        self.assertTrue(e.undo())
        self.assertFalse(e.rects); self.assertEqual(e.n,2)
        self.assertEqual(e.store.get([10])[0], 2)
        self.assertTrue(e.commit())
        e.accept_mask(np.ones(6,dtype=bool))
        with patch("src.editor_ui.messagebox.askyesno",return_value=True):
            self.assertTrue(e.before_side_change())
        self.assertIsNone(e.candidate)
        self.assertFalse(e.history or e.rects or e.paint_bounds)
        self.assertTrue(e.store.can_undo)
        np.testing.assert_array_equal(e.store.get(e.part["id"]),[2,1,1,0,0,0])

    def test_cannot_commit_invisible_old_candidate_if_state_changes(self):
        e=self.e
        e.accept_mask(np.ones(6,dtype=bool))
        e.v.view_side_mask=lambda p: p["u"]<0
        self.assertFalse(e.commit()); self.assertFalse(e.store.dirty)
        e.v.view_side_mask=lambda p: np.ones(len(p)-1,dtype=bool)
        with self.assertRaises(ValueError): e.commit()

    def test_inspecting_a_wall_then_editing_preserves_zoom(self):
        e=self.e
        e.mode="browse";previous=e.v._bound["side"]
        e.set_mode("box")
        self.assertEqual(e.v._bound["side"],previous)
        e.set_mode("browse")
        self.assertEqual(e.v._bound["side"],previous)


if __name__=="__main__":
    unittest.main()
