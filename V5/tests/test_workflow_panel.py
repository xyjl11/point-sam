"""Headless checks for the task filters, navigation and comparison controls."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src.compare import A_ONLY, B_ONLY, COMMON, CompareDialog, Comparison
from src.workflow import Workflow, _actions, _next_pending, _task_matches


def task(key,status,kind=1,doubt=False):
    return dict(id=key,name="样段 "+key,category=kind,status=status,operator="甲",reviewer="Lee",
                doubt={"count":1} if doubt else None,points={"count":4})


class TaskPanelTest(TestCase):
    def setUp(self):
        self.rows=[task("A","待复核"),task("B","退回"),task("C","待复核",6),
                   task("D","通过"),task("E","标注中",2,True)]

    def test_matching_is_an_intersection_and_does_not_edit_tasks(self):
        def ids(state="全部状态",category="全部类别",phrase=""):
            return [t["id"] for t in self.rows if _task_matches(t,state,category,phrase)]
        self.assertEqual(ids("待复核"),["A","C"])
        self.assertEqual(ids("待复核","轨枕","lee"),["C"])
        self.assertEqual(ids("有疑问"),["E"])
        self.assertEqual(ids("通过","管线","甲"),["D"])
        self.assertEqual(ids(phrase="样段 b"),["B"])
        self.assertEqual(ids("待复核","箱柜"),[])
        self.assertEqual(ids(),list("ABCDE"))

    def test_pending_navigation_wraps_and_obeys_the_visible_order(self):
        self.assertEqual(_next_pending(self.rows,None),"A")
        self.assertEqual(_next_pending(self.rows,"A"),"C")
        self.assertEqual(_next_pending(self.rows,"C"),"A")
        self.assertEqual(_next_pending(self.rows[1:],"A"),"C")
        self.assertIsNone(_next_pending([],None))
        self.assertIsNone(_next_pending(self.rows[3:],"D"))
        self.assertEqual([t["status"] for t in self.rows],["待复核","退回","待复核","通过","标注中"])

    def test_approval_restricted_to_one_unquestioned_pending_task(self):
        pending,returned,other,approved,questioned=self.rows
        self.assertIn("通过",_actions([pending]))
        self.assertIn("送审",_actions([returned]))
        self.assertNotIn("通过",_actions([returned]))
        self.assertEqual(_actions([approved]),{"试标","退回","定位"})
        self.assertIn("处理",_actions([questioned]))
        self.assertNotIn("送审",_actions([questioned]))
        self.assertFalse(_actions([pending,other]))
        self.assertEqual(_actions([pending,approved]),{"试标"})
        self.assertFalse(_actions([]))

    def test_next_only_locates_and_preserves_unfinished_work(self):
        w=Workflow.__new__(Workflow)
        w._visible={item["id"]:item for item in self.rows}
        w.tree=Mock()
        w.tree.selection.return_value=("A",)
        w.load_item=Mock()
        w.ed=SimpleNamespace(n=3,rects={},drag=None)
        with self.assertRaises(ValueError):
            w._next_review()
        w.tree.selection_set.assert_not_called()
        w.load_item.assert_not_called()
        w.ed.n=0
        w._next_review()
        w.tree.selection_set.assert_called_once_with("C")
        w.load_item.assert_called_once_with()

    def test_cancel_reviewer_entry_never_saves_or_locks(self):
        w=Workflow.__new__(Workflow)
        w.window=Mock()
        w._ready=Mock()
        w._selected=Mock(return_value=self.rows[0])
        w._task_ids=Mock(return_value=[1,2,3,4])
        w._write=Mock()
        store=Mock()
        w.ed=SimpleNamespace(store=store)
        w.v=SimpleNamespace(cloud=SimpleNamespace(is_preview=False))
        w.reviewer=Mock()
        w.reviewer.get.return_value=" "
        with patch("src.workflow.simpledialog.askstring",return_value=None):
            w.act("通过")
        w._write.assert_not_called()
        store.approve.assert_not_called()


class ComparisonPanelTest(TestCase):
    def test_group_shortcuts_keep_frozen_sets_and_disable_empty_actions(self):
        dlg=CompareDialog.__new__(CompareDialog)
        part={"s":np.array([.02,.03,.07,.99]),"id":np.arange(1,5)}
        dlg.diff=Comparison(part,(0.,1.),np.array([1,1,0,0],bool),np.array([1,0,1,0],bool))
        dlg.slice=Mock()
        dlg.slice.current.return_value=0
        dlg._locate=Mock()
        dlg._adjust=[Mock() for _ in range(3)]
        dlg.status=Mock()
        class Value:
            def set(self,value): self.value=value
            def get(self): return self.value
        dlg.checks={i:(Value(),Value()) for i in (COMMON,A_ONLY,B_ONLY)}
        before=dlg.diff.codes.copy()
        dlg._choose([COMMON,A_ONLY,B_ONLY])
        self.assertIn("3 点",dlg.status.set.call_args.args[0])
        dlg._choose([A_ONLY,B_ONLY])
        self.assertIn("2 点",dlg.status.set.call_args.args[0])
        self.assertEqual(dlg.enabled,[A_ONLY,B_ONLY])
        dlg.slice.current.return_value=3
        dlg.describe()
        for b in [dlg._locate,*dlg._adjust]:
            self.assertEqual(b.state.call_args.args[0],["disabled"])
        np.testing.assert_array_equal(dlg.diff.codes,before)
