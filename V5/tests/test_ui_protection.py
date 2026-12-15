"""Click-boundary regressions from the V2 review, plus exact saved RTC360 masks."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.annotations import AnnotationStore, SaveConflict
from src.compare import A_ONLY, B_ONLY, COMMON, Comparison
from src.selection import circle_mask, SELECTION_COLOR, CONFLICT_COLOR

if __package__:
    from . import test_editor_ui as editor_fixture
else:
    import test_editor_ui as editor_fixture


class ProtectedEditTests(unittest.TestCase):
    def setUp(self):
        editor_fixture.EditorTest.setUp(self)
        e = self.e
        e.mode = "box"
        e.mode_var = editor_fixture.Var()
        e._future = []
        e.v.workflow = SimpleNamespace(locked=lambda ids: np.zeros(ids.shape, bool),
                                       changed=Mock(), saved=Mock())

    def test_first_undo_only_removes_incomplete_drag_or_rectangle(self):
        e = self.e
        e.store.assign([45], 2, interval=(1.,1.4))
        e.rects["side"] = (2.,2.3,-1.,1.)
        self.assertTrue(e.undo())
        self.assertFalse(e.rects)
        np.testing.assert_array_equal(e.store.get([45]), [2])
        e.accept_mask(np.array([True,True,False]))
        e.set_op("subtract")
        e.drag = ("side", 0., 0.)
        self.assertFalse(e.commit())
        self.assertTrue(e.undo())
        self.assertFalse(e.drag)
        e.rects["side"] = (2.,2.15,-1.,.5)
        self.assertFalse(e.commit())
        self.assertTrue(e.undo())
        self.assertEqual(e.n, 2)
        np.testing.assert_array_equal(e.store.get([45,48,22]), [2,0,0])
        e.v._picking_band = True
        e.v._cancel_pick = Mock()
        self.assertFalse(e.commit())
        self.assertTrue(e.undo())
        self.assertEqual(e.n, 2)
        e.v._cancel_pick.assert_called_once()
        np.testing.assert_array_equal(e.store.get([45,48,22]), [2,0,0])

    def test_selection_exhaustion_cannot_drop_prior_commits(self):
        e = self.e
        e.store.assign([45], 1)
        for i in range(13):
            e.accept_mask(np.array([i%2==0, True, False]))
        last = e.candidate
        for _ in range(8):
            self.assertTrue(e.undo())
        self.assertFalse(e.undo())
        self.assertEqual(e.store.get([45])[0], 1)
        for _ in range(8):
            self.assertTrue(e.redo())
        self.assertIs(e.candidate, last)
        e.undo()
        e.accept_mask(np.array([False,False,True]))
        self.assertFalse(e.redo())
        e.clear()
        self.assertTrue(e.undo())
        self.assertEqual(e.store.get([45])[0], 0)

    def test_no_silent_overwrite_and_no_unlock_by_redo(self):
        e = self.e
        e.store.assign([48],2)
        e.v.workflow.locked = lambda ids:ids==7
        e.accept_mask(np.ones(3,bool))
        self.assertTrue(e.commit())
        np.testing.assert_array_equal(e.store.get([48,22,7]), [2,1,0])
        e.v.workflow.changed.assert_called_once()
        self.assertTrue(e.save())
        e.v.workflow.saved.assert_called_once()
        self.assertTrue(e.undo())
        self.assertTrue(e.store.dirty)
        e.v.workflow.locked = lambda ids:ids==22
        self.assertFalse(e.redo())
        np.testing.assert_array_equal(e.store.get([48,22,7]), [2,0,0])
        e.v.workflow.locked = lambda ids:ids==7
        self.assertTrue(e.redo())
        self.assertFalse(e.store.dirty)
        e.v.workflow.locked = lambda ids:ids==22
        self.assertFalse(e.undo())
        np.testing.assert_array_equal(e.store.get([48,22,7]), [2,1,0])

    def test_explicit_change_only_rewrites_unlocked_other_classes(self):
        e = self.e
        e.store.assign([48,7],2)
        e.v.workflow.locked = lambda ids:ids==7
        e.accept_mask(np.ones(3,bool))
        with patch("src.editor_ui.messagebox.askyesno", return_value=False):
            self.assertFalse(e.commit(overwrite=True))
        self.assertEqual(e.n,3)
        with patch("src.editor_ui.messagebox.askyesno", return_value=True):
            self.assertTrue(e.commit(overwrite=True))
        np.testing.assert_array_equal(e.store.get([48,22,7]),[1,0,2])
        e.set_class(0)
        e.accept_mask(np.ones(3,bool))
        with patch("src.editor_ui.messagebox.askyesno", return_value=False):
            self.assertFalse(e.commit())
        with patch("src.editor_ui.messagebox.askyesno", return_value=True):
            self.assertTrue(e.commit())
        np.testing.assert_array_equal(e.store.get([48,22,7]),[0,0,2])

    def test_overlay_target_switch_marks_conflicting_points_without_writes(self):
        e = self.e
        e.store.assign([48],2)
        e.store.assign([22],1)
        e._read_labels()
        e.accept_mask(np.ones(3, bool))
        base = b"P6\n3 3\n255\n" + bytes(27)
        pink = bytes.fromhex(CONFLICT_COLOR[1:])
        yellow = bytes.fromhex(SELECTION_COLOR[1:])
        for target,expected in ((1,[pink,yellow,yellow]),(2,[yellow,pink,yellow]),
                                (0,[pink,pink,yellow])):
            e.v._schedule.reset_mock()
            e.set_class(target)
            self.assertEqual(e.v._schedule.call_count,2)
            frame = e.draw_overlay(base,e.overlay_snapshot(),"cross",3,3,(0.,2.,0.,2.))
            data = frame[-27:]
            self.assertEqual([data[18:21],data[12:15],data[6:9]], expected)
        np.testing.assert_array_equal(e.store.get([48,22,7]),[2,1,0])

    def test_lock_change_during_prompt_aborts(self):
        e = self.e
        e.store.assign([7],3)
        e.accept_mask(np.ones(3,bool))
        def lock(*a, **kw):
            e.v.workflow.locked = lambda ids:ids==7
            return True
        with patch("src.editor_ui.messagebox.askyesno",side_effect=lock):
            self.assertFalse(e.commit(overwrite=True))
        np.testing.assert_array_equal(e.store.get([48,22,7]),[0,0,3])

    def test_disk_generation_conflict_at_commit(self):
        e = self.e
        e.store.save()
        e.accept_mask(np.ones(3,bool))
        newer = AnnotationStore(e.root,e.store.fingerprint,50)
        newer.assign([48],2)
        newer.save()
        with self.assertRaises(SaveConflict):
            e.store.assert_current_generation()
        self.assertFalse(e.commit())
        self.assertFalse(e.store.dirty)
        self.assertEqual(e.n,3)

    def test_redo_reuses_version_and_breaks_on_new_branch(self):
        store = self.e.store
        store.assign([1,2],2)
        store.assign([2,3],1, (4.,4.4))
        store.save()
        self.assertTrue(store.generation)
        token = store.revision
        entry = store.history_info()
        entry["ids"][:] = 0
        self.assertEqual(store.undo(),2)
        self.assertTrue(store.can_redo)
        self.assertEqual(store.history_info(True)["interval"],(4.,4.4))
        self.assertEqual(store.undo(),2)
        self.assertEqual(store.redo(),2)
        self.assertEqual(store.redo(),2)
        self.assertEqual(token,store.revision)
        self.assertFalse(store.dirty)
        np.testing.assert_array_equal(store.get([1,2,3]),[2,1,1])
        store.undo()
        store.assign([1],2)  # no-op
        self.assertTrue(store.can_redo)
        store.assign([3],3)
        self.assertFalse(store.can_redo)
        self.assertTrue(store.dirty)

    def test_cross_interval_undo_requires_confirmation_and_locates(self):
        e = self.e
        e.store.assign([45],2,(0.,.4))
        e.v.set_interval = Mock()
        with patch("src.editor_ui.messagebox.askyesno",return_value=False):
            self.assertFalse(e.undo())
        self.assertEqual(e.store.get([45])[0],2)
        with patch("src.editor_ui.messagebox.askyesno",return_value=True):
            self.assertTrue(e.undo())
        e.v.set_interval.assert_called_once_with(0.,.4)
        self.assertEqual(e.store.get([45])[0],0)

    def test_batch_undo_and_redo_warn_even_at_first_segment(self):
        e=self.e
        e.v.set_interval=Mock()
        e.store.assign([45,48],1,(2.,3.),segments=[(2.,2.4),(2.6,3.)])
        with patch("src.editor_ui.messagebox.askyesno",return_value=False) as ask:
            self.assertFalse(e.undo())
            self.assertIn("整批 2 段",ask.call_args.args[1])
            self.assertIn("2.000–3.000",ask.call_args.args[1])
        np.testing.assert_array_equal(e.store.get([45,48]),[1,1])
        with patch("src.editor_ui.messagebox.askyesno",return_value=True) as ask:
            self.assertTrue(e.undo())
            self.assertTrue(e.redo())
            self.assertEqual(ask.call_count,2)
        e.v.set_interval.assert_not_called()

    def test_sam_comparison_frozen_until_section_change(self):
        e = self.e
        a = np.array([True,True,False])
        b = np.array([False,True,True])
        e.accept_mask(a)
        with patch("src.editor_ui.messagebox.askyesno",return_value=True):
            self.assertTrue(e.receive_sam_mask(e.part,b,lambda:True))
        e.accept_mask(a)
        np.testing.assert_array_equal(e.candidate,np.ones(3,bool))
        with patch("src.compare.CompareDialog") as show:
            self.assertTrue(e.compare())
            diff = show.call_args.args[1]
            self.assertEqual(diff.total.tolist(),[0,1,1,1])
            e.reset_section()
            self.assertIsNone(e._comparison)
            show.return_value.close.assert_called_once()


class CompareTest(unittest.TestCase):
    def test_half_open_boundary_and_selected_slice_only(self):
        part = dict(id=np.arange(1,7),s=np.arange(0.,6.))
        a = np.array([1,1,0,1,1,1],bool)
        b = np.array([0,1,1,1,0,1],bool)
        diff = Comparison(part,(0,5),a,b)
        self.assertEqual(diff.bins.tolist(),[0,1,2,3,4,4])
        self.assertEqual(diff.priority,[0,2,4])
        self.assertEqual(diff.subset(4,[COMMON]).tolist(),[5])
        self.assertEqual(diff.subset(4,[A_ONLY]).tolist(),[4])
        self.assertEqual(diff.subset(2,[B_ONLY]).tolist(),[2])
        m = diff.adjustment(a,4,[COMMON],"replace")
        np.testing.assert_array_equal(m,[1,1,0,1,0,1])
        m = diff.adjustment(m,None,[B_ONLY],"add")
        np.testing.assert_array_equal(m,[1,1,1,1,0,1])
        m = diff.adjustment(m,0,[A_ONLY],"subtract")
        np.testing.assert_array_equal(m,b)
        np.testing.assert_array_equal(a,[1,1,0,1,1,1])

    def test_rtc360_same_84173_input_ids_and_487_differences(self):
        lab = Path(__file__).resolve().parents[1]/"point_sam_lab"
        if not all((lab / name).is_file() for name in (
                "inputs/rtc_wall.npz", "results/rtc_wall_scalar.npz")):
            self.skipTest("RTC360 survey fixtures are not distributed")
        with np.load(lab/"inputs/rtc_wall.npz") as data, np.load(
                lab/"results/rtc_wall_scalar.npz") as sam:
            np.testing.assert_array_equal(data["point_id"],sam["point_id"])
            self.assertEqual(str(data["source_sha256"]), str(sam["source_sha256"]))
            part = dict(id=data["point_id"], s=data["s"], u=data["u"], h=data["h"])
            i, = np.flatnonzero(part["id"]==sam["prompt_ids"][0])
            a = circle_mask(part,(part["u"][i],part["h"][i]),.043)
            b = sam["masks"][4]
        diff = Comparison(part,(23.6,24.),a,b)
        self.assertEqual(len(part["id"]),84173)
        self.assertEqual(diff.total.tolist(),[0,4534,487,0])
        self.assertEqual(diff.counts[:,2:].sum(axis=1).tolist(),[242,1,0,0,244])
        self.assertEqual(diff.priority,[4,0,1])
        np.testing.assert_array_equal(diff.adjustment(b,None,[A_ONLY],"add"),a)
        for index in (0,4,None):
            for axis in ("s","u"):
                frame = diff.image(axis,index,350,175)
                self.assertEqual(len(frame.split(b"\n",3)[3]),350*175*3)


if __name__ == "__main__":
    unittest.main()
