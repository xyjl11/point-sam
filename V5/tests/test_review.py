"""Regression tests for V3 ledger, isolated imports, drafts and atomic tracking."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch

import numpy as np

from src.annotations import AnnotationStore, SaveConflict
from src.point_cache import open_cloud
from src.review import ReviewStore, core_mask, make_scope, import_legacy
from src.workflow import Workflow
from src.viewer import Viewer, _editable_section, main, ROOT


class ReviewTests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.file=self.root/"six.pts"
        self.file.write_bytes(b"6\n0 -2 1 13\n1 -2 2 46\n2 2 1 47\n2 2 2 -22\n3 -2 1 47\n4 2 1 -3\n")
        self.cloud=open_cloud(self.file, self.root/"cache")
        self.part=self.cloud.section(0,4)
        self.store=self.reopen()
        self.scope=make_scope(self.cloud,(0,2))

    def reopen(self):
        s=ReviewStore(self.root,self.cloud.fingerprint,6)
        s.bind(self.cloud)
        return s

    def task(self):
        return self.store.create(self.scope,1,"第一段","甲")

    def approved(self):
        s=self.store
        s.assign([1,2],1)
        t=self.task()
        s.submit(t,[1,2])
        s.approve(t,[2,1],"乙")
        return t

    def test_intervals_and_walls(self):
        a=self.part["id"][core_mask(self.scope,self.part,self.cloud)]
        b=self.part["id"][core_mask(make_scope(self.cloud,(2,4)),self.part,self.cloud)]
        self.assertFalse(np.intersect1d(a,b).size)
        self.assertEqual(set(a)|set(b),set(range(1,7)))
        for mode, expected in [("left",{3,4,6}),("right",{1,2,5}),("custom",{1,2,5})]:
            scope=make_scope(self.cloud,(0,4),mode,(-2.5,-1.5,0,3))
            self.assertEqual(set(self.part["id"][core_mask(scope,self.part,self.cloud)]),expected)

    def test_edit_and_sam_input_own_boundary_once(self):
        a=_editable_section(self.cloud,0,2)
        b=_editable_section(self.cloud,2,4)
        self.assertEqual(set(a["id"]),{1,2})
        self.assertEqual(set(b["id"]),{3,4,5,6})
        self.assertTrue(all(len(x)==2 for x in a.values()))

    def test_last_manual_step_never_slides_back(self):
        v=Viewer.__new__(Viewer)
        v.cloud=SimpleNamespace(s_range=(0.,4.))
        v._example=False
        v.current_interval=(3.55,3.95)
        v.state_var=Mock()
        def move(a,b,**kwargs):
            self.assertTrue(kwargs["exact"])
            v.current_interval=(a,b)
            return True
        v.set_interval=move
        v.step(1)
        self.assertEqual(v.current_interval,(3.95,4.))
        v.step(1)
        self.assertEqual(v.current_interval,(3.95,4.))
        v.step(-1)
        np.testing.assert_allclose(v.current_interval,(3.55,3.95))

    def test_approved_absence_blocks_fill_and_undo_in_scope_only(self):
        s=self.store
        s.assign([1],1)
        s.assign([1],0)
        t=self.task()
        s.submit(t,[],allow_empty=True)
        s.approve(t,[],"乙")
        with self.assertRaisesRegex(ValueError,"同类点集"):s.undo()
        with self.assertRaisesRegex(ValueError,"同类点集"):s.assign([2,3],1)
        self.assertIsNone(s.export_snapshot())
        self.assertEqual(s.assign([3],1),1)
        self.assertEqual(s.assign([1],2),1)
        self.assertEqual(t["status"],"通过")
        s.return_task(t,"新增")
        s.submit(t,[],allow_empty=True)
        self.assertEqual(s.assign([2],1),1)
        self.assertEqual(t["status"],"退回")

    def test_approved_exact_target_allows_next_pipe(self):
        s=self.store
        s.assign([1],1)
        t=s.create(self.scope,1,"上管","甲",exact_ids=[1])
        s.approve(t,[1],"乙")
        self.assertEqual(s.assign([2],1),1)
        self.assertEqual(t["status"],"通过")

    def test_closed_draft_survives_reopen_and_isolated_on_changes(self):
        s=self.store
        s.store_draft(self.scope,1,[2,1,2])
        s.save((0,2))
        a=self.reopen()
        self.assertFalse(a.dirty)
        self.assertIsNone(a.export_snapshot())
        np.testing.assert_array_equal(a.read_draft(a.drafts[0]),[1,2])
        a.assign([4],3)
        with self.assertRaises(ValueError):a.read_draft(a.drafts[0])
        a.save()
        b=self.reopen()
        with self.assertRaises(ValueError):b.read_draft(b.drafts[0])

    def test_reviewed_locked_until_return(self):
        s=self.store
        self.approved()
        s.save((0.,2.))
        with self.assertRaises(ValueError):s.undo()
        s=self.reopen()
        np.testing.assert_array_equal(s.locked(np.array([1,5,2])),[True,False,True])
        with self.assertRaises(ValueError):s.assign([1,4],2)
        self.assertEqual(s.get([4]).item(),0)
        s.return_task(s.tasks[0],"调整接缝")
        s.assign([1],3)
        s.save()
        self.assertEqual(self.reopen().tasks[0]["status"],"退回")

    def test_questions_and_recheck(self):
        s=self.store
        t=self.task()
        s.question(t,[1],"遮挡")
        with self.assertRaises(ValueError):s.submit(t,[],allow_empty=True)
        s.question(t,[],"")
        with self.assertRaises(ValueError):s.submit(t,[])
        s.assign([1],1)
        s.submit(t,[1])
        with self.assertRaises(ValueError):s.approve(t,[1],"")
        with self.assertRaises(ValueError):s.approve(t,[1,2],"乙")
        s.assign([1],2)
        self.assertEqual(t["status"],"退回")

    def test_failed_replace_and_stale_writer(self):
        s=self.store
        s.save((0,2))
        other=self.reopen()
        old=s.generation
        self.approved()
        with patch("src.annotations._replace",side_effect=OSError("no space")):
            with self.assertRaises(OSError):s.save()
        b=self.reopen()
        self.assertEqual(b.generation,old)
        self.assertEqual(b.tasks,[])
        self.assertIsNone(b.export_snapshot())
        self.assertTrue(s.dirty)
        s.save()
        other.create(self.scope,3,"箱柜","甲")
        with self.assertRaises(SaveConflict):other.save()
        self.assertEqual(self.reopen().tasks[0]["status"],"通过")

    def test_bad_task_index_blocks_open(self):
        self.approved()
        self.store.save((0,2))
        (self.store.folder/(self.store.generation+".json")).write_text("{}")
        with self.assertRaises(ValueError):self.reopen()

    def test_corrupt_ids_fail_closed(self):
        t=self.approved()
        s=self.store
        s.save((0,2))
        (s.folder/(t["points"]["sha256"]+".ids")).write_bytes(b"\0"*8)
        with self.assertRaises(ValueError):self.reopen()

    def test_bad_pending_attachment_cannot_be_approved(self):
        s=self.store
        t=self.task()
        s.assign([1],1)
        s.submit(t,[1])
        s.save()
        (s.folder/(t["points"]["sha256"]+".ids")).write_bytes(b"\0"*4)
        self.assertEqual(s.assign([3],2),1)
        self.assertEqual(t["status"],"退回")
        with self.assertRaises(ValueError):s.approve(t,[1],"B")

    def test_alignment_change_reprojects_and_invalidates(self):
        s=self.store
        self.approved()
        s.save((0.,2.))
        self.cloud.alignment_hash="f"*64
        old=self.cloud.project_xyz
        def projected(x,y,z):
            a,b,c=old(x,y,z)
            return a+1.5,b,c
        self.cloud.project_xyz=projected
        b=self.reopen()
        self.assertTrue(b.alignment_changed)
        self.assertEqual(b.tasks[0]["status"],"退回")
        np.testing.assert_allclose(b.interval,[1.5,3.5])
        np.testing.assert_array_equal(b.get([1,2]),[1,1])

    def test_import_once_legacy_unchanged(self):
        legacy=self.root/"prev"
        old=AnnotationStore(legacy,self.cloud.fingerprint,6)
        for i in (1,2,3):old.assign([i],i)
        old.save((1.,2.))
        before=old.path.read_bytes()
        self.assertEqual(import_legacy(legacy,self.store),3)
        b=self.reopen()
        self.assertEqual(b.interval,(1.,2.))
        np.testing.assert_array_equal(b.get([1,2,3]),[1,2,3])
        self.assertFalse(b.tasks)
        with self.assertRaises(ValueError):import_legacy(legacy,b)
        self.assertEqual(before,old.path.read_bytes())

    def test_legacy_zero_compatible(self):
        legacy=self.root/"prev"
        old=AnnotationStore(legacy,self.cloud.fingerprint,6)
        old.save((1.,2.))
        self.assertEqual(import_legacy(legacy,self.store),0)
        self.assertIsNone(self.reopen().export_snapshot())

    def test_empty_draft_remains_valid_after_revert_and_save(self):
        s=self.store
        s.store_draft(self.scope,1,[2])
        s.save()
        s.assign([1],1)
        s.save()
        s.undo()
        s.save()
        b=self.reopen()
        np.testing.assert_array_equal(b.read_draft(b.drafts[0]),[2])

    def test_startup_separates_practice_and_old_projects(self):
        with patch("src.viewer.tk.Tk"),patch("src.viewer.Viewer") as gui,patch("sys.stderr"):
            main(["--demo"])
            self.assertEqual(gui.call_args.args[2],ROOT/"demo"/"projects")
            self.assertEqual(gui.call_args.kwargs["cache_root"],ROOT/"projects")
            self.assertTrue(gui.call_args.kwargs["demo"])
            main([])
            self.assertEqual(gui.call_args.args[2],ROOT/"projects")
            self.assertFalse(gui.call_args.kwargs["demo"])
            for flag in ("--project-root","--cache-root","--export-root"):
                with self.assertRaises(SystemExit): main([flag,str(ROOT.parent/"V2/projects/annotations")])
            with self.assertRaises(SystemExit): main(["--demo","--project-root","projects"])
            self.assertEqual(gui.call_count,2)

    def controller(self):
        w=Workflow.__new__(Workflow)
        w.v=SimpleNamespace(_active_side_mode=lambda:"section",side_region=None,cloud=self.cloud,
                            _picking_band=False,current_interval=(0.,2.))
        w.ed=Mock(store=self.store,drag=None,rects={},n=2)
        w.operator=Mock()
        w.operator.get.return_value="甲"
        w.refresh=Mock()
        return w

    def test_track_transaction_and_undo(self):
        w=self.controller()
        s=self.store
        s.assign([1],2)
        self.assertEqual(w.commit_track([1,2,3],[(0,2),(2,4)],[[1,2],[3]]),2)
        self.assertEqual(len(self.reopen().tasks),2)
        self.assertEqual(s.history_info()["interval"],(0.,4.))
        self.assertEqual(s.history_info()["segments"],((0.,2.),(2.,4.)))
        self.assertEqual(s.undo(),2)
        np.testing.assert_array_equal(s.get([1,2,3]),[2,0,0])
        self.assertEqual(s.redo(),2)
        np.testing.assert_array_equal(s.get([1,2,3]),[2,1,1])
        self.assertEqual([t["status"] for t in s.tasks],["退回","退回"])

    def test_track_rollback_keeps_previous_undo(self):
        w=self.controller()
        s=self.store
        s.assign([6],3)
        s.save()
        with patch("src.annotations._replace",side_effect=OSError("no space")):
            with self.assertRaises(OSError):
                w.commit_track([1,2],[(0,2)],[[1,2]])
        np.testing.assert_array_equal(s.get([1,2,6]),[0,0,3])
        self.assertFalse(s.dirty)
        self.assertFalse(s.tasks)
        self.assertFalse(self.reopen().tasks)
        self.assertEqual(s.undo(),1)

    def test_duplicate_track_rejected(self):
        w=self.controller()
        with self.assertRaises(ValueError):
            w.commit_track([1],[(0,2),(2,4)],[[1],[1]])
        self.assertFalse(self.store.dirty)

    def test_one_trial_id_csv_is_not_all_project(self):
        w=self.controller()
        t=self.approved()
        self.store.assign([6],3)
        self.store.save()
        dest=self.root/"trial.csv"
        w.window=Mock()
        w.status=Mock()
        with patch.object(w,"_selected",return_value=t),patch("src.workflow.filedialog.asksaveasfilename",return_value=str(dest)):
            w.trial_ids(False)
        with dest.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([int(r["point_id"]) for r in rows],[1,2])
        self.assertEqual(rows[0]["status"],"approved")
