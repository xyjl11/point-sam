"""Acceptance, recovery, and per-original-ID protection for V3.1."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.review import ReviewStore, make_scope, AnnotationError, SaveConflict
from src.viewer import main, ROOT, _editable_section
from src.point_cache import open_cloud
from src.publish import publish


class AutoReview(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.source=self.root/"t.pts"
        self.source.write_text("10\n"+"".join(f"{i/10} 2 1 7\n" for i in range(10)))
        self.cloud=open_cloud(self.source,self.root/"cache")
        self.span=self.cloud.s_range
        self.scope=make_scope(self.cloud,self.span)
        self.s=self.reopen()

    def reopen(self):
        s=ReviewStore(self.root,self.cloud.fingerprint,self.cloud.count)
        s.bind(self.cloud)
        return s

    def accept(self,ids,category=1,key="a",reviewer="乙"):
        return self.s.accept_auto(ids,self.scope,category,"甲",{"key":key},reviewer)

    def test_auto_demo_isolated(self):
        with patch("src.viewer.tk.Tk"),patch("src.viewer.Viewer") as gui,patch("sys.stderr"):
            main(["--auto-demo"])
            self.assertEqual(gui.call_args.args[2],ROOT/"demo-auto"/"projects")
            self.assertEqual(gui.call_args.kwargs["cache_root"],ROOT/"projects")
            self.assertEqual(gui.call_args.kwargs["demo"],"auto")
            with self.assertRaises(SystemExit): main(["--demo","--auto-demo"])
            with self.assertRaises(SystemExit): main(["--auto-demo","--project-root","projects"])

    def test_noise_save_restore_and_hidden_undo(self):
        s=self.s
        s.store_draft(self.scope,1,[3,4])
        s.save(self.span)
        s.assign([3],3)
        s.undo()
        record=dict(batch="test",indices=[2,4])
        self.assertEqual(s.apply_exclusion([3,5],self.span,evidence=record),2)
        self.assertEqual(set(s.book["filtered"]),{"test-2","test-4"})
        self.assertEqual(len(_editable_section(self.cloud,*self.span)["id"]),8)
        with self.assertRaises(AnnotationError):s.redo()
        with self.assertRaises(AnnotationError):self.accept([3])
        with self.assertRaises(AnnotationError):s.assign([5],2)
        b=self.reopen()
        np.testing.assert_array_equal(b.cloud.excluded_ids,[3,5])
        with self.assertRaisesRegex(ValueError,"去噪"):b.read_draft(b.drafts[0])
        self.assertEqual(b.apply_exclusion([],self.span,restore=True),2)
        c=self.reopen()
        self.assertFalse(c.book.get("filtered"))
        self.assertEqual(len(c.cloud.excluded_ids),0)
        np.testing.assert_array_equal(c.read_draft(c.drafts[0]),[3,4])

    def test_existing_and_disputed_not_hidden_or_auto_approved(self):
        s=self.s
        s.assign([1],2)
        t=s.create(self.scope,2,"支架","甲")
        s.question(t,[3],"交叉")
        np.testing.assert_array_equal(s.available_ids([1,2,3,4]),[2,4])
        for point in (1,3):
            with self.assertRaises(AnnotationError):s.apply_exclusion([point],self.span)
            with self.assertRaises(AnnotationError):self.accept([point,2])
        np.testing.assert_array_equal(s.get([1,2,3]),[2,0,0])
        self.assertFalse(len(self.cloud.excluded_ids))

    def test_atomic_review_restore_after_disk_error(self):
        s=self.s
        s.assign([7],3)
        s.save(self.span)
        base=s.generation
        with patch("src.annotations._replace",side_effect=OSError("模拟中断")):
            with self.assertRaises(OSError):self.accept([1,2],category=5)
            with self.assertRaises(OSError):s.apply_exclusion([3],self.span)
        self.assertEqual(s.generation,base)
        self.assertFalse(s.tasks or s.dirty or len(s.cloud.excluded_ids))
        self.assertFalse(s.locked([1,2]).any())
        np.testing.assert_array_equal(self.reopen().get([1,2,7]),[0,0,3])
        self.assertEqual(s.undo(),1)

    def test_race_between_two_writers(self):
        s=self.s
        s.save(self.span)
        b=self.reopen()
        b.assign([3],2)
        b.save()
        with self.assertRaises(SaveConflict):self.accept([1,2])
        with self.assertRaises(SaveConflict):s.apply_exclusion([3],self.span)
        self.assertFalse(s.dirty)
        self.assertFalse(s.tasks)
        self.assertEqual(self.reopen().get([3])[0],2)

    def test_incremental_locks_and_overlap_return(self):
        s=self.s
        t=self.accept([1,3,8,9,10],category=4)
        mask=np.array([1,0,1,0,0,0,0,1,1,1],bool)
        np.testing.assert_array_equal(s.locked(np.arange(1,11)),mask)
        other=s.create(self.scope,4,"交叠","甲",exact_ids=[3,9])
        s.approve(other,[9,3],"乙")
        self.accept([2],category=5,key="b")
        self.assertTrue(s.locked([1,2,3,8,9,10]).all())
        s.return_task(t,"更正")
        np.testing.assert_array_equal(s.locked(np.arange(1,11)),[0,1,1,0,0,0,0,0,1,0])
        with self.assertRaises(AnnotationError):self.accept([4],category=1,key="a")

    def test_publication_corresponds_to_approved_mask_only(self):
        import json
        s=self.s
        s.apply_exclusion([1,3],self.span)
        self.accept([4,5],category=4)
        self.accept([8,9],category=5,key="b",reviewer=None)
        folder=publish(self.source,self.root,self.cloud,s.generation,self.root/"out")
        doc=json.loads((folder/"发布清单.json").read_text("utf-8"))
        self.assertEqual(doc["point_count"],2)
        self.assertEqual(doc["approved"][0]["proposal"]["key"],"a")
        self.assertEqual(doc["noise"]["count"],2)
        self.assertEqual(doc["excluded"][0]["category"],5)

    def test_corrupt_filter_rejected_during_reopen_and_publish(self):
        s=self.s
        s.apply_exclusion([1,3],self.span)
        self.accept([4,5],category=4)
        (s.folder/(s.book["noise"]["sha256"]+".ids")).write_bytes(b"bad")
        with self.assertRaises(AnnotationError):
            self.reopen()
        with self.assertRaises(AnnotationError):
            publish(self.source,self.root,self.cloud,s.generation,self.root/"out")


if __name__=="__main__":
    unittest.main()
