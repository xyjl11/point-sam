"""Point-level invariants and isolated GUI state for the V3 experimental tracker."""
from pathlib import Path
import queue
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.tracking import track, StopTracking
from src.tracking_ui import Review, TrackingWindow, _compute, accepted_points


class PipeCloud:
    is_preview = False
    fingerprint = "1"*64
    s_range = (0., 2.4)
    alignment = {"status": "fitted"}

    def __init__(self, case="plain"):
        # Curved target with an exact sample on segment boundaries, plus a second pipe.
        s, t = np.meshgrid(np.arange(241)/100, np.linspace(-np.pi*.65, np.pi*.65, 24))
        s, t = s.ravel(), t.ravel()
        u, h = 2+.01*np.sin(s*3), .4+.015*s
        radius = .03
        if case == "gap":
            keep = (s < .51) | (s > .78)
            s, t, u, h = s[keep], t[keep], u[keep], h[keep]
        if case == "opposite":
            u = np.where(s < .4, 2., -2.)
        if case == "jump":
            radius = np.where(s < .4, .03, .058)
        if case == "dual":
            offset = np.where(s < .4, 0., 1.04*radius)
            h1, h2 = h+offset, h-offset
        else:
            h1, h2 = h, h+.16
        xu, hh = u+radius*np.cos(t), radius*np.sin(t)
        other = s >= .4
        self.n = len(s)
        self.data = dict(s=np.r_[s, s[other]], u=np.r_[xu, xu[other]],
                         h=np.r_[hh+h1, (hh+h2)[other]])
        self.data["id"] = np.arange(1, len(self.data["s"])+1, dtype=np.uint32)
        self.reads = []

    def section(self, a, b):
        self.reads.append((a, b))
        s = self.data["s"]
        return {k: v[(s>=a) & (s<=b)] for k, v in self.data.items()}

    def proposals(self, **kw):
        part = self.section(0., .4)
        return track(self, part, part["id"] <= self.n, (0., .4), **kw)


class TrackingTests(unittest.TestCase):
    def test_curved_unique_boundary_ids_and_final_endpoint(self):
        c = PipeCloud()
        rows = list(c.proposals())
        self.assertEqual(len(rows), 6)
        ids = np.concatenate([r.part["id"][r.initial] for r in rows])
        np.testing.assert_array_equal(np.sort(ids), np.arange(1, c.n+1))
        self.assertEqual(rows[-1].interval[1], c.s_range[1])
        self.assertIn("末端", rows[-1].reason)
        for left, right in zip(rows, rows[1:]):
            self.assertEqual(left.interval[1], right.interval[0])
            self.assertTrue((left.part["s"] < right.interval[0]).all())

    def test_no_automatic_jump_or_cross_wall(self):
        for case in ("opposite", "dual", "jump"):
            with self.subTest(case=case):
                c = PipeCloud(case)
                seq = c.proposals()
                next(seq)
                with self.assertRaises(StopTracking) as issue:
                    next(seq)
                if case == "dual":
                    self.assertIn("双解", str(issue.exception))
                self.assertEqual(len(c.reads), 2)

    def test_two_neighbor_pipes_as_seed_rejected(self):
        cloud = PipeCloud()
        part = cloud.section(0., .39)
        twin = {k: np.concatenate((v,v)) for k, v in part.items()}
        n = len(part["id"])
        twin["h"][n:] += .16
        twin["id"][n:] += 10000
        with self.assertRaises(StopTracking):
            next(track(cloud, twin, np.ones(2*n, dtype=bool), (0., .4)))

    def test_gap_stops_at_prefix(self):
        c = PipeCloud("gap")
        rows = list(c.proposals())
        self.assertEqual(rows[-1].interval, (.4, .5))
        self.assertIn("停追", rows[-1].reason)
        self.assertTrue((rows[-1].part["s"] < .5).all())
        self.assertEqual(len(c.reads), 2)

    def test_same_wall_mask_reapplied_and_bad_seed_rejected(self):
        c = PipeCloud()
        rows = list(c.proposals(wall_filter=lambda p: p["h"] < .48))
        for row in rows:
            self.assertTrue((row.part["h"] < .48).all())
        with self.assertRaisesRegex(StopTracking, "超出壁带"):
            list(c.proposals(wall_filter=lambda p: p["h"] < .4))
        with self.assertRaises(ValueError):
            list(c.proposals(steps=6))
        c.is_preview = True
        with self.assertRaises(StopTracking):
            list(c.proposals())
        c.is_preview = False
        c.alignment = {"status": "fallback"}
        with self.assertRaises(StopTracking):
            list(c.proposals())

    def test_support_end_never_forces_overlap(self):
        c = PipeCloud()
        c.alignment = {"status": "fitted", "quality": {"support_s": [0, .85]}}
        rows = list(c.proposals())
        self.assertEqual(rows[-1].interval, (.8, .85))
        self.assertTrue((rows[-1].part["s"] < .85).all())

    def test_worker_cancellation_and_cache_failure(self):
        cloud = PipeCloud()
        part = cloud.section(0., .4)
        q, cancel = queue.Queue(), threading.Event()
        args = q, cancel, cloud, part, part["id"] <= cloud.n, (0., .4), .4, 5, None, False
        with patch.object(cloud, "section", side_effect=ValueError("校验失败")):
            _compute(*args)
        self.assertEqual(q.get_nowait()[0], "row")
        self.assertEqual(q.get_nowait(), ("error", "校验失败"))
        cancel.set()
        _compute(*args)
        self.assertFalse(any(k == "row" for k, _ in list(q.queue)))

    def test_frozen_blk_pilot_selection(self):
        project = Path(__file__).resolve().parents[1]
        if not all((project / name).is_file() for name in (
                "benchmarks/point_sam_pilot/right_wall.npz", "point_sam_lab/frozen/blk_pilot.npz")):
            self.skipTest("BLK360 survey fixtures are not distributed")
        with np.load(project/"benchmarks/point_sam_pilot/right_wall.npz") as d:
            data = {k: d[k] for k in ("s","u","h")}
            data["id"] = d["point_id"]
        with np.load(project/"point_sam_lab/frozen/blk_pilot.npz") as g:
            np.testing.assert_array_equal(data["id"], g["point_id"])
            circle, adjacent = g["circle"], g["adjacent"]
        c = PipeCloud()
        c.data, c.s_range = data, (3.2, 6.8)
        rows = list(track(c, data, circle, (4.79191, 5.19191), steps=4))
        self.assertGreaterEqual(len(rows), 2)
        observed = np.concatenate([r.part["id"][r.initial] for r in rows[1:]])
        self.assertGreater(len(observed), 50)
        self.assertEqual(np.intersect1d(data["id"][adjacent], observed).size, 0)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.c = PipeCloud()
        self.reviews = [Review(r, np.zeros_like(r.part["id"], dtype=np.uint8))
                        for r in self.c.proposals(steps=2)]
        self.v = SimpleNamespace(cloud=self.c, current_interval=(0, .4),
            current_section=self.c.section(0., .4), side_region=None,
            _active_side_mode=lambda: "section", workflow=Mock(), state_var=Mock())
        self.v.editor = SimpleNamespace(n=64, drag=None, rects={}, candidate=np.ones(64, bool),
            store=SimpleNamespace(revision=0, generation="abc"), class_id=lambda: 1,
            _state_ready=lambda: True)
        self.window = TrackingWindow(self.v)
        self.window.reviews = self.reviews.copy()
        self.window.win = Mock()
        self.window.token = self.window._stamp()

    def test_edit_requires_new_acceptance_and_undo_never_changes_labels(self):
        row = self.reviews[1]
        row.decision = "接受"
        before = row.mask.copy()
        self.assertTrue(row.adjust((.4, .56, 0., 2.), (1., 3., 0., 2.), False))
        self.assertLess(row.mask.sum(), before.sum())
        self.assertEqual(row.decision, "待核对")
        self.assertFalse(row.labels.any())
        row.undo()
        np.testing.assert_array_equal(row.mask, before)

    def test_must_accept_and_no_duplicates(self):
        with self.assertRaises(ValueError):
            accepted_points(self.reviews)
        self.reviews[1].decision = "接受"
        with self.assertRaisesRegex(ValueError, "重复"):
            accepted_points([self.reviews[1], self.reviews[1]])

    def test_one_call_for_explicitly_accepted_only(self):
        self.reviews[0].decision = "疑问"
        self.reviews[1].decision = "拒绝"
        row = self.reviews[2]
        row.decision = "接受"
        self.v.workflow.commit_track.return_value = 1
        with patch("src.tracking_ui.messagebox.askyesno", return_value=True):
            self.window.submit()
        callback = self.v.workflow.commit_track
        callback.assert_called_once()
        ids, intervals, groups = callback.call_args.args
        self.assertEqual(intervals, [row.segment.interval])
        np.testing.assert_array_equal(ids, groups[0])
        np.testing.assert_array_equal(ids, np.unique(row.segment.part["id"][row.mask]))

    def test_commit_rejects_stale_selection_and_confirmation_race(self):
        self.reviews[1].decision = "接受"
        self.window.boxes["s"] = (.4, .55, .1, .3)
        self.window.submit()
        self.window.boxes.clear()

        def stale(*args, **kwargs):
            self.v.editor.store.revision += 1
            return True

        with patch("src.tracking_ui.messagebox.askyesno", side_effect=stale):
            self.window.submit()
        self.v.workflow.commit_track.assert_not_called()
        self.assertFalse(self.window._valid())
        self.window.token = self.window._stamp()
        self.v.editor.candidate = self.v.editor.candidate.copy()
        self.assertFalse(self.window._valid())


if __name__ == "__main__":
    unittest.main()
