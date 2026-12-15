"""CPU denoising and disk-backed V3.1 proposal batches, independent of Tk."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.auto_jobs import batches, detect, plan, read_batch, read_ids, run_batch
from src.denoise import Filter, detect_noise, subset, without_ids


def xyz(points):
    coords = np.asarray(points, dtype=float).reshape(-1, 3)
    return dict(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                id=np.arange(1, len(coords)+1, dtype=np.uint32))


class NoiseTest(unittest.TestCase):
    def test_statistical_matches_dense_oracle_on_original_xyz(self):
        points = np.array([[0,0,0], [0,0,0], [.1,.2,0], [.2,.1,0],
                           [0,0,.15], [.1,0,.1], [0,0,9], [100,0,0]])
        p = xyz(points)
        p.update(s=np.arange(len(points)), u=np.zeros(len(points)), h=np.zeros(len(points)))
        target = np.array([True]*7+[False])
        expected = np.linalg.norm(points[:,None]-points[None,:], axis=-1)
        np.fill_diagonal(expected, np.inf)
        distance = np.sort(expected, axis=1)[target,:3].mean(axis=1)
        threshold = distance.mean()+1.5*distance.std(ddof=1)
        noise, info = detect_noise(p, Filter(k=3, sigma=1.5), target)
        self.assertEqual(noise.dtype, np.bool_)
        np.testing.assert_array_equal(noise[target], distance>threshold)
        self.assertEqual(p["id"][noise].tolist(), [7])
        self.assertEqual((info["samples"], info["context"]), (7, 1))
        self.assertAlmostEqual(info["threshold"], threshold)
        self.assertAlmostEqual(info["std"], distance.std(ddof=1))
        np.testing.assert_array_equal(np.column_stack([p[k] for k in "xyz"]), points)

    def test_radius_exact_boundary_duplicate_returns_and_excluding_self(self):
        p = xyz([[0,0,0], [0,0,0], [.125,0,0], [.25001,0,0], [5,0,0]])
        mask, _ = detect_noise(p, Filter(method="radius", radius=.125, minimum=2))
        self.assertEqual(p["id"][mask].tolist(), [4, 5])
        mask, _ = detect_noise(p, Filter(method="radius", radius=.001, minimum=1))
        self.assertEqual(p["id"][mask].tolist(), [3, 4, 5])
        # Only the second duplicate is in the target. Its neighbor must still count.
        target = np.array([0,1,0,0,1], bool)
        mask, info = detect_noise(p, Filter(method="radius", radius=.001, minimum=1), target)
        self.assertEqual(p["id"][mask].tolist(), [5])
        self.assertEqual(info["context"], 3)

    def test_sparse_and_empty_tiles_preserve_points(self):
        for p in (xyz([]), xyz([[0,0,0]]), xyz([[0,0,0], [0,0,0], [10,0,0]])):
            for config in (Filter(k=3), Filter(method="radius", minimum=3)):
                mask, info = detect_noise(p, config)
                self.assertFalse(mask.any())
                self.assertEqual(mask.shape, p["id"].shape)
                self.assertIn("noise_note", info)
        p = xyz([[0,0,0], [1,0,0], [3,0,0]])
        mask, _ = detect_noise(p, Filter(k=1), np.array([0,0,1],bool))
        self.assertFalse(mask.any())

    def test_mask_by_original_ids_never_merges_equal_xyz_or_mutates_input(self):
        p = xyz([[0,0,0], [0,0,0], [1,0,0], [0,0,0]])
        p["id"] = np.array([9, 3, 6, 2], dtype=np.uint32)
        exc = np.array([2, 3, 5], dtype=np.uint32)
        np.testing.assert_array_equal(subset(exc, p["id"]), [False, True, False, True])
        kept = without_ids(p, exc)
        self.assertEqual(kept["id"].tolist(), [9, 6])
        self.assertEqual(kept["x"].tolist(), [0., 1.])
        self.assertEqual(p["id"].tolist(), [9, 3, 6, 2])
        self.assertFalse(subset(None, p["id"]).any())
        self.assertIs(without_ids(p, np.array([],np.uint32)), p)

    def test_filter_validation_rejects_bad_parameters_and_bad_input(self):
        for kwargs in (dict(method="other"), dict(k=0), dict(k=True), dict(k=1.5),
                       dict(minimum=129), dict(minimum=-1), dict(sigma=0.),
                       dict(sigma=np.nan), dict(radius=np.inf), dict(radius=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Filter(**kwargs)
        p = xyz([[0,0,0], [0,0,1]])
        for bad in (np.zeros(1,bool), np.zeros(2,int)):
            with self.assertRaises(ValueError):
                detect_noise(p, Filter(), bad)
        p["z"][0] = np.nan
        with self.assertRaises(ValueError):
            detect_noise(p, Filter())

    def test_cancel_before_and_during_nearest_neighbor_queries(self):
        with self.assertRaises(InterruptedError):
            detect_noise({}, Filter(), cancelled=lambda:True)
        # Trigger after the first query block, before the next block.
        state = iter([False, False, False, True])
        points = np.zeros((66000,3))
        points[:,0] = np.arange(len(points))*.01
        with self.assertRaises(InterruptedError):
            detect_noise(xyz(points), Filter(k=1), cancelled=lambda:next(state))


class TinyCloud:
    """Full-width closed reads imitate the PTS cache, including shared endpoints."""
    def __init__(self, points=None):
        if points is None:
            points = [[x, 2 if i%2==0 else -2, 0] for i,x in enumerate((0.,.2,.4,.6,.8,.9,1.05))]
        p = self.p = xyz(points)
        p["id"] = p["id"][::-1].copy()
        p.update(s=p["x"], u=p["y"], h=p["z"])
        self.count = len(p["x"])
        self.s_range = float(min(p["s"])), float(max(p["s"]))
        self.fingerprint = "a"*64
        self.alignment_hash = "c"*64
        self.is_preview = False
        self.alignment = dict(kind="line", status="fitted", direction=[1.,0.], origin=[0.,0.],
                              line=[0.,0.,0.,0.], quality=dict(median_section_width=5.))

    def section(self, start, end):
        hit = (self.p["s"]>=start) & (self.p["s"]<=end)
        return {k:v[hit] for k,v in self.p.items()}


def all_pipes(part, width, cancelled):
    return np.ones(len(part["id"]), bool), {"pipe_note":"fixture"}


class ProposalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)/"project"
        self.cloud = TinyCloud()

    def submit(self, area="本段全宽", categories=(1,), interval=(0., .4), **kwargs):
        return run_batch(self.cloud, self.project, interval, area, categories, **kwargs)

    def contents(self, folder):
        data = read_batch(folder, self.cloud)
        return [read_ids(folder, row, self.cloud.count).tolist() for row in data["rows"]]

    def test_plan_adjacent_boundaries_tail_and_bad_intervals(self):
        c = self.cloud
        spans = plan(c,(.2,.4),"整份点云")
        np.testing.assert_allclose(spans, [[0.,.4],[.4,.8],[.8,1.05]])
        spans = plan(c,(.2,.33),"连续五段")
        self.assertEqual(len(spans),5)
        self.assertAlmostEqual(spans[-1][1], .85)
        self.assertEqual([a[1] for a in spans[:-1]], [b[0] for b in spans[1:]])
        np.testing.assert_allclose(plan(c,(.8,1.),"连续五段"),[[.8,1.],[1.,1.05]])
        self.assertEqual(plan(c,(.1,.9),"当前壁带"),[(.1,.9)])
        spans = plan(c,(0.,1.),"本段全宽")
        self.assertEqual((spans[0][0],spans[-1][1]),(0.,1.))
        self.assertTrue(all(b-a<=.4 for a,b in spans))
        for interval in ((0,0),(-.1,.2),(.3,.2),(.2,2.),(np.nan,1.)):
            with self.assertRaises(ValueError):
                plan(c,interval,"本段全宽")
        with self.assertRaises(ValueError):
            plan(c,(.1,.2),"不存在的范围")

    @patch("src.pipe_facilities.detect_pipes", side_effect=all_pipes)
    def test_full_scan_owns_each_point_once_and_sorts_ids(self, detector):
        folder = self.submit("整份点云",mode="right")
        self.assertEqual(self.contents(folder), [[6,7],[4,5],[1,2,3]])
        self.assertFalse((self.project/"annotations").exists())
        self.assertEqual(batches(self.project,self.cloud), [folder])
        self.assertEqual(detector.call_count, 3)
        rows = read_batch(folder,self.cloud)["rows"]
        self.assertTrue(all(t["scope"]["mode"]=="section" for t in rows))
        self.assertEqual([t["scope"]["last"] for t in rows], [False,False,True])
        self.assertEqual([t["details"]["target_points"] for t in rows], [2,2,3])

    @patch("src.pipe_facilities.detect_pipes", side_effect=all_pipes)
    def test_wall_crop_applied_after_fitting_and_excluded_ids_removed_before_fit(self, detector):
        interval = (0.,.8)
        folder = self.submit("当前壁带", interval=interval, mode="custom", region=(1.5,2.2,-1.,1.))
        self.assertEqual(self.contents(folder),[[5,7]])
        observed = detector.call_args.args[0]
        self.assertTrue((observed["u"]<0).any())
        self.assertEqual(detector.call_args.args[1],5.)
        excluded = np.array([5,6],np.uint32)
        folder = self.submit("本段全宽", interval=interval, mode="right", excluded=excluded)
        self.assertEqual(self.contents(folder), [[4,7]])
        self.assertFalse(np.isin(detector.call_args.args[0]["id"], excluded).any())
        self.assertEqual(read_batch(folder,self.cloud)["hidden_sha256"], hashlib.sha256(excluded).hexdigest())
        right = self.submit("当前壁带", interval=interval, mode="right")
        self.assertEqual(self.contents(right), [[4,6]])

    def test_empty_proposals_on_sparse_data_leave_no_spurious_id_files(self):
        folder = self.submit(categories=(1,4,5))
        self.assertEqual(self.contents(folder),[[],[],[]])
        self.assertEqual(list(folder.glob("*.ids")),[])
        self.assertEqual(read_batch(folder,self.cloud)["categories"], [1,4,5])
        self.assertFalse((self.project/"annotations").exists())

    def test_ambiguous_hits_removed_only_across_requested_classes(self):
        part = self.cloud.p
        a = np.array([1,1,0,0,1,0,0],bool)
        b = np.array([0,1,1,0,1,0,0],bool)
        c = np.array([0,0,0,1,1,1,0],bool)
        with patch("src.pipe_facilities.detect_pipes", return_value=(a,{})), \
                patch("src.profile_facilities.detect_profile", return_value=(b,c,{})):
            result, stats = detect(part, (1,4,5), 5.)
            self.assertEqual(stats["ambiguous"],2)
            self.assertEqual([np.flatnonzero(result[k]).tolist() for k in (1,4,5)], [[0],[2],[3,5]])
            self.assertFalse((sum(mask.astype(int) for mask in result.values())>1).any())
            only, _ = detect(part, (1,), 5.)
            np.testing.assert_array_equal(only[1],[1,1,0,0,1,0,0])
        for bad in (np.zeros(6,bool),np.zeros(7,int)):
            with patch("src.pipe_facilities.detect_pipes", return_value=(bad,{})), self.assertRaises(ValueError):
                detect(part,(1,),5.)

    def test_radius_neighbor_beyond_shared_endpoint_retained_in_context(self):
        self.cloud = TinyCloud([[0.,0,0],[.2,0,0],[.39,0,0],[.41,0,0],[.6,0,0],[.8,0,0]])
        self.cloud.alignment["status"]="fallback"
        cfg=Filter(method="radius", radius=.03, minimum=1)
        folder=self.submit("整份点云",categories=(0,),config=cfg)
        self.assertEqual(self.contents(folder), [[5,6],[1,2]])
        data=read_batch(folder,self.cloud)
        self.assertEqual(data["filter"], cfg.options())
        self.assertEqual([r["details"]["context"] for r in data["rows"]],[1,1])
        with self.assertRaises(ValueError):
            self.submit(categories=(0,),config=Filter(method="radius",radius=1))

    def test_reject_preview_fallback_facilities_or_mixed_mode(self):
        for kinds in ((), (8,), (True,), (1.,), (1,1), (0,), (1,0)):
            with self.assertRaises(ValueError):
                self.submit(categories=kinds)
        with self.assertRaises(ValueError):
            self.submit(config=Filter())
        self.cloud.alignment["status"]="fallback"
        with self.assertRaises(ValueError):
            self.submit()
        self.cloud.is_preview=True
        with self.assertRaises(ValueError):
            self.submit(categories=(0,),config=Filter())
        self.assertEqual(batches(self.project,self.cloud),[])

    @patch("src.pipe_facilities.detect_pipes", side_effect=all_pipes)
    def test_cancellation_and_worker_exception_publish_nothing_partial(self, detector):
        saved = self.submit()
        updates=[]
        with self.assertRaises(InterruptedError):
            self.submit("整份点云",progress=lambda f,m:updates.append(f),cancelled=lambda:len(updates)>1)
        self.assertGreater(len(updates),1)
        self.assertEqual(sorted(updates),updates)
        detector.side_effect=OSError("测试读取失败")
        with self.assertRaises(OSError):
            self.submit()
        self.assertEqual([saved],list(saved.parent.iterdir()))
        self.assertEqual(self.contents(saved), [[6,7]])

    @patch("src.pipe_facilities.detect_pipes", side_effect=all_pipes)
    def test_changed_source_alignment_count_and_manifest_are_rejected(self, _):
        folder=self.submit()
        for name, val in (("fingerprint","b"*64),("alignment_hash","f"*64),("count",15)):
            with patch.object(self.cloud,name,val), self.assertRaises(ValueError):
                read_batch(folder,self.cloud)
        path=folder/"batch.json"
        data=json.loads(path.read_text("utf-8"))
        data["rows"][0]["category"]=5
        path.write_text(json.dumps(data),"utf-8")
        with self.assertRaises(ValueError):
            read_batch(folder,self.cloud)

    @patch("src.pipe_facilities.detect_pipes", side_effect=all_pipes)
    def test_reordered_duplicate_missing_or_out_of_range_attachments_fail_closed(self, _):
        folder=self.submit()
        row=read_batch(folder,self.cloud)["rows"][0]
        path=folder/"0.ids"
        path.write_bytes(np.array([1,2],"<u4").tobytes())
        with self.assertRaises(ValueError):
            read_ids(folder,row,self.cloud.count)
        for bad in ([7,6],[6,6],[0,5],[6,8],[1]):
            raw=np.array(bad,"<u4").tobytes()
            path.write_bytes(raw)
            revised=dict(row,sha256=hashlib.sha256(raw).hexdigest())
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_ids(folder,revised,self.cloud.count)
        path.unlink()
        with self.assertRaises((ValueError,OSError)):
            read_ids(folder,row,self.cloud.count)
