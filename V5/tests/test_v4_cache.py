"""V4 sharing, validation, cancellation and bit-level section equivalence."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import point_cache as pc
from src.section_native import _kernel


def snapshot(folder):
    return {p.relative_to(folder): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
            for p in folder.rglob("*") if p.is_file()}


def bits_equal(case, a, b):
    case.assertEqual(a.keys(), b.keys())
    for field in a:
        case.assertEqual(a[field].dtype, b[field].dtype)
        case.assertEqual(a[field].shape, b[field].shape)
        case.assertEqual(hashlib.sha256(a[field].tobytes()).digest(),
                         hashlib.sha256(b[field].tobytes()).digest(), field)


class BorrowedCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "源.pts"
        self.source.write_text("5\n0 0 0 2\n0.5 1 2 3\n1 2 2 4\n1 2 2 4\n5 2 1 3\n")
        # A synthetic V3 fixture entirely inside this test's temporary tree.
        self.old = self.root / "V3" / "projects"
        self.new = self.root / "V4" / "projects"
        self.original = pc.open_cloud(self.source, self.old)
        self.directory = self.original.cache_dir
        self.aligned = next(self.directory.glob("aligned-*"))

    def test_only_standard_root_shares_existing_index_read_only(self):
        before = snapshot(self.old)
        with patch.object(pc, "_read_metadata", wraps=pc._read_metadata) as reader, \
                patch.object(pc, "fit_alignment", side_effect=AssertionError("refit")), \
                patch.object(pc, "_sample_text", side_effect=AssertionError("resampled PTS")), \
                patch.object(pc, "_sample_raw", side_effect=AssertionError("resampled buckets")):
            cloud = pc.open_cloud(self.source, self.new, preview=self.fail)
            self.assertEqual([c.args[0].name for c in reader.call_args_list], ["manifest.json", "index.json"])
        self.assertTrue(cloud.cache_hit and cloud.alignment_cache_hit)
        self.assertEqual(cloud.cache_dir, self.directory)
        self.assertEqual(cloud.alignment_hash, self.original.alignment_hash)
        self.assertEqual(cloud.section_files(0., .3), (self.directory/"bucket_0.bin",))
        self.assertEqual(cloud.section_files(9, 10), ())
        bits_equal(self, cloud.section(0, 5), self.original.section(0, 5))
        self.assertFalse(any(self.new.iterdir()))
        other = pc.open_cloud(self.source, self.root/"custom"/"projects")
        self.assertFalse(other.cache_hit)
        self.assertEqual(before, snapshot(self.old))

    def test_bad_shared_alignment_rebuilt_only_in_v4(self):
        (self.aligned/"index.json").write_bytes(b"{}")
        before = snapshot(self.old)
        first = pc.open_cloud(self.source, self.new)
        self.assertTrue(first.cache_hit)
        self.assertFalse(first.alignment_cache_hit)
        self.assertTrue(next(self.new.rglob("index.json")).is_file())
        self.assertFalse(list(self.new.rglob("bucket_*.bin")))
        self.assertTrue(pc.open_cloud(self.source, self.new).alignment_cache_hit)
        self.assertEqual(before, snapshot(self.old))

    def test_legacy_2d_sample_upgrade_goes_to_v4(self):
        overview = self.aligned/"overview.npy"
        np.save(overview, np.load(overview, allow_pickle=False)[:, :2], allow_pickle=False)
        before = snapshot(self.old)
        upgraded = pc.open_cloud(self.source, self.new)
        self.assertTrue(upgraded.alignment_cache_hit)
        self.assertTrue(next(self.new.rglob("*-section.npy")).is_file())
        with patch.object(pc, "_sample_raw", side_effect=AssertionError("redundant upgrade")):
            warm = pc.open_cloud(self.source, self.new)
        bits_equal(self, warm.section_preview(0, 5), self.original.section_preview(0, 5))
        self.assertEqual(before, snapshot(self.old))

    def test_repaired_sample_takes_precedence_over_corrupted_shared_copy(self):
        (self.aligned/"section_overview.npy").write_bytes(b"bad copy")
        before=snapshot(self.old)
        pc.open_cloud(self.source,self.new)
        with patch.object(pc,"_sample_raw",side_effect=AssertionError("redundant resampling")):
            restored=pc.open_cloud(self.source,self.new)
        bits_equal(self,restored.section_preview(0,5),self.original.section_preview(0,5))
        self.assertEqual(before,snapshot(self.old))

    def test_inaccessible_shared_alignment_uses_local_index(self):
        before=snapshot(self.old)
        factory=pc.Cloud
        def open_aligned(raw,directory,*args):
            if directory==self.aligned:
                raise PermissionError("simulated read denial")
            return factory(raw,directory,*args)
        with patch.object(pc,"Cloud",side_effect=open_aligned):
            c=pc.open_cloud(self.source,self.new)
            self.assertFalse(c.alignment_cache_hit)
            self.assertTrue(pc.open_cloud(self.source,self.new).alignment_cache_hit)
        self.assertEqual(before,snapshot(self.old))

    def test_same_length_damage_blocks_edit_and_next_open_builds_local(self):
        cloud = pc.open_cloud(self.source, self.new)
        bucket = self.directory/"bucket_1.bin"
        data = np.fromfile(bucket, dtype=pc._DT)
        data["id"] = data["id"][::-1].copy()
        data.tofile(bucket)
        before = snapshot(self.old)
        with self.assertRaisesRegex(ValueError, "缓存校验失败"):
            cloud.section(1, 1)
        self.assertTrue(next(self.new.rglob("rebuild.required")).is_file())
        self.assertFalse((self.directory/"rebuild.required").exists())
        rebuilt = pc.open_cloud(self.source, self.new)
        self.assertFalse(rebuilt.cache_hit)
        self.assertEqual(rebuilt.cache_dir.parent, self.new)
        self.assertEqual(rebuilt.section(1, 1)["id"].tolist(), [3, 4])
        self.assertTrue(pc.open_cloud(self.source, self.new).cache_hit)
        self.assertEqual(before, snapshot(self.old))

    def test_invalid_borrowed_manifest_no_move_and_no_unneeded_preview(self):
        (self.directory/"manifest.json").write_text("{}", "ascii")
        before = snapshot(self.old)
        with patch.object(pc, "_sample_text", side_effect=AssertionError("unused preview")):
            cloud = pc.open_cloud(self.source, self.new)
        self.assertFalse(cloud.cache_hit)
        self.assertEqual(cloud.cache_dir.parent, self.new)
        self.assertEqual(before, snapshot(self.old))

    def test_cancel_before_and_after_read(self):
        cloud = pc.open_cloud(self.source, self.new)
        with patch.object(cloud._raw, "verify", wraps=cloud._raw.verify) as verify:
            with self.assertRaises(InterruptedError):
                cloud.section(0, 5, cancelled=lambda: True)
            verify.assert_not_called()
            with self.assertRaises(InterruptedError):
                cloud.section(0, 5, cancelled=lambda: verify.called)
            self.assertEqual(verify.call_count, 1)
        bits_equal(self, cloud.section(0, 5), self.original.section(0, 5))


class Projection(unittest.TestCase):
    def test_parallel_parser_preserves_order_and_physical_error_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"ordered.pts"
            rows = [f"{k%5}.000 1.234 -2.456 {k}\n" for k in range(7000)]
            source.write_text(f"{len(rows)}\n"+"".join(rows), encoding="ascii")
            single = pc.open_cloud(source, Path(tmp)/"single")
            with patch.object(pc, "_CHUNK", 4193):
                parallel = pc.open_cloud(source, Path(tmp)/"parallel")
                self.assertEqual((single.cache_dir/"manifest.json").read_bytes(),
                                 (parallel.cache_dir/"manifest.json").read_bytes())
                bits_equal(self, single.section(0,4), parallel.section(0,4))
                rows[5143] = "0 1 2 text\n"
                source.write_text(f"{len(rows)}\n"+"".join(rows), encoding="ascii")
                with self.assertRaisesRegex(ValueError, "第 5145 行"):
                    pc.open_cloud(source, Path(tmp)/"bad")
                self.assertFalse(any((Path(tmp)/"bad").iterdir()))

    def test_wide_streaming_and_parallel_keep_order_and_all_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"line.pts"
            n = 270000
            source.write_bytes(f"{n}\n".encode() + b"0.000 1.000 2.000 -5\n"*n)
            cloud = pc.open_cloud(source, Path(tmp)/"V4"/"projects")
            self.assertFalse(cloud.cache_hit)
            with patch.object(pc, "_STREAM_LIMIT", 1), patch.object(pc, "section_kernel", return_value=None):
                reference = cloud.section(-.5, .5)
            self.assertEqual(len(reference["id"]), n)
            np.testing.assert_array_equal(reference["id"], np.arange(1, n+1))
            with patch.object(pc, "_STREAM_LIMIT", 1):
                bits_equal(self, reference, cloud.section(-.5, .5))
            bits_equal(self, reference, cloud.section(0, 0))
            self.assertEqual(len(cloud.section(-.5, -.1)["id"]), 0)

    @unittest.skipUnless(_kernel() is not None, "optional x64 section kernel unavailable")
    def test_native_matches_numpy_through_curved_knots_and_tails(self):
        q = np.linspace(-55, 55, 202)[:, None]
        phi = np.arange(160)*2*np.pi/160
        x = np.broadcast_to(q, (len(q), len(phi)))
        y = .0018*q**2 + 2.5*np.cos(phi)
        z = .04*q + .0004*q**2 + 2.35*np.sin(phi)
        model = pc.fit_alignment(x, y, z)
        self.assertEqual(model["kind"], "curve")
        cloud = pc.Cloud.__new__(pc.Cloud)
        cloud.alignment = model
        rng = np.random.default_rng(23)
        rec = np.zeros(131072, dtype=pc._DT)
        rec["id"] = np.arange(1, len(rec)+1)
        rec["x"] = rng.uniform(-120, 120, len(rec))
        rec["y"] = rng.uniform(-50, 50, len(rec))
        rec["z"] = rng.uniform(-25, 25, len(rec))
        rec["intensity"] = rng.integers(-200, 200, len(rec))
        for lo,hi in ((-150., 150.), (-80., -64.), (0., .4), (5., 7.), (23.6, 24.), (70., 90.)):
            with self.subTest(lo=lo, hi=hi):
                keep = cloud._prefilter(lo, hi)
                native = pc.section_kernel(model, keep, lo, hi)
                self.assertIsNotNone(native)
                result = native(rec.copy())
                self.assertIsNotNone(result)
                chosen = rec[keep(rec)]
                s,u,h = cloud.project_xyz(chosen["x"], chosen["y"], chosen["z"])
                include = (s >= lo) & (s <= hi)
                reference = cloud._values(chosen[include], s[include], u[include], h[include])
                bits_equal(self, cloud._values(*result), reference)
