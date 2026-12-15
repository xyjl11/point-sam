import tempfile
import unittest
import io
import shutil
from unittest.mock import patch
from pathlib import Path

import numpy as np

from src.point_cache import open_cloud, _parse_block, _fast_parser, _DT, _PAGE


class PointCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "projects"
        raw = self.root / "raw"
        raw.mkdir()
        for number, x in ((1, 0), (4, 10)):
            (raw / f"example - Setup {number:03}.txt").write_text(
                f"Ldr Image:\nposition = [{x}, 0, 0];\norientation = [1, 0, 0, 0];\n"
            )
        self.source = raw / "主点云.pts"
        self.rows = [
            (-3.0, 1.9, 1.7, -2046), (4.5, -2.2, 2.5, 2047),
            (0., 1.5, 0., -9), (1., -1., -2., 0), (4.5, 3., -0.5, 12),
            (0.75, 1.8, 1.4, -800), (21., -2., 0., 281), (1., -1., -2., 0),
        ]
        self.source.write_text("8   \n" + "".join("%s %s %s %s\n" % r for r in self.rows))

    def test_cache_segments_reopen_and_ids(self):
        cloud = open_cloud(self.source, self.project)
        self.assertEqual(cloud.count, 8)
        self.assertFalse(cloud.cache_hit)
        np.testing.assert_allclose(cloud.s_range, (-3., 21.))
        self.assertEqual(len(cloud.overview[0]), len(cloud.overview[1]))
        self.assertGreater(len(cloud.overview[0]), 0)
        part = cloud.section(0., 1.)
        ids = np.asarray(part["id"])
        self.assertEqual(set(ids.tolist()), {3, 4, 6, 8})
        for index, original_id in enumerate(ids):
            x, y, z, intensity = self.rows[int(original_id) - 1]
            self.assertAlmostEqual(float(part["s"][index]), x, places=5)
            self.assertAlmostEqual(float(part["x"][index]), x, places=5)
            self.assertAlmostEqual(float(part["y"][index]), y, places=5)
            self.assertAlmostEqual(float(part["z"][index]), z, places=5)
            self.assertEqual(int(part["intensity"][index]), intensity)
        self.assertEqual(set(cloud.section(-3., 21.)["id"].tolist()), set(range(1, 9)))
        self.assertEqual(len(cloud.section(30, 31)["id"]), 0)
        with self.assertRaises(ValueError):
            cloud.section(2, 1)
        del part, cloud
        again = open_cloud(self.source, self.project)
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.count, 8)
        self.assertEqual(set(again.section(4.49, 4.51)["id"].tolist()), {2, 5})
        del again

    def test_invalid_data_reported_and_retry_works(self):
        # Same number of tokens across two malformed lines as two good records.
        valid = self.source.read_bytes()
        for bad in (b"2\n0 0 0\n1 1 1 7 8\n", b"1\n0 nan 2 3\n",
                    b"2\n0 0 0 4\n", b"1\n0 0 0 4\n1 2 3 5\n",
                    b"1\n0 0 0 -2q\n"):
            with self.subTest(data=bad):
                self.source.write_bytes(bad)
                with self.assertRaises(ValueError):
                    open_cloud(self.source, self.project)
        self.source.write_bytes(valid)
        good = open_cloud(self.source, self.project)
        self.assertEqual(good.count, 8)
        del good

    def test_changed_source_does_not_reuse_old_points(self):
        first = open_cloud(self.source, self.project)
        old_hash = first.fingerprint
        del first
        self.source.write_bytes(self.source.read_bytes().replace(b"-2046", b"-136"))
        second = open_cloud(self.source, self.project)
        self.assertNotEqual(second.fingerprint, old_hash)
        self.assertFalse(second.cache_hit)
        self.assertEqual(int(second.section(-3, -2.9)["intensity"][0]), -136)
        del second

    def test_interrupted_import_does_not_publish(self):
        def cancel(frac, message):
            if 0 < frac < 1:
                raise InterruptedError("test cancellation")
        with self.assertRaises(InterruptedError):
            open_cloud(self.source, self.project, cancel)
        self.assertFalse(any(self.project.iterdir()))
        self.assertFalse(open_cloud(self.source, self.project).cache_hit)

    def test_short_cache_file_rebuilds(self):
        c = open_cloud(self.source, self.project)
        part = next(c.cache_dir.glob("bucket_*.bin"))
        original_len = part.stat().st_size
        del c
        part.write_bytes(b"")
        rebuilt = open_cloud(self.source, self.project)
        self.assertFalse(rebuilt.cache_hit)
        self.assertEqual(part.stat().st_size, original_len)
        self.assertEqual(set(rebuilt.section(-3,21)["id"].tolist()), set(range(1,9)))

    def test_equal_length_swapped_ids_block_then_rebuild(self):
        cloud = open_cloud(self.source, self.project)
        part = cloud.cache_dir / "bucket_4.bin"
        swapped = np.fromfile(part, _DT)
        swapped["id"] = [5, 2]
        swapped.tofile(part)
        with self.assertRaisesRegex(ValueError, "缓存校验失败"):
            open_cloud(self.source, self.project).section(4, 5)
        rebuilt = open_cloud(self.source, self.project)
        self.assertFalse(rebuilt.cache_hit)
        selected = rebuilt.section(4, 5)
        self.assertEqual(selected["id"][selected["y"] == -2.2].tolist(), [2])

    def test_same_size_page_table_and_index_corruption_rebuild(self):
        cloud = open_cloud(self.source, self.project)
        directory = next(cloud.cache_dir.glob("aligned-*"))
        pages = np.load(directory/"pages.npy", allow_pickle=False)
        pages[:, 3] = 1000
        np.save(directory/"pages.npy", pages, allow_pickle=False)
        rebuilt = open_cloud(self.source, self.project)
        self.assertFalse(rebuilt.alignment_cache_hit)
        self.assertEqual(set(rebuilt.section(4, 5)["id"]), {2, 5})
        (directory/"index.json").write_text("{}", "utf-8")
        self.assertFalse(open_cloud(self.source, self.project).alignment_cache_hit)
        (cloud.cache_dir/"manifest.json").write_text("{", "utf-8")
        self.assertFalse(open_cloud(self.source, self.project).cache_hit)

    def test_multi_page_incremental_digests_and_in_session_failure(self):
        count = _PAGE * 2 + 51
        self.source.write_text(f"{count}\n" + "1 2 3 -1\n" * count)
        with patch("src.point_cache._CHUNK", 3809):
            cloud = open_cloud(self.source, self.project)
        self.assertEqual(len(cloud.section(0, 2)["id"]), count)
        with (cloud.cache_dir / "bucket_1.bin").open("r+b") as f:
            f.seek(-4, 2)
            f.write(b"\0" * 4)
        with self.assertRaisesRegex(ValueError, "第 3 页"):
            cloud.section(0, 2)

    def test_old_unsigned_cache_is_not_adopted_or_modified(self):
        legacy = self.project / ("cloud-" + "a"*24)
        legacy.mkdir(parents=True)
        manifest = legacy / "manifest.json"
        manifest.write_text('{"version":2}', "utf-8")
        c = open_cloud(self.source, self.project)
        self.assertNotEqual(c.cache_dir, legacy)
        self.assertFalse(c.cache_hit)
        self.assertEqual(manifest.read_text("utf-8"), '{"version":2}')

    def test_chinese_station_names_and_raw_cache_reuse(self):
        c=open_cloud(self.source,self.project)
        base=self.source.parent
        (base/"example - Setup 001.txt").rename(base/"样本- 设置 001.txt")
        (base/"example - Setup 004.txt").rename(base/"样本- 设置 005.txt")
        (base/"样本- 设置 005.txt").write_text("position = [0,10,1];")
        frames=[]
        next_cloud=open_cloud(self.source,self.project,preview=frames.append)
        self.assertEqual(c.cache_dir,next_cloud.cache_dir)
        self.assertTrue(next_cloud.cache_hit)
        self.assertFalse(next_cloud.alignment_cache_hit)
        self.assertTrue(frames and frames[0].is_preview)
        self.assertEqual(next_cloud.axis["station_numbers"],[1,5])
        part=next_cloud.section(-10.,11.)
        np.testing.assert_allclose(part["s"],part["y"])
        np.testing.assert_allclose(part["h"],part["z"])
        self.assertEqual(set(part["id"]),set(range(1,9)))
        frames.clear()
        warm=open_cloud(self.source,self.project,preview=frames.append)
        self.assertTrue(warm.alignment_cache_hit)
        self.assertFalse(frames)

    def test_native_grammar_and_full_parser_agree(self):
        native=_fast_parser()
        if native is None:
            self.skipTest("无可选 Windows 快速解析器")
        good=b"-0.000 +1.234 -1.001 -2147483648\r\n99999999.999 -2.200 0.000 2147483647"
        arr=np.empty((2,4),"float64")
        self.assertTrue(native(good,len(good),arr.ctypes.data,len(arr)))
        np.testing.assert_array_equal(arr.view(np.uint64),np.loadtxt(io.BytesIO(good)).view(np.uint64))
        # Valid noncanonical XYZ must still work in the NumPy path.
        noncanonical=b"1.234567891 1e-11 -3 12.0\n"
        self.assertFalse(native(noncanonical,len(noncanonical),arr.ctypes.data,1))
        np.testing.assert_array_equal(_parse_block(noncanonical,11,self.source)[0],
                                      np.loadtxt(io.BytesIO(noncanonical)))
        for bad in (b"1.234 2.345 4.567 2147483648",b"1.234 2.345 4.567 0 extra",
                    b"1.234 2.345 4.567 7.5",b"1.234 2.345 4.567 2\x00"):
            self.assertFalse(native(bad,len(bad),arr.ctypes.data,1))
            with self.assertRaisesRegex(ValueError,r"11"):
                _parse_block(bad,11,self.source)

    def test_curved_sections_match_direct_projection_and_migration(self):
        q=np.linspace(-50,50,151)[:,None]
        phi=np.arange(96)*2*np.pi/96
        x=np.broadcast_to(q,(len(q),len(phi)))
        y=.0018*q**2+2.5*np.cos(phi)
        z=.04*q+.0004*q**2+2.35*np.sin(phi)
        coords=np.round(np.column_stack((x.ravel(),y.ravel(),z.ravel())),3)
        with self.source.open("w",encoding="ascii") as out:
            out.write(f"{len(coords)}\n")
            np.savetxt(out,np.column_stack((coords,np.zeros(len(coords)))),fmt="%.3f %.3f %.3f %d")
        c=open_cloud(self.source,self.project)
        self.assertEqual(c.alignment["kind"],"curve")
        s,_,_=c.project_xyz(*coords.T)
        for a,b in ((-47.,-46.8),(-1.,1.),(15.,16.),(42.,42.1),(s.min(),s.max())):
            got=np.sort(c.section(a,b)["id"])
            np.testing.assert_array_equal(got,np.flatnonzero((s>=a)&(s<=b))+1)
        other=self.root/"existing_v2"
        shutil.copytree(c.cache_dir,other/c.cache_dir.name,ignore=shutil.ignore_patterns("aligned-*"))
        migrated=open_cloud(self.source,other)
        self.assertTrue(migrated.cache_hit)
        self.assertFalse(migrated.alignment_cache_hit)
        self.assertEqual(c.alignment,migrated.alignment)

    def test_draw_only_section_sample_upgrades_existing_index(self):
        samples=[]
        c=open_cloud(self.source,self.project,preview=samples.append)
        for cloud in [*samples,c]:
            plot=cloud.section_preview(0.,1.)
            self.assertEqual(set(plot),{"s","u","h"})
            for field in plot:
                np.testing.assert_array_equal(np.sort(plot[field]),np.sort(cloud.section(0.,1.)[field]))
        directory=next(c.cache_dir.glob("aligned-*"))
        oldfile=directory/"overview.npy"
        old=np.load(oldfile,allow_pickle=False)
        np.save(oldfile,old[:,:2],allow_pickle=False)
        index_time=(directory/"pages.npy").stat().st_mtime_ns
        with patch("src.point_cache._make_index",side_effect=AssertionError("unnecessary full index rebuild")):
            upgraded=open_cloud(self.source,self.project)
            self.assertTrue(upgraded.alignment_cache_hit)
            self.assertTrue((directory/"section_overview.npy").is_file())
            self.assertEqual((directory/"pages.npy").stat().st_mtime_ns,index_time)
            np.testing.assert_array_equal(c.section_preview(-3.,21.)["u"],upgraded.section_preview(-3.,21.)["u"])
        with patch("src.point_cache._sample_raw",side_effect=AssertionError("unexpected resampling")):
            self.assertEqual(len(open_cloud(self.source,self.project).section_preview(0.,1.)["h"]),4)


if __name__ == "__main__":
    unittest.main()
