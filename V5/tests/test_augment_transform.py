"""Geometry, metadata and block-order invariants for training augmentation."""
from dataclasses import FrozenInstanceError, asdict
import json
import math
import unittest

import numpy as np

from src.augment_transform import Settings, plan, transform


CENTER = np.array([567890.125, 3487654.875, -14.75])
AXES = np.array([[.6, .8, 0.], [-.8, .6, 0.], [0., 0., 1.]])
IDENTITY = Settings(yaw=0, scale=0, shift=0, jitter=0, dropout=0)


def block(n):
    rng = np.random.default_rng(286)
    return dict(xyz=CENTER + rng.uniform(-4., 4., (n, 3)),
                point_id=np.arange(2**32-n, 2**32, dtype=np.uint32),
                class_id=rng.integers(0, 8, n, dtype=np.uint8),
                intensity=rng.integers(-(2**31), 2**31, n, dtype=np.int32))


def take(data, rows):
    return {k: values[rows] for k, values in data.items()}


def make_plan(settings=IDENTITY):
    return plan(settings, "隧道一组", 1, CENTER, AXES)


class AugmentTransformTests(unittest.TestCase):
    def assertBlockEqual(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            self.assertEqual(a[name].shape, b[name].shape)
            self.assertEqual(a[name].dtype, b[name].dtype)
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)

    def test_settings_bounds_types_and_immutability(self):
        self.assertEqual(asdict(Settings()), dict(yaw=5., scale=.02, shift=.02, jitter=.003,
                                                  dropout=.08, mirror=False, seed=42))
        with self.assertRaises(FrozenInstanceError):
            IDENTITY.seed = 10
        upper = Settings(180, .3, 10, 1., .9, True, np.uint32(2**32-1))
        json.dumps(asdict(upper), allow_nan=False)
        for key, maximum in (("yaw", 180.), ("scale", .3), ("shift", 10.),
                              ("jitter", 1.), ("dropout", .9)):
            for bad in (-1e-12, np.nextafter(maximum, np.inf), np.nan, np.inf, True, "0", None):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    Settings(**{key: bad})
        for bad in (-1, 2**32, 3., "42", True, np.bool_(False)):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                Settings(seed=bad)
        for bad in (1, 0, "False", None):
            with self.assertRaises(ValueError):
                Settings(mirror=bad)

    def test_frozen_plan_replays_json_and_separates_groups_and_copies(self):
        settings = Settings(mirror=True, seed=0)
        center, axes = CENTER.copy(), AXES.copy()
        p = plan(settings, "隧道一组", np.int64(1), center, axes)
        center[:] = 0.
        axes[:] = 0.
        self.assertEqual(p, make_plan(settings))
        self.assertEqual(p, json.loads(json.dumps(p, allow_nan=False)))
        self.assertTrue(p["mirror"])
        self.assertTrue(abs(p["yaw_deg"]) <= 5)
        self.assertTrue(.98 <= p["scale"] <= 1.02)
        self.assertTrue(np.all(np.abs(p["shift"]) <= .02))
        variants = [p, plan(settings, "隧道一组", 2, CENTER, AXES),
                    plan(settings, "隧道二组", 1, CENTER, AXES), make_plan(Settings(seed=1))]
        self.assertEqual(len({v["point_seed"] for v in variants}), 4)

    def test_reject_invalid_frame_group_or_index(self):
        for group, index in (("", 1), (" ", 1), (42, 1), ("a", 0), ("a", True), ("a", 1.)):
            with self.assertRaises(ValueError):
                plan(IDENTITY, group, index, CENTER, AXES)
        for center, axes in (([0, 1], AXES), ([0, 1, np.inf], AXES), (CENTER, AXES[:2]),
                             (CENTER, AXES[[0, 0, 2]]), (CENTER, AXES[[2, 1, 0]]),
                             (CENTER, np.eye(3)*2.), (CENTER, np.full((3, 3), np.nan))):
            with self.assertRaises(ValueError):
                plan(IDENTITY, "a", 1, center, axes)

    def test_identity_keeps_double_precision_and_detaches_all_columns(self):
        b = block(4)
        b["xyz"][0] = (-0., np.nextafter(1., 2.), 1e-20)
        b["intensity"][:2] = [-2**31, 2**31-1]
        for values in b.values():
            values.flags.writeable = False
        out = transform(b, make_plan())
        self.assertBlockEqual(out, b)
        self.assertEqual(b["xyz"].tobytes(), out["xyz"].tobytes())
        for name in out:
            self.assertFalse(np.shares_memory(out[name], b[name]))
            out[name][:] = 0
        self.assertEqual(b["point_id"][-1], 2**32-1)
        self.assertBlockEqual(transform(block(0), make_plan(Settings())), block(0))

    def test_mirror_flips_only_local_lateral_then_yaw_turns_about_world_z(self):
        origin = np.array([23., -11., 7.])
        b = block(4)
        b["xyz"] = origin + np.vstack((np.zeros(3), AXES))
        p = plan(Settings(0, 0, 0, 0, 0, True), "a", 1, origin, AXES)
        mirrored = transform(b, p)
        expected = b["xyz"].copy()
        expected[2] = origin - AXES[1]
        np.testing.assert_allclose(mirrored["xyz"], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(mirrored["xyz"][:, 2], b["xyz"][:, 2])
        yawed = transform(b, dict(p, yaw_deg=90.))
        expected = origin + np.vstack((np.zeros(3), AXES[1], AXES[0], AXES[2]))
        np.testing.assert_allclose(yawed["xyz"], expected, rtol=0, atol=1e-14)

    def test_composed_transform_keeps_local_precision_at_survey_coordinates(self):
        b = block(1023)
        b["xyz"][:3] = CENTER + .0002 * AXES
        p = make_plan(Settings(180, .3, 10, 0, 0, True, 2**32-1))
        angle = math.radians(p["yaw_deg"])
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        reflect = np.eye(3) - 2. * np.outer(AXES[1], AXES[1])
        expected = ((b["xyz"]-CENTER) @ reflect @ rotation.T) * p["scale"] + p["shift"] + CENTER
        actual = transform(b, p)
        np.testing.assert_allclose(actual["xyz"], expected, rtol=0, atol=5e-10)
        for key in ("class_id", "point_id", "intensity"):
            np.testing.assert_array_equal(actual[key], b[key])

    def test_chunk_edges_noncontiguous_order_and_preview_match_exactly(self):
        n = 131072 + 23
        b = block(n)
        p = make_plan(Settings(137, .29, 9., .02, .42, True))
        replay = json.loads(json.dumps(p))
        keep = b["point_id"][[0, 1, 1001, n-1]]
        full = transform(b, p, keep)
        cuts = [0, 1, 2, 14, 67, 1001, 9125, 131072, n]
        pieces = [transform(take(b, slice(i, j)), replay, keep) for i, j in zip(cuts, cuts[1:])]
        self.assertBlockEqual(full, {k: np.concatenate([part[k] for part in pieces]) for k in full})
        reverse = transform(take(b, slice(None, None, -1)), replay, keep)
        self.assertBlockEqual(full, take(reverse, slice(None, None, -1)))
        sample = np.random.default_rng(6).choice(n, 517, replace=False)
        preview = transform(take(b, sample), replay, keep)
        positions = np.searchsorted(full["point_id"], preview["point_id"])
        self.assertBlockEqual(preview, take(full, positions))
        self.assertEqual(set(preview["point_id"]), set(b["point_id"][sample]) & set(full["point_id"]))

    def test_dropout_and_forced_retention_preserve_original_rows_and_noise(self):
        b = block(20000)
        p = make_plan(Settings(dropout=.9))
        without_dropout = transform(b, dict(p, dropout=0.))
        dropped = transform(b, p)
        self.assertLess(abs(len(dropped["point_id"])/20000 - .1), .01)
        removed = ~np.isin(b["point_id"], dropped["point_id"])
        protected = {int(b["point_id"][removed & (b["class_id"] == i)][0]) for i in range(8)}
        kept = transform(b, p, protected)
        self.assertEqual(set(kept["point_id"]), set(dropped["point_id"]) | protected)
        rows = np.isin(b["point_id"], kept["point_id"])
        self.assertBlockEqual(kept, take(without_dropout, rows))
        self.assertBlockEqual(transform(take(b, removed), p), block(0))
        for key in ("class_id", "point_id", "intensity"):
            np.testing.assert_array_equal(kept[key], b[key][rows])

    def test_noise_is_bounded_independent_and_changes_with_original_id(self):
        b = block(65536)
        b["xyz"][:] = 0.
        p = make_plan(Settings(0, 0, 0, .003, 0))
        z = transform(b, p)["xyz"] / .003
        self.assertTrue(np.all(np.abs(z) <= 3.))
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=.015)
        np.testing.assert_allclose(z.std(axis=0), .9866, atol=.015)
        np.testing.assert_allclose(np.corrcoef(z.T), np.eye(3), atol=.015)
        self.assertFalse(np.array_equal(z[0], z[1]))

    def test_bad_block_or_replay_is_not_silently_coerced(self):
        b = block(2)
        p = make_plan()
        for invalid in (dict(xyz=b["xyz"].astype(np.float32)), dict(xyz=np.full((2, 3), np.nan)),
                        dict(intensity=np.zeros(2, np.uint32)), dict(point_id=np.zeros(2, np.uint32)),
                        dict(class_id=np.array([8, 1], np.uint8)), dict(class_id=b["class_id"][:1])):
            with self.assertRaises(ValueError):
                transform({**b, **invalid}, p)
        for bad in (dict(schema=3), dict(scale=-1), dict(yaw_deg=float("inf")), dict(mirror=2),
                    dict(shift=[12, 0, 1]), dict(point_seed=2**64)):
            with self.assertRaises(ValueError):
                transform(b, {**p, **bad})
        for bad in ([0], [-1], [True], [1.5], [2**32]):
            with self.assertRaises(ValueError):
                transform(b, p, bad)


if __name__ == "__main__":
    unittest.main()
