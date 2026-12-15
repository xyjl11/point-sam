"""Headless checks for shared projection, point identity and Tk input handling."""
from types import SimpleNamespace as Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.augment_canvas import Comparison, _COLORS, _HEADER, _VIEWS, _extents, _fit, _prepare
from src.scene3d import Camera, pixels_per_unit, project_scene, render_scene
from src.selection import CLASS_COLORS


def sample(xyz, labels=None, ids=None):
    xyz = np.array(xyz, dtype=np.float64).reshape(-1, 3)
    return dict(xyz=xyz,
                class_id=np.asarray(labels if labels is not None else np.zeros(len(xyz)), np.uint8),
                point_id=np.asarray(ids if ids is not None else np.arange(1, len(xyz)+1), np.uint32))


class GeometryTests(unittest.TestCase):
    def test_large_world_coordinates_and_translation_use_the_same_frame(self):
        origin = np.array([3820000., 1720000., -330.])
        axes = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        a = sample(origin + [[0., 0., 0.], [.003, .002, .005]], [1, 3], [51, 2**32-1])
        b = sample(origin + [[.003, .002, .005], [.006, .004, .010]], [3, 1], [2**32-1, 51])
        original = {k: arr.copy() for k, arr in a.items()}
        pair = _prepare(a, b, axes)
        first, second = pair
        np.testing.assert_allclose(first.xyz[1], second.xyz[0], atol=1e-9)
        np.testing.assert_allclose(first.xyz[1]-first.xyz[0], [.002, -.003, .005], atol=1e-8)
        self.assertNotEqual(first.xyz[0, 0], second.xyz[1, 0])
        np.testing.assert_array_equal(first.world_center, second.world_center)
        self.assertEqual(first.radius, second.radius)
        np.testing.assert_array_equal(first.ids, original["point_id"])
        for key in original:
            np.testing.assert_array_equal(original[key], a[key])
        a["class_id"][:] = 0
        a["point_id"][:] = 0
        np.testing.assert_array_equal(first.codes, [1, 3])
        np.testing.assert_array_equal(first.ids, [51, 2**32-1])

    def test_unequal_samples_share_pixel_scale_and_fit_both_at_all_presets(self):
        a = sample([[-150, 0, 0], [0, 1, 1], [0, -1, -1]])
        b = sample([[0, 1, 1], [152, -2, 2]], ids=[2, 4])
        pair = _prepare(a, b, np.eye(3))
        for w, h in ((274, 238), (429, 399)):
            for angles in _VIEWS.values():
                cam = Camera(*angles)
                cam = _fit(cam, _extents(pair, cam), pair[0].radius, w, h)
                self.assertEqual(*(pixels_per_unit(s, w, h, cam) for s in pair))
                left, right = [project_scene(s, w, h, cam) for s in pair]
                np.testing.assert_allclose([a[1] for a in left], [b[0] for b in right])
                for x, y, _ in (left, right):
                    self.assertTrue(np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)))
                if angles == _VIEWS["断面"]:
                    self.assertGreater(left[0][1], left[0][2])  # +u to the right
                    self.assertLess(left[1][1], left[1][2])  # +h upward
                    self.assertGreater(np.ptp(np.r_[left[0], right[0]]), .7*min(w, h))

    def test_all_colors_and_unlabelled_are_consistent_with_the_editor(self):
        data = sample([[0., y, 0.] for y in range(8)], range(8))
        scene, missing = _prepare(data, None, np.eye(3))
        self.assertIsNone(missing)
        ppm, ids = render_scene(scene, 301, 239, Camera(90, 0), return_ids=True)
        image = np.frombuffer(ppm.split(b"\n", 3)[3], dtype=np.uint8).reshape(239, 301, 3)
        for key, color in {0: "#7b9faf", **CLASS_COLORS}.items():
            self.assertEqual(_COLORS[key], color)
            self.assertTrue((ids == key+1).any())
            self.assertTrue(np.all(image[ids == key+1] == list(bytes.fromhex(color[1:]))))

    def test_empty_missing_singleton_and_invalid_rows(self):
        self.assertEqual(_prepare({}, sample([]), None), (None, None))
        good = sample([[5, 7, 9]])
        pair = _prepare(None, good, np.eye(3))
        cam = _fit(Camera(), _extents(pair, Camera()), pair[1].radius, 401, 351)
        x, y, _ = project_scene(pair[1], 401, 351, cam)
        self.assertEqual((x[0], y[0]), (200, 175))
        for invalid in (dict(xyz=[[np.nan, 3, 5]]), dict(class_id=[-1]),
                        dict(class_id=[8]), dict(class_id=[1, 1]), dict(point_id=[1.5])):
            with self.assertRaises(ValueError):
                _prepare({**good, **invalid}, None, np.eye(3))
        with self.assertRaises(ValueError):
            _prepare(good, good, np.ones((3, 3)))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        for target in ("tk.Frame", "tk.Canvas", "tk.Label", "ttk.Button", "tk.PhotoImage"):
            context = patch("src.augment_canvas." + target, side_effect=lambda *args, **kw: Mock())
            context.start()
            self.addCleanup(context.stop)
        c = self.comparison = Comparison(Mock())
        c.canvas.winfo_width.return_value = 550
        c.canvas.winfo_height.return_value = 300
        self.data = sample([[0, -1, -1], [0, 1, 1]], [1, 2])

    def test_empty_then_both_then_missing_and_clear_before_timer(self):
        c = self.comparison
        c.frame.pack.assert_called_once_with(expand=True, fill="both")
        c._paint()
        self.assertEqual(len(c._photos), 0)
        c.set_data(self.data, self.data, np.eye(3))
        c._paint()
        self.assertEqual(len(c._photos), 2)
        c.set_data(self.data, sample([]), np.eye(3))
        c._paint()
        self.assertEqual(len(c._photos), 1)
        c.set_data(self.data, self.data, np.eye(3))
        c.clear("已清空")
        c._paint()
        self.assertEqual(len(c._photos), 0)
        self.assertEqual(c.canvas.create_text.call_args.kwargs["text"], "已清空")

    def test_linked_mouse_actions_coalesce_then_reset(self):
        c = self.comparison
        c.set_data(self.data, self.data, np.eye(3))
        c._paint()
        width, _, w, _ = c._layout()
        left = Event(x=58, y=_HEADER+59, delta=120)
        right = Event(x=width-w+58, y=left.y, delta=120)
        c._wheel(left)
        changed = c.camera
        self.assertEqual(changed.zoom, 1.2)
        self.assertNotEqual(changed.pan_x, 0.)
        c.reset()
        c._wheel(right)
        self.assertEqual(c.camera, changed)
        old_count = c.frame.after.call_count
        c._start(left, "rotate")
        c._motion(Event(x=100, y=2000))
        c._stop(None)
        self.assertEqual(c.camera.elevation, 90.)
        c._start(left, "pan")
        c._motion(Event(x=left.x+15, y=left.y+6))
        self.assertAlmostEqual(c.camera.pan_x, changed.pan_x+15)
        self.assertEqual(c.frame.after.call_count, old_count)
        c.preset("侧视")
        self.assertEqual(c.camera, Camera(*_VIEWS["侧视"]))
        c._paint()
        c._wheel(Event(x=width//2, y=left.y, delta=120))
        self.assertIsNone(c._timer)

    def test_dispose_cancels_pending_render(self):
        c = self.comparison
        c.set_data(self.data, self.data, np.eye(3))
        token = c._timer
        c._dispose(Event(widget=c.frame))
        c.frame.after_cancel.assert_called_once_with(token)
        c._schedule()
        c._paint()
        self.assertIsNone(c._timer)
        self.assertEqual(c._scenes, (None, None))
        c.canvas.create_image.assert_not_called()


if __name__ == "__main__":
    unittest.main()
