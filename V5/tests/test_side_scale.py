import math
import unittest

import numpy as np

from src.side_detail import equal_fit, metric_bounds, view_scale


class SideScaleTest(unittest.TestCase):
    def assert_metric(self, bounds, w, h, scale):
        x0, x1, y0, y1 = bounds
        self.assertAlmostEqual((x1 - x0) / (w - 1), scale)
        self.assertAlmostEqual((y1 - y0) / (h - 1), scale)
        self.assertAlmostEqual(view_scale(bounds, w, h), scale)

    def test_fit_narrow_slice_leaves_horizontal_space(self):
        b = equal_fit((-5.2, -4.8, -3, -1), 501, 201)
        np.testing.assert_allclose(b, (-7.5, -2.5, -3, -1))
        self.assert_metric(b, 501, 201, .01)
        # A 0.4-long section occupies 40 pixels of this 500-pixel axis.
        self.assertAlmostEqual(.4 / view_scale(b, 501, 201), 40)

    def test_fit_long_slice_leaves_vertical_space(self):
        b = equal_fit((0, 4, -.1, .1), 81, 201)
        np.testing.assert_allclose(b, (0, 4, -5, 5))
        self.assert_metric(b, 81, 201, .05)

    def test_fit_preserves_all_boundaries_including_floating_point_edges(self):
        original = (3.01, 5.07, -2.18, .02)
        for w, h in ((640, 360), (641, 2000), (2, 2)):
            b = equal_fit(original, w, h)
            self.assertLessEqual(b[0], original[0])
            self.assertGreaterEqual(b[1], original[1])
            self.assertLessEqual(b[2], original[2])
            self.assertGreaterEqual(b[3], original[3])
            self.assert_metric(b, w, h, view_scale(original, w, h))

    def test_resize_and_shift_preserve_physical_lengths_after_zoom(self):
        b = equal_fit((4, 8, -.3, .2), 401, 241)
        scale = view_scale(b, 401, 241) * .75
        for cx, cy, w, h in ((6, -.05, 401, 241), (7, -.3, 127, 881), (5, -.3, 921, 177)):
            b = metric_bounds(cx, cy, scale, w, h)
            self.assertAlmostEqual((b[0] + b[1]) / 2, cx)
            self.assertAlmostEqual((b[2] + b[3]) / 2, cy)
            self.assert_metric(b, w, h, scale)
            self.assertAlmostEqual(.15 * (w - 1) / (b[1] - b[0]), 20)
            self.assertAlmostEqual(.15 * (h - 1) / (b[3] - b[2]), 20)

    def test_invalid_view_is_rejected(self):
        for b in ((2, 1, 0, 1), (1, 1, 0, 1), (0, 1, 0, math.nan)):
            with self.assertRaises(ValueError):
                equal_fit(b, 120, 120)
        for scale in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                metric_bounds(0, 0, scale, 120, 120)
        with self.assertRaises(ValueError):
            metric_bounds(0, 0, .002, 1, 120)


if __name__ == "__main__":
    unittest.main()
