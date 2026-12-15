import unittest

import numpy as np

from src.projection import BACKGROUND, fit_bounds, raster_ppm


def pixels(x, y, w=5, h=5, box=(0, 1, 0, 1)):
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    data = raster_ppm(x, y, w, h, box)
    assert data.startswith(header)
    return np.frombuffer(data, np.uint8, offset=len(header)).reshape(h, w, 3)


class ProjectionTest(unittest.TestCase):
    def test_corners_and_y_orientation(self):
        img = pixels([0., 1.], [1., 0.])
        occupancy = (img != BACKGROUND).any(axis=-1)
        self.assertEqual(np.argwhere(occupancy).tolist(), [[0, 0], [4, 4]])

    def test_clip_before_rounding_and_invalid_data(self):
        img = pixels([0, 1.000001, -0.000001, np.nan], [-np.inf, 0, 0, 0])
        self.assertTrue((img == BACKGROUND).all())
        self.assertTrue((pixels([], []) == BACKGROUND).all())

    def test_mono_density_and_one_pixel_view(self):
        x = [0, 0.5, 0.5] + [1.] * 10_000
        img = pixels(x, [0.] * len(x))
        self.assertTrue(np.all(img[-1, 0] > BACKGROUND))
        self.assertTrue(np.all(img[-1, 2] > img[-1, 0]))
        self.assertTrue(np.all(img[-1, 4] > img[-1, 2]))
        self.assertEqual(pixels(x, [0.] * len(x), 1, 1).shape, (1, 1, 3))

    def test_fit_bounds(self):
        x0, x1, y0, y1 = fit_bounds([1, 2, 1000], [0, 8, np.nan], 101, 51, equal=True)
        self.assertGreater(x1, 2)
        self.assertLess(x1, 1000)
        self.assertLess(y0, 0)
        self.assertGreater(y1, 8)
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 2)
        for x, y in (([], []), ([1], [2])):
            a, b, c, d = fit_bounds(x, y, 300, 200)
            self.assertTrue(a < b and c < d)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            raster_ppm([1], [], 50, 50, (0, 1, 0, 1))
        with self.assertRaises(ValueError):
            raster_ppm([], [], 50, 50, (0, 0, 0, 1))


if __name__ == "__main__":
    unittest.main()
