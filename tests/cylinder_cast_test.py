import unittest

import numpy as np

from cylinder_cast import CylinderHit, cylinder_cast, cylinder_cast_many


class TestCylinderCast(unittest.TestCase):

    def test_on_axis_first_hit_wins(self):
        points = np.array([[3.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
        hit = cylinder_cast(points, [0, 0, 0], [1, 0, 0])
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.depth, 3.0)
        np.testing.assert_allclose(hit.point, [3.0, 0.0, 0.0])

    def test_off_axis_within_radius_hits_at_projection_depth(self):
        points = np.array([[5.0, 0.2, 0.0]])
        hit = cylinder_cast(points, [0, 0, 0], [1, 0, 0], radius=0.3)
        self.assertIsNotNone(hit)
        # depth is the projection onto the ray, not the euclidean distance
        self.assertAlmostEqual(hit.depth, 5.0)
        np.testing.assert_allclose(hit.point, [5.0, 0.2, 0.0])

    def test_off_axis_outside_radius_misses(self):
        points = np.array([[5.0, 0.5, 0.0]])
        self.assertIsNone(cylinder_cast(points, [0, 0, 0], [1, 0, 0], radius=0.3))

    def test_boundary_point_counts_as_inside(self):
        # exactly at the radius: inclusive <= semantics
        points = np.array([[4.0, 0.3, 0.0]])
        hit = cylinder_cast(points, [0, 0, 0], [1, 0, 0], radius=0.3)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.depth, 4.0)

    def test_point_behind_origin_misses(self):
        points = np.array([[-1.0, 0.0, 0.0]])
        self.assertIsNone(cylinder_cast(points, [0, 0, 0], [1, 0, 0]))

    def test_beyond_length_misses(self):
        points = np.array([[25.0, 0.0, 0.0]])
        self.assertIsNone(cylinder_cast(points, [0, 0, 0], [1, 0, 0], length=20.0))

    def test_infinite_length(self):
        points = np.array([[50.0, 0.0, 0.0]])
        hit = cylinder_cast(points, [0, 0, 0], [1, 0, 0], length=None)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.depth, 50.0)

    def test_non_unit_direction(self):
        points = np.array([[0.0, 0.0, 7.0]])
        hit = cylinder_cast(points, [0, 0, 0], [0, 0, 5])
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.depth, 7.0)

    def test_empty_cloud_misses(self):
        self.assertIsNone(cylinder_cast(np.empty((0, 3)), [0, 0, 0], [1, 0, 0]))

    def test_zero_direction_raises(self):
        with self.assertRaises(ValueError):
            cylinder_cast(np.array([[1.0, 0.0, 0.0]]), [0, 0, 0], [0, 0, 0])

    def test_zero_radius_raises(self):
        with self.assertRaises(ValueError):
            cylinder_cast(np.array([[1.0, 0.0, 0.0]]), [0, 0, 0], [1, 0, 0], radius=0.0)

    def test_negative_length_raises(self):
        with self.assertRaises(ValueError):
            cylinder_cast(np.array([[1.0, 0.0, 0.0]]), [0, 0, 0], [1, 0, 0], length=-1.0)

    def test_bad_points_shape_raises(self):
        with self.assertRaises(ValueError):
            cylinder_cast(np.array([1.0, 2.0, 3.0]), [0, 0, 0], [1, 0, 0])

    def test_hit_fields_and_unit_normal(self):
        hit = cylinder_cast(np.array([[3.0, 0.0, 0.0]]), [0, 0, 0], [1, 0, 0])
        self.assertIsInstance(hit, CylinderHit)
        self.assertEqual(hit.point.shape, (3,))
        self.assertEqual(hit.normal.shape, (3,))
        self.assertAlmostEqual(np.linalg.norm(hit.normal), 1.0)


class TestCylinderCastNormal(unittest.TestCase):

    def test_normal_of_axis_plane(self):
        y = np.linspace(-0.2, 0.2, 5)
        z = np.linspace(-0.2, 0.2, 5)
        yy, zz = np.meshgrid(y, z, indexing="ij")
        points = np.stack([np.full_like(yy, 5.0), yy, zz], axis=-1).reshape(-1, 3)
        hit = cylinder_cast(points, [0, 0, 0], [1, 0, 0])
        self.assertIsNotNone(hit)
        np.testing.assert_allclose(hit.normal, [-1.0, 0.0, 0.0], atol=1e-6)

    def test_normal_of_slanted_plane(self):
        xs = np.array([-0.15, -0.05, 0.05, 0.15])
        zs = np.array([-0.15, 0.15])
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        points = np.stack([xx, -0.5 * xx + 8.0, zz], axis=-1).reshape(-1, 3)
        hit = cylinder_cast(points, [0, 0, 0], [0, 1, 0])
        self.assertIsNotNone(hit)
        # plane y = -0.5x + 8: normal (0.5, 1, 0)/sqrt(1.25), flipped to face origin
        expected = np.array([-0.5, -1.0, 0.0]) / np.sqrt(1.25)
        np.testing.assert_allclose(hit.normal, expected, atol=1e-6)
        self.assertAlmostEqual(hit.depth, 7.925)

    def test_collinear_patch_fallback_normal(self):
        # slab too thin for a plane: falls back to hit->origin direction
        points = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.1]])
        hit = cylinder_cast(points, [0, 0, 0], [0, 0, 1])
        self.assertIsNotNone(hit)
        np.testing.assert_allclose(hit.normal, [0.0, 0.0, -1.0])


class TestCylinderCastMany(unittest.TestCase):

    def test_many_hits_and_misses(self):
        points = np.array([[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.5, 0.0, 0.0]])
        origins = np.array([[0.0, 0.0, 0.0]] * 3)
        directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        hits = cylinder_cast_many(points, origins, directions, radius=0.3, length=10.0)
        self.assertEqual(len(hits), 3)
        # the near on-axis point (0.5, 0, 0) beats (5, 0, 0) for the +x cast
        self.assertAlmostEqual(hits[0].depth, 0.5)
        self.assertAlmostEqual(hits[1].depth, 6.0)
        self.assertIsNone(hits[2])


if __name__ == '__main__':
    unittest.main()
