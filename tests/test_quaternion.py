import unittest
import numpy as np
from cubesat_adcs import quaternion as q


class QuaternionTests(unittest.TestCase):
    def test_inverse_of_nonunit_quaternion(self):
        a = np.array([3., 1., -2., 4.])
        np.testing.assert_allclose(q.multiply(a, q.inverse(a)), [1, 0, 0, 0], atol=1e-12)

    def test_invalid_quaternion(self):
        with self.assertRaises(ValueError):
            q.normalize([0, 0, 0, 0])
        with self.assertRaises(ValueError):
            q.normalize([1, 2, 3])
        with self.assertRaises(ValueError):
            q.normalize([np.nan, 0, 0, 0])

    def test_vertical_pitch_without_singularity(self):
        a = q.from_axis_angle([0, 1, 0], np.pi/2)
        np.testing.assert_allclose(q.rotate(a, [0, 0, 1]), [1, 0, 0], atol=1e-12)

    def test_rotation_matrix_is_proper(self):
        m = q.rotation_matrix(q.from_axis_angle([1, 2, 3], 1.7))
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(m), 1.0, places=12)

    def test_composition_order(self):
        a = q.from_axis_angle([1, 0, 0], 0.7)
        b = q.from_axis_angle([0, 1, 0], -1.2)
        v = [0.2, 0.4, -0.5]
        np.testing.assert_allclose(q.rotate(q.multiply(a, b), v),
                                   q.rotate(a, q.rotate(b, v)), atol=1e-12)

    def test_rotation_reversal_preserves_vector(self):
        a = q.from_axis_angle([1, 2, 3], 2.4)
        v = [1., -4., 7.]
        np.testing.assert_allclose(q.rotate(q.inverse(a), q.rotate(a, v)), v, atol=1e-12)

    def test_sign_equivalence_and_shortest_error(self):
        a = q.from_axis_angle([0, 0, 1], np.deg2rad(350))
        np.testing.assert_allclose(q.error_vector([1, 0, 0, 0], a),
                                   [0, 0, np.deg2rad(-10)], atol=1e-12)
        self.assertLess(q.angle_error(a, -a), 1e-12)

    def test_unit_norm_over_5000_steps(self):
        a = np.array([1., 0, 0, 0])
        w = [0.31, 0.42, -0.83]
        for _ in range(5000):
            a = q.rate_step(a, w, 0.01)
            self.assertAlmostEqual(np.linalg.norm(a), 1.0, places=13)
        expected = q.from_axis_angle(w, np.linalg.norm(w)*50)
        self.assertLess(q.angle_error(a, expected), 1e-10)
