import unittest
import numpy as np
from cubesat_adcs.quaternion import from_axis_angle, angle_error, multiply
from cubesat_adcs.interpolation import slerp, SquadPath


class InterpolationTests(unittest.TestCase):
    def setUp(self):
        self.keys = [
            [1, 0, 0, 0],
            from_axis_angle([0, 1, 0], np.pi/2),
            multiply(from_axis_angle([0, 0, 1], 0.9),
                     from_axis_angle([1, 0, 0], -0.95)),
            from_axis_angle([1, -1, 0.35], 1.15),
        ]
        self.path = SquadPath(self.keys, 40)

    def test_slerp_endpoints_and_halfway(self):
        a, b = self.keys[:2]
        self.assertLess(angle_error(a, slerp(a, b, 0)), 1e-12)
        self.assertLess(angle_error(b, slerp(a, b, 1)), 1e-12)
        self.assertAlmostEqual(angle_error(a, slerp(a, b, 0.5)), np.pi/4, places=12)

    def test_slerp_equivalent_sign_and_bounds(self):
        a = np.asarray(self.keys[1])
        self.assertLess(angle_error(a, slerp(a, -a, .5)), 1e-12)
        with self.assertRaises(ValueError):
            slerp(a, a, 1.1)

    def test_squad_passes_each_key(self):
        for i, key in enumerate(self.keys):
            self.assertLess(angle_error(self.path.at(40*i), key), 1e-12)

    def test_squad_continuity_and_norm(self):
        prev = self.path.at(0)
        for t in np.linspace(0, self.path.duration, 2001):
            now = self.path.at(t)
            self.assertAlmostEqual(np.linalg.norm(now), 1.0, places=13)
            self.assertLess(angle_error(prev, now), 0.01)
            prev = now

    def test_squad_rate_continuity_at_interior_keys(self):
        for t in [40, 80]:
            np.testing.assert_allclose(self.path.rate(t-0.002),
                                       self.path.rate(t+0.002), atol=3e-5)

    def test_squad_is_at_rest_at_endpoints(self):
        self.assertLess(np.linalg.norm(self.path.rate(0.001)), 1e-5)
        self.assertLess(np.linalg.norm(self.path.rate(119.999)), 1e-5)

    def test_sign_flipped_keys_produce_same_path(self):
        other = SquadPath([np.asarray(k)*(-1)**i for i, k in enumerate(self.keys)], 40)
        for t in np.linspace(0, 120, 25):
            self.assertLess(angle_error(self.path.at(t), other.at(t)), 1e-12)
