import unittest
import numpy as np
from cubesat_adcs.dynamics import Spacecraft
from cubesat_adcs.quaternion import from_axis_angle


class DynamicsTests(unittest.TestCase):
    def test_uniform_cuboid_inertia(self):
        np.testing.assert_allclose(Spacecraft().inertia,
                                   [5/12*.10, 5/12*.10, 5/12*.02])

    def test_step_reaction_is_equal_and_opposite(self):
        c = Spacecraft()
        s = np.r_[1., 0, 0, 0, np.zeros(6)]
        u = np.array([.001, 0, 0])
        result, torque, _ = c.step(s, u, .05)
        np.testing.assert_allclose(c.inertia*result[4:7], -result[7:], atol=1e-12)
        np.testing.assert_allclose(torque, u, atol=1e-12)

    def test_saturation_bounds(self):
        c = Spacecraft()
        s = np.r_[1., 0, 0, 0, np.zeros(3), c.max_momentum-1e-5, 0, 0]
        nxt, torque, _ = c.step(s, [-1., 1., 1.], .1)
        self.assertLessEqual(np.max(abs(nxt[7:])), c.max_momentum+1e-12)
        self.assertLessEqual(np.max(abs(torque)), c.max_torque+1e-12)
        self.assertAlmostEqual(nxt[7], c.max_momentum, places=12)

    def test_conservation_under_internal_torque(self):
        c = Spacecraft()
        s = np.r_[from_axis_angle([1, 2, 3], .7), [.3, -.2, .4], [.01, 0, .002]]
        h0 = c.inertial_momentum(s)
        for _ in range(1000):
            s, _, _ = c.step(s, [.001, -.001, .0005], .01)
        np.testing.assert_allclose(c.inertial_momentum(s), h0, atol=1e-9)
