import unittest
import numpy as np
from cubesat_adcs.mission import simulate
from cubesat_adcs.dynamics import Spacecraft


class MissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = simulate()

    def test_default_mission_completes(self):
        r = self.result
        self.assertTrue(r.summary()["mission_complete"])
        self.assertIsNotNone(r.lock_time)
        self.assertLess(r.lock_time, 120)
        self.assertLess(r.error_deg[-1], 0.2)

    def test_norm_and_momentum_conservation(self):
        r = self.result
        self.assertLess(np.max(abs(np.linalg.norm(r.state[:, :4], axis=1)-1)), 1e-12)
        self.assertLess(np.max(r.drift), 1e-8)
        self.assertLess(np.max(r.momentum_error), 1e-7)

    def test_hardware_limits(self):
        r = self.result
        self.assertLessEqual(np.max(abs(r.torque)), r.craft.max_torque+1e-12)
        self.assertLessEqual(np.max(abs(r.state[:, 7:])), r.craft.max_momentum+1e-12)

    def test_smooth_pointing_with_small_tracking_error(self):
        r = self.result
        phase2 = r.time >= r.slew_start
        self.assertLess(np.max(r.error_deg[phase2]), 0.5)
        self.assertLess(np.max(np.linalg.norm(np.diff(r.target, axis=0), axis=1)), .01)
        np.testing.assert_allclose(np.linalg.norm(r.boresight, axis=1), 1, atol=1e-12)

    def test_insufficient_wheel_capacity_does_not_fake_success(self):
        r = simulate(dt=.1, craft=Spacecraft(max_momentum=.0001), max_detumble=10)
        self.assertIsNone(r.slew_start)
        self.assertFalse(r.summary()["mission_complete"])
