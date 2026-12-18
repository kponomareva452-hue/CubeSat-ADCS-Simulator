"""Two-phase educational mission and telemetry recording."""

from dataclasses import dataclass
import numpy as np
from .quaternion import from_axis_angle, rotate, multiply, angle_error
from .interpolation import SquadPath
from .dynamics import Spacecraft
from .control import attitude_torque


@dataclass
class MissionResult:
    time: np.ndarray
    state: np.ndarray
    target: np.ndarray
    torque: np.ndarray
    drift: np.ndarray
    boresight: np.ndarray
    reference_boresight: np.ndarray
    error_deg: np.ndarray
    momentum_error: np.ndarray
    lock_time: float | None
    slew_start: float | None
    waypoint_times: list
    waypoint_names: list
    craft: Spacecraft

    def summary(self):
        return {
            "duration_s": float(self.time[-1]),
            "stabilization_s": self.lock_time,
            "slew_start_s": self.slew_start,
            "final_error_deg": float(self.error_deg[-1]),
            "final_rate_deg_s": float(np.degrees(np.linalg.norm(self.state[-1, 4:7]))),
            "max_pre_normalization_drift": float(np.max(self.drift)),
            "max_unit_norm_error": float(np.max(abs(np.linalg.norm(self.state[:, :4], axis=1)-1))),
            "max_momentum_error_nms": float(np.max(self.momentum_error)),
            "peak_wheel_momentum_nms": float(np.max(np.abs(self.state[:, 7:]))),
            "mission_complete": bool(self.slew_start is not None and
                self.error_deg[-1] < 0.2 and
                np.degrees(np.linalg.norm(self.state[-1, 4:7])) < 0.1),
        }


def simulate(dt=0.05, craft=None, segment_seconds=40.0, max_detumble=160.0):
    """Track attitudes in a fixed inertial frame (synthetic camera targets).

    Phase 1 brakes until low rate, then uses shortest-path feedback to hold
    the Earth-reference attitude for two seconds within the lock thresholds.
    Phase 2 follows a SQUAD reference without prescribing the actual attitude.
    Wheel saturation or unsuccessful stabilization can prevent mission completion.
    """
    craft = Spacecraft() if craft is None else craft
    if not (0 < dt <= 0.1) or segment_seconds <= 0 or max_detumble <= 0:
        raise ValueError("Use 0 < dt <= 0.1 s and positive mission durations")

    identity = np.array([1., 0., 0., 0.])
    # Synthetic orientations: +Z body camera faces +Z inertial at lock.
    keys = [identity,
            from_axis_angle([0, 1, 0], np.pi/2),
            multiply(from_axis_angle([0, 0, 1], 0.9),
                     from_axis_angle([1, 0, 0], -0.95)),
            from_axis_angle([1, -1, 0.35], 1.15)]
    names = ["Earth reference", "Deep-space calibration",
             "Earth observation", "Ground station reference"]
    path = SquadPath(keys, segment_seconds)
    state = np.r_[from_axis_angle([1, 0.4, -0.7], 1.6),
                  [0.62, -0.50, 0.43], np.zeros(3)]
    initial_momentum = craft.inertial_momentum(state)
    goal = identity
    t = 0.0
    lock_time = None
    slew_start = None
    low_rate = False
    hold = 0.0
    last_torque = np.zeros(3)
    last_drift = 0.0
    times, states, goals, torques, drifts, errors, momenta = [], [], [], [], [], [], []
    while True:
        t = len(times)*dt
        if not low_rate and np.linalg.norm(state[4:7]) < 0.08:
            low_rate = True
        if slew_start is None:
            err = np.degrees(angle_error(state[:4], identity))
            if err < 0.5 and np.degrees(np.linalg.norm(state[4:7])) < 0.2:
                hold += dt
                if hold >= 2.0:
                    lock_time = t-hold+dt
                    slew_start = t
            else:
                hold = 0.0

        goal = identity if slew_start is None else path.at(t-slew_start)
        goal_rate = np.zeros(3) if slew_start is None else path.rate(t-slew_start)
        times.append(t)
        states.append(state.copy())
        goals.append(goal.copy())
        torques.append(last_torque.copy())
        drifts.append(last_drift)
        errors.append(np.degrees(angle_error(state[:4], goal)))
        momenta.append(np.linalg.norm(craft.inertial_momentum(state)-initial_momentum))

        if slew_start is None and t >= max_detumble:
            break
        if slew_start is not None and t >= slew_start+path.duration+25.0:
            break
        goal_acc = np.zeros(3) if slew_start is None else path.acceleration(t-slew_start)
        requested = attitude_torque(craft, state, goal, goal_rate, goal_acc,
                                    braking=slew_start is None and not low_rate)
        state, last_torque, last_drift = craft.step(state, requested, dt)
    states, goals = np.array(states), np.array(goals)
    camera = np.array([0., 0., 1.])
    return MissionResult(
        np.array(times), states, goals, np.array(torques), np.array(drifts),
        np.array([rotate(q, camera) for q in states[:, :4]]),
        np.array([rotate(q, camera) for q in goals]),
        np.array(errors), np.array(momenta), lock_time, slew_start,
        [slew_start+i*segment_seconds for i in range(len(keys))] if slew_start is not None else [],
        names, craft,
    )
