"""SLERP and equal-duration SQUAD reference trajectories."""

import numpy as np
from .quaternion import align, conjugate, exp, log, multiply, normalize, error_vector


def slerp(a, b, t):
    """Shortest-arc spherical linear interpolation, for t in [0, 1]."""
    if not 0 <= t <= 1:
        raise ValueError("Interpolation fraction must be in [0, 1]")
    a = normalize(a)
    return _slerp_lift(a, align(a, normalize(b)), t)


def _slerp_lift(a, b, t):
    """Interpolate already chosen signs on S3, retaining the curve lift."""
    d = np.clip(np.dot(a, b), -1.0, 1.0)
    if d > 1 - 1e-10:
        return normalize((1-t)*a + t*b)
    if d < -1 + 1e-10:
        raise ValueError("Antipodal lifted arc: insert an intermediate waypoint")
    theta = np.arccos(d)
    return normalize((np.sin((1-t)*theta)*a + np.sin(t*theta)*b)/np.sin(theta))


def squad(a, b, ca, cb, t):
    """Interpolate key orientations a, b and their tangent controls."""
    if not 0 <= t <= 1:
        raise ValueError("Interpolation fraction must be in [0, 1]")
    a, b, ca, cb = map(normalize, (a, b, ca, cb))
    return _slerp_lift(_slerp_lift(a, b, t), _slerp_lift(ca, cb, t), 2*t*(1-t))


class SquadPath:
    """Sign-continuous keys, uniform segment time, rest at both endpoints.

    C1 continuity is expected for ordinary, non-antipodal adjacent keys.
    Extremely distant or ambiguous rotations should be split into extra keys.
    """

    def __init__(self, keys, segment_seconds):
        if len(keys) < 2 or not np.isfinite(segment_seconds) or segment_seconds <= 0:
            raise ValueError("Provide at least two keys and a positive segment time")
        self.keys = [normalize(keys[0])]
        for key in keys[1:]:
            self.keys.append(align(self.keys[-1], normalize(key)))
        self.segment_seconds = float(segment_seconds)
        self.duration = (len(self.keys)-1)*self.segment_seconds
        self.controls = []
        for i, key in enumerate(self.keys):
            back = log(multiply(conjugate(key), self.keys[i-1])) if i else np.zeros(3)
            forward = (log(multiply(conjugate(key), self.keys[i+1]))
                       if i < len(self.keys)-1 else np.zeros(3))
            # The endpoint tangent cancels the velocity of the key-to-key arc.
            factor = -0.5 if i in (0, len(self.keys)-1) else -0.25
            self.controls.append(normalize(multiply(key, exp(factor*(back+forward)))))

    def at(self, seconds):
        t = np.clip(seconds, 0, self.duration) / self.segment_seconds
        i = min(int(t), len(self.keys)-2)
        return squad(self.keys[i], self.keys[i+1],
                     self.controls[i], self.controls[i+1], float(t-i))

    def rate(self, seconds, epsilon=0.01):
        """Numerical reference angular rate in the reference body frame."""
        if seconds <= 0 or seconds >= self.duration:
            return np.zeros(3)
        delta = min(epsilon, seconds, self.duration-seconds)
        q = self.at(seconds)
        # Central difference in the tangent space at q.
        return (error_vector(q, self.at(seconds+delta)) -
                error_vector(q, self.at(seconds-delta))) / (2*delta)

    def acceleration(self, seconds, epsilon=0.05):
        """Central difference of reference body rate, away from endpoints."""
        if seconds <= 0 or seconds >= self.duration:
            return np.zeros(3)
        delta = min(epsilon, seconds, self.duration-seconds)
        return (self.rate(seconds+delta)-self.rate(seconds-delta))/(2*delta)
