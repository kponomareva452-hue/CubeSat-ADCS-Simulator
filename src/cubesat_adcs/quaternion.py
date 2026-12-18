"""Scalar-first Hamilton quaternions, representing active rotations.

Attitude q maps a body-frame vector into the inertial frame. Body angular
velocity is expressed in rad/s, and q_dot = 0.5 * q * [0, omega].
"""

import numpy as np


def normalize(q):
    """Make a finite, nonzero 4-vector into a unit quaternion."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,):
        raise ValueError("Expected four quaternion components")
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Quaternion must have finite, nonzero norm")
    return q / n


def conjugate(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)


def multiply(a, b):
    """Hamilton product: a * b applies rotation b first, then a."""
    w, x, y, z = a
    s, i, j, k = b
    return np.array([
        w*s - x*i - y*j - z*k,
        w*i + x*s + y*k - z*j,
        w*j - x*k + y*s + z*i,
        w*k + x*j - y*i + z*s,
    ])


def inverse(q):
    q = np.asarray(q, dtype=float)
    n2 = np.dot(q, q)
    if not np.isfinite(n2) or n2 == 0:
        raise ValueError("Quaternion inverse requires nonzero finite norm")
    return conjugate(q) / n2


def from_axis_angle(axis, angle):
    """Construct an orientation; angle is in radians."""
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(angle):
        raise ValueError("Expected a 3-vector and finite angle")
    n = np.linalg.norm(axis)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Rotation axis must be finite and nonzero")
    return np.r_[np.cos(angle/2), axis/n * np.sin(angle/2)]


def rotation_matrix(q):
    w, x, y, z = normalize(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def rotate(q, vector):
    return rotation_matrix(q) @ np.asarray(vector, dtype=float)


def align(reference, candidate):
    """q and -q represent the same orientation; choose nearby coordinates."""
    return candidate if np.dot(reference, candidate) >= 0 else -candidate


def log(q):
    """Logarithm of a unit quaternion, returned as a 3-vector."""
    q = normalize(q)
    v = q[1:]
    n = np.linalg.norm(v)
    # Callers align signs before log; the negative identity has no unique axis.
    if n < 1e-14:
        if q[0] < 0:
            raise ValueError("Logarithm at negative identity is ambiguous")
        return v.copy()
    return v * (np.arctan2(n, q[0]) / n)


def exp(v):
    """Exponential of a pure quaternion represented by a 3-vector."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return normalize(np.r_[np.cos(n), v * np.sinc(n/np.pi)])


def error_vector(current, target):
    """Shortest body-frame rotation vector taking current to target."""
    delta = normalize(multiply(conjugate(normalize(current)), normalize(target)))
    if delta[0] < 0:
        delta = -delta
    return 2 * log(delta)


def angle_error(current, target):
    """Geodesic attitude error in radians, in [0, pi]."""
    return np.linalg.norm(error_vector(current, target))


def rate_step(q, omega, dt):
    """Exact update for constant body angular velocity over dt."""
    return normalize(multiply(normalize(q), exp(np.asarray(omega)*dt/2)))
