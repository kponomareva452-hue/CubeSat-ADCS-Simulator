"""Educational proportional-derivative attitude feedback."""

import numpy as np
from .quaternion import error_vector, rotate, conjugate


def attitude_torque(craft, state, target, target_rate=None, target_acceleration=None, *, braking=False):
    """Command torque on the body; actual limits are applied by the dynamics."""
    q, omega, h = state[:4], state[4:7], state[7:]
    j = craft.inertia
    # Cancel the rotating-frame momentum term in the simplified model.
    coupling = np.cross(omega, j*omega+h)
    if braking:
        return coupling - 0.20*j*omega

    # Desired rate starts in the reference body frame and is mapped to the
    # current body frame before subtraction.
    target_rate = np.zeros(3) if target_rate is None else target_rate
    goal_rate_body = rotate(conjugate(q), rotate(target, target_rate))
    target_acceleration = (np.zeros(3) if target_acceleration is None else target_acceleration)
    goal_acc_body = rotate(conjugate(q), rotate(target, target_acceleration))
    err = error_vector(q, target)
    # Axis-scaled PD gains for an approximate critically damped response.
    natural_frequency = 0.35
    acceleration = (goal_acc_body + natural_frequency**2*err
                    + 2*natural_frequency*(goal_rate_body-omega))
    return coupling + j*acceleration
