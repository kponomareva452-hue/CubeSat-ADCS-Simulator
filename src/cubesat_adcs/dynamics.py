"""Rigid body and idealised reaction-wheel momentum exchange.

State: [q_w, q_x, q_y, q_z, omega_x, omega_y, omega_z, h_x, h_y, h_z]
All vectors (except the attitude quaternion) are in body coordinates.
This model omits orbit propagation, disturbances, sensors and motor electrical
dynamics. Parameters are illustrative, not specifications for flight hardware.
"""

from dataclasses import dataclass
import numpy as np
from .quaternion import multiply, normalize, rotate


@dataclass(frozen=True)
class Spacecraft:
    mass: float = 5.0
    dimensions: tuple = (0.10, 0.10, 0.30)
    max_torque: float = 0.003     # N m per wheel; illustrative
    max_momentum: float = 0.055    # N m s per wheel; illustrative

    @property
    def inertia(self):
        """Diagonal moment of inertia of a uniform cuboid (kg m^2)."""
        x, y, z = self.dimensions
        return self.mass/12 * np.array([y*y+z*z, x*x+z*z, x*x+y*y])

    def __post_init__(self):
        if (len(self.dimensions) != 3 or
            not all(np.isfinite(v) and v > 0 for v in
                    (self.mass, *self.dimensions, self.max_torque, self.max_momentum))):
            raise ValueError("Spacecraft parameters must be finite and positive")

    def limit_torque(self, requested, h, dt):
        """Limit motor/body torque and stop wheel momentum from exceeding capacity."""
        # h_dot = -u => -hmax <= h - u*dt <= hmax
        lower = np.maximum(-self.max_torque, (h-self.max_momentum)/dt)
        upper = np.minimum(self.max_torque, (h+self.max_momentum)/dt)
        return np.clip(requested, lower, upper)

    def derivative(self, state, torque):
        q, omega, h = state[:4], state[4:7], state[7:]
        j = self.inertia
        q_dot = 0.5 * multiply(q, np.r_[0.0, omega])
        omega_dot = (torque - np.cross(omega, j*omega+h))/j
        return np.r_[q_dot, omega_dot, -torque]

    def step(self, state, requested, dt):
        """Fourth-order Runge-Kutta with held torque and unit projection."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Integration time step must be positive")
        state = np.asarray(state, dtype=float)
        if state.shape != (10,) or not np.isfinite(state).all():
            raise ValueError("State must have ten finite components")
        torque = self.limit_torque(np.asarray(requested), state[7:], dt)
        k1 = self.derivative(state, torque)
        k2 = self.derivative(state+dt*k1/2, torque)
        k3 = self.derivative(state+dt*k2/2, torque)
        k4 = self.derivative(state+dt*k3, torque)
        nxt = state + dt/6*(k1+2*k2+2*k3+k4)
        norm_drift = abs(np.linalg.norm(nxt[:4])-1)
        nxt[:4] = normalize(nxt[:4])
        return nxt, torque, norm_drift

    def inertial_momentum(self, state):
        """Total body + wheel angular momentum, in inertial coordinates."""
        return rotate(state[:4], self.inertia*state[4:7]+state[7:])
