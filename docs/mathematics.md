# Mathematics and engineering design

## 1. What is attitude?

Attitude is the orientation of the spacecraft, independent of its position. The
simulator stores an active unit quaternion q = [w, x, y, z], mapping a vector
from the body frame into the inertial frame. R(q) is the corresponding rotation
matrix. The camera points along +Z in the body frame, so its inertial boresight
is R(q)[0, 0, 1].

A quaternion contains four coordinates constrained by w²+x²+y²+z² = 1.
The q and -q representations describe the same physical orientation. A sign
flip is not a physical rotation. Using a continuous lift of the quaternion
path prevents artificial sign flips in the component telemetry.

For a unit axis n and rotation angle θ, q = [cos(θ/2), n sin(θ/2)].
The Hamilton product composes rotations. Quaternion attitude propagation is:

    dq/dt = 1/2 q ⊗ [0, ω]

where ω is body angular velocity in radians per second. It is well-defined
at a 90° pitch, unlike an Euler-angle-based representation that can be singular.

## 2. How the wheels exchange momentum

The mass distribution is approximated by a uniform rectangular box with
principal moments of inertia Jx = m(b²+c²)/12, Jy = m(a²+c²)/12 and
Jz = m(a²+b²)/12. The diagonal matrix J represents the body including the
locked-wheel contribution; h represents additional wheel momentum along the
three body axes.

The total body-coordinate momentum is H = Jω + h. With no external torque,
its inertial-coordinate counterpart R(q)H should remain constant.

If u is the torque exerted on the spacecraft body by the wheels:

    J dω/dt = u − ω × (Jω + h)
    dh/dt   = −u

The second equation demonstrates equal and opposite angular momentum exchange.
The cross product is needed because the body coordinate axes rotate.

One wheel may saturate if it cannot hold further momentum. Within each time
step, the simulation bounds u so that |u_i| is no greater than the chosen
motor torque limit and |h_i − u_i dt| stays within the illustrative capacity.
The model does not silently reset wheel momentum to zero.

The solver uses fourth-order Runge-Kutta on the combined state, followed by
quaternion normalization. The telemetry records **both** the drift before
normalization and the unit-norm error afterward. The latter is not an
independent accuracy certificate: normalization deliberately removes radial
drift. Conserved total inertial angular momentum provides an additional check.

## 3. Feedback and phase switching

The first portion of detumbling reduces angular velocity. Once sufficiently
slow, the controller computes q_error = conjugate(q_current) ⊗ q_target,
chooses its equivalent sign with a nonnegative scalar component and uses its
rotation vector 2 log(q_error) as the shortest body-frame attitude error.

The model uses proportional and derivative feedback on this rotation vector
and angular-rate error. The reference motion is converted to the current
body frame before comparison. The simulated reference acceleration and
rotating-frame momentum term are included in the requested torque, which
is then bounded by the actuator model.

The pointing phase starts only after the lock conditions have held for two
seconds. If lock is not achieved within the detumble time limit, the
simulation stops and reports an incomplete mission.

## 4. SLERP and SQUAD

SLERP (spherical linear interpolation) moves between two unit quaternions
along a great-circle arc. For two sign-aligned quaternions a and b, and
α = arccos(a·b):

    SLERP(a,b,t) = [sin((1−t)α)a + sin(tα)b] / sin(α)

Near-identical quaternions use normalized linear interpolation for numerical
stability. SQUAD uses two quaternion keys and two tangent-control orientations:

    SQUAD(a,b,ca,cb,t) =
        SLERP(SLERP(a,b,t), SLERP(ca,cb,t), 2t(1−t))

For equally timed internal keys, each tangent control is constructed using
the quaternion logarithms of the neighboring relative rotations. Endpoint
controls cancel the start and end velocity. Internally, SQUAD preserves the
chosen quaternion signs rather than independently choosing shortest arcs for
each nested interpolation; doing the latter can produce sudden jumps when
control quaternions are far apart.

With the scheduled non-antipodal keys, the curve passes through every key
and the incoming and outgoing angular rates agree at the internal
waypoints. More extreme rotations may require additional keys.

## 5. How to explore the project

- Change the initial body rate in mission.py and inspect the angular velocity plot.
- Change the time between reference orientations and compare tracking errors.
- Change the illustrative momentum limit in dynamics.py; observe cases where
  the mission cannot stabilize.
- Repeat with a smaller integration time step and compare final attitude and
  inertial momentum error.
- Explain the distinction between an exact reference waypoint and the
  actual tracked attitude.

These experiments are educational numerical simulations. Real satellites also
need sensing, filtering, orbital geometry, disturbance rejection and validated
hardware models. Neither the simulation nor its numerical error is a guarantee
of flight performance.
