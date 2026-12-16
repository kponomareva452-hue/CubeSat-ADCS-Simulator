# CubeSat ADCS Simulator

An educational project for exploring attitude determination and control concepts for a CubeSat.

## Goals

- Represent spacecraft attitude using unit quaternions.
- Explore attitude reference trajectories and interpolation.
- Build toward a simplified attitude-control simulation.
- Visualise how attitude and angular velocity evolve over time.

## Conventions

The project uses scalar-first quaternions, written as `[w, x, y, z]`, and treats them as active rotations. Quaternion composition is documented as `q2 ⊗ q1`, meaning apply `q1` first and then `q2`.

## Status

Initial repository setup. The simulator is an educational model, not flight software or a validated spacecraft design.

## Planned development

1. Quaternion and rotation utilities.
2. Attitude trajectory interpolation (SLERP and SQUAD).
3. Rigid-body rotational dynamics.
4. A simple attitude controller.
5. Interactive visualisation and tests.

## Development

The project will use Python, NumPy, and pytest. Setup instructions will be added with the implementation.
