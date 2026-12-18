"""Command line entry point: simulate, report, and export telemetry."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .mission import simulate
from .dashboard import write_dashboard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="Output directory (default: results)")
    parser.add_argument("--dt", type=float, default=.05, help="Integration step in seconds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = simulate(dt=args.dt)
    s = r.summary()
    print("\nCUBESAT ADCS | FLIGHT REPORT")
    print("-" * 52)
    print("Mission status:           " + ("COMPLETE" if s["mission_complete"] else "INCOMPLETE"))
    print("Stabilization:            " + (f"{r.lock_time:.2f} s" if r.lock_time is not None else "not achieved"))
    print(f"Final attitude error:     {s['final_error_deg']:.6f} deg")
    print(f"Final angular speed:      {s['final_rate_deg_s']:.6f} deg/s")
    print(f"Peak RK4 norm drift:      {s['max_pre_normalization_drift']:.3e}")
    print(f"Peak unit norm error:     {s['max_unit_norm_error']:.3e}")
    print(f"Peak momentum error:      {s['max_momentum_error_nms']:.3e} N m s")
    print(f"Peak wheel momentum:      {s['peak_wheel_momentum_nms']:.6f} N m s")
    if r.waypoint_times:
        print("\nWaypoint tracking error (actual vs reference)")
        for name, t in zip(r.waypoint_names, r.waypoint_times):
            print(f"  {name:24s} {r.error_deg[np.argmin(abs(r.time-t))]:.4f} deg")

    (args.out/"summary.json").write_text(json.dumps(s, indent=2)+"\n", encoding="utf-8")
    with (args.out/"telemetry.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "phase", "qw", "qx", "qy", "qz",
                         "wx_rad_s", "wy_rad_s", "wz_rad_s",
                         "hx_Nms", "hy_Nms", "hz_Nms",
                         "ref_qw", "ref_qx", "ref_qy", "ref_qz",
                         "camera_x", "camera_y", "camera_z",
                         "torque_x_Nm", "torque_y_Nm", "torque_z_Nm",
                         "attitude_error_deg", "pre_normalization_drift", "momentum_error_Nms"])
        for i, t in enumerate(r.time):
            phase = "slew" if r.slew_start is not None and t >= r.slew_start else "detumble"
            writer.writerow([t, phase, *r.state[i], *r.target[i], *r.boresight[i], *r.torque[i],
                             r.error_deg[i], r.drift[i], r.momentum_error[i]])
    print("\nDashboard: " + str(write_dashboard(r, args.out/"dashboard.html").resolve()))
    print("Telemetry: " + str((args.out/"telemetry.csv").resolve()))
    print("Summary:   " + str((args.out/"summary.json").resolve()))
    return 0 if s["mission_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
