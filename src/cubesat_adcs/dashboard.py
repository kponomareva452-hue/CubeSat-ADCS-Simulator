"""A standalone interactive HTML dashboard with no external browser dependencies."""

from pathlib import Path
import json
import numpy as np


def write_dashboard(result, output):
    output = Path(output)
    # Downsample only visual data; all diagnostics and CSV use full-resolution steps.
    stride = max(1, int(np.ceil(len(result.time)/2200)))
    indices = set(range(0, len(result.time), stride)) | {len(result.time)-1}
    indices.update(int(np.argmin(abs(result.time-t))) for t in result.waypoint_times)
    indices = sorted(indices)
    data = {
        "time": result.time[indices].tolist(),
        "q": result.state[indices, :4].tolist(),
        "rate": np.degrees(result.state[indices, 4:7]).tolist(),
        "wheel": result.state[indices, 7:].tolist(),
        "camera": result.boresight[indices].tolist(),
        "reference": result.reference_boresight[indices].tolist(),
        "error": result.error_deg[indices].tolist(),
        "waypoints": [{"name": n, "time": t, "position": result.reference_boresight[
            np.argmin(abs(result.time-t))].tolist()} for n, t in zip(
                result.waypoint_names, result.waypoint_times)],
        "summary": result.summary(),
        "mass": result.craft.mass,
        "max_torque": result.craft.max_torque,
        "max_momentum": result.craft.max_momentum,
    }
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("<!-- MISSION_DATA -->",
                        json.dumps(data, separators=(",", ":"), allow_nan=False)),
                      encoding="utf-8")
    return output
