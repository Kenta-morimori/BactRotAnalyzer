"""Frame-aligned centroid coordinates and orbit measurements in image space."""

import numpy as np
import pandas as pd

from utils.functions.observation_timebase import continuous_edges


def _align_coordinate(values, count: int) -> np.ndarray:
    coordinate = np.asarray(values, dtype=float)
    if coordinate.ndim != 1 or len(coordinate) > count:
        raise ValueError("each coordinate must fit the one-dimensional time rows")
    return np.pad(coordinate, (0, count - len(coordinate)), constant_values=np.nan)


def align_orbit_coordinates(
    time,
    centered_x,
    centered_y,
    center_x,
    center_y,
    *,
    original_center=None,
    source_frames=None,
) -> pd.DataFrame:
    """Associate previously centered coordinates with their original time rows.

    Coordinates are in micrometres. Inputs must already share their starting
    frame and contain explicit placeholders for missing interior observations.
    Shorter coordinate columns are padded at the end. A per-row center change
    is reported only when the original center columns are supplied.
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1:
        raise ValueError("time must be a one-dimensional array")
    count = len(time)
    frames = np.arange(1, count + 1) if source_frames is None else np.asarray(source_frames)
    if frames.shape != time.shape:
        raise ValueError("source frames and time must have the same shape")
    x = _align_coordinate(centered_x, count)
    y = _align_coordinate(centered_y, count)
    cx = _align_coordinate(center_x, count)
    cy = _align_coordinate(center_y, count)
    valid_center = np.isfinite(cx) & np.isfinite(cy)
    valid = np.isfinite(time) & np.isfinite(x) & np.isfinite(y) & valid_center
    result = pd.DataFrame(
        {
            "source_frame_1based": frames,
            "time_sec": time,
            "centroid_x_um": np.where(valid, x + cx, np.nan),
            "centroid_y_um": np.where(valid, y + cy, np.nan),
            "center_x_um": np.where(valid, cx, np.nan),
            "center_y_um": np.where(valid, cy, np.nan),
            "centered_x_um": np.where(valid, x, np.nan),
            "centered_y_um": np.where(valid, y, np.nan),
            "radius_um": np.where(valid, np.hypot(x, y), np.nan),
        }
    )
    if original_center is not None:
        before_x, before_y = (_align_coordinate(values, count) for values in original_center)
        result["source_center_adjusted"] = valid_center & (
            ~np.isclose(cx, before_x, atol=1e-9, rtol=0) | ~np.isclose(cy, before_y, atol=1e-9, rtol=0)
        )
    return result


def orbit_kinematics(frame: pd.DataFrame) -> pd.DataFrame:
    """Measure CCW-positive orbit velocity without crossing missing observations.

    Image y increases downwards. Use the shortest signed phase change, so
    the true change is ambiguous at or beyond half a turn per observation.
    Velocity belongs to the second frame of a valid pair.
    """
    result = frame.copy()
    time = result["time_sec"].to_numpy(float)
    source_frames = result["source_frame_1based"].to_numpy()
    x = result["centered_x_um"].to_numpy(float)
    y = result["centered_y_um"].to_numpy(float)
    valid = np.isfinite(time) & np.isfinite(x) & np.isfinite(y) & (np.hypot(x, y) > 0)
    phase = np.full(len(time), np.nan)
    raw_phase = np.arctan2(-y[valid], x[valid])
    phase[valid] = (raw_phase + np.pi) % (2 * np.pi) - np.pi
    good = continuous_edges(time, source_frames=source_frames) & valid[1:] & valid[:-1]
    dt = np.diff(time)
    delta = (np.diff(phase) + np.pi) % (2 * np.pi) - np.pi
    omega = np.full(len(time), np.nan)
    omega[np.flatnonzero(good) + 1] = delta[good] / dt[good]
    result["orbit_angle_rad"] = phase
    result["orbit_omega_rad_s"] = omega
    result["orbit_abs_omega_rad_s"] = np.abs(omega)
    result["valid_velocity"] = np.isfinite(omega)
    return result
