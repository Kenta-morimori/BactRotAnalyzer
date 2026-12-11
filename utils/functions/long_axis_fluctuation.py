"""Measurements of the unoriented long axis and frame-aligned angular fluctuation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.functions.fluctuation_analysis import (
    get_weighted_stats,
    get_weights_gaussian,
)
from utils.functions.frequency_analysis import fft, longest_continuous_segment
from utils.functions.observation_timebase import continuous_edges, nominal_interval

WINDOWS_S = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)


@dataclass
class AngularFluctuationResult:
    frame: pd.DataFrame
    spectra: pd.DataFrame
    metadata: list[dict]


def major_axis_deg(ellipse: tuple | None) -> float:
    """OpenCV ellipse angle converted to its long, unoriented axis [0, 180)."""
    if ellipse is None:
        return float("nan")
    axes = ellipse[1]
    if min(axes) <= 0:
        return float("nan")
    return float((ellipse[2] + (90.0 if axes[1] > axes[0] else 0.0)) % 180.0)


def axis_angular_velocity(time: np.ndarray, axis_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CCW-positive increments from the unoriented long axis, without bridging gaps.

    The 180-degree ambiguity remains: true changes of 90 degrees or more per
    observation cannot be identified from this measurement alone.
    """
    time = np.asarray(time, dtype=float)
    axis_deg = np.asarray(axis_deg, dtype=float)
    if time.ndim != 1 or time.shape != axis_deg.shape:
        raise ValueError("time and axis_deg must be matching one-dimensional arrays")
    n = len(time)
    angle = np.full(n, np.nan)
    omega = np.full(n, np.nan)
    dt = np.diff(time)
    continuous = continuous_edges(time)
    for j in range(n):
        if not np.isfinite(time[j]) or not np.isfinite(axis_deg[j]):
            continue
        if j == 0 or not np.isfinite(angle[j - 1]):
            angle[j] = 0.0
            continue
        delta_t = dt[j - 1]
        if not continuous[j - 1]:
            continue
        # Image-space positive angle is visually clockwise; exported CCW is positive.
        delta_deg = (axis_deg[j] - axis_deg[j - 1] + 90.0) % 180.0 - 90.0
        delta = -np.deg2rad(delta_deg)
        angle[j] = angle[j - 1] + delta
        omega[j] = delta / delta_t
    return angle, omega


def analyze_angular_fluctuation(
    time: np.ndarray, omega: np.ndarray, windows: tuple[float, ...] = WINDOWS_S
) -> AngularFluctuationResult:
    """Existing Gaussian-window SD(abs(omega))/Mean and z-scored FFT.

    Each output row retains the original time index. A window containing a
    missing observation or timestamp gap remains unavailable.
    """
    time = np.asarray(time, dtype=float)
    omega = np.asarray(omega, dtype=float)
    if time.ndim != 1 or time.shape != omega.shape:
        raise ValueError("time and omega must be matching one-dimensional arrays")
    frame = pd.DataFrame({"time_sec": time, "angular_velocity_rad_s": omega})
    spectra: list[pd.DataFrame] = []
    metadata = []
    nominal_dt = nominal_interval(time)
    valid_time_indices = np.flatnonzero(np.isfinite(time))
    valid_times = time[valid_time_indices]
    if len(valid_times) > 1 and np.any(np.diff(valid_times) <= 0):
        raise ValueError("finite times must be strictly increasing")
    if not windows or any(not np.isfinite(width) or width <= 0 for width in windows):
        raise ValueError("windows must contain positive, finite widths in seconds")
    interval_start = np.full(len(time), np.nan)
    interval_end = np.full(len(time), np.nan)
    breaks = np.flatnonzero(~continuous_edges(time)) + 1
    for segment in np.split(np.arange(len(time)), breaks):
        if len(segment):
            interval_start[segment] = time[segment[0]]
            interval_end[segment] = time[segment[-1]] + nominal_dt

    speed = np.abs(omega)
    for width in windows:
        ratio = np.full(len(time), np.nan)
        count = np.zeros(len(time), dtype=int)
        for j, t in enumerate(time):
            if not np.isfinite(t) or not np.isfinite(nominal_dt):
                continue
            if t - width / 2 < interval_start[j] or t + width / 2 > interval_end[j]:
                continue
            lo = int(np.searchsorted(valid_times, t - width / 2, side="left"))
            hi = int(np.searchsorted(valid_times, t + width / 2, side="left"))
            indices = valid_time_indices[lo:hi]
            if len(indices) < 3:
                continue
            values = speed[indices]
            times = time[indices]
            count[j] = int(np.isfinite(values).sum())
            if count[j] != len(values):
                continue
            weights = get_weights_gaussian(float(t - width / 2), float(width), times)
            sd, mean = get_weighted_stats(values, weights)
            if np.isfinite(mean) and mean > 0:
                ratio[j] = sd / mean
        key = f"sd_per_mean_{width:g}s"
        zkey = f"{key}_z"
        frame[key] = ratio
        frame[f"{key}_n"] = count
        valid = ratio[np.isfinite(ratio)]
        std = float(np.std(valid)) if len(valid) >= 2 else np.nan
        z = (ratio - float(np.mean(valid))) / std if np.isfinite(std) and std > 0 else np.full(len(time), np.nan)
        frame[zkey] = z
        (segment_time, segment_z), meta = longest_continuous_segment(time, z)
        segment_dt = float(np.median(np.diff(segment_time))) if len(segment_time) > 1 else np.nan
        freq, amp = fft(segment_z, segment_dt) if np.isfinite(segment_dt) else (np.array([]), np.array([]))
        spectra.append(pd.DataFrame({"window_s": width, "frequency_hz": freq, "amplitude": amp}))
        metadata.append(
            {
                "window_s": width,
                **meta,
                "peak_frequency_hz": float(freq[np.argmax(amp)]) if len(amp) else np.nan,
                "valid_ratio_count": len(valid),
            }
        )
    return AngularFluctuationResult(frame, pd.concat(spectra, ignore_index=True), metadata)


def wrapped_angle_spectrum(time: np.ndarray, angle: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """FFT amplitude (rad) of the longest valid wrapped-angle interval."""
    time = np.asarray(time, dtype=float)
    angle = np.asarray(angle, dtype=float)
    if time.ndim != 1 or time.shape != angle.shape:
        raise ValueError("time and angle must be matching one-dimensional arrays")
    (segment_time, segment_angle), metadata = longest_continuous_segment(time, angle)
    dt = float(np.median(np.diff(segment_time))) if len(segment_time) > 1 else np.nan
    frequency, amplitude = fft(segment_angle, dt) if np.isfinite(dt) else (np.array([]), np.array([]))
    return pd.DataFrame({"frequency_hz": frequency, "amplitude_rad": amplitude}), metadata
