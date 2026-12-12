"""Band removal and same-time contrasts for a saved fluctuation series."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.functions.observation_timebase import continuous_edges

FRAME = "source_frame_1based"
TIME = "time_sec"
OMEGA = "orbit_omega_rad_s"
FLUCTUATION = "sd_per_mean_0.5s"
INPUT_COLUMNS = (FRAME, TIME, OMEGA, FLUCTUATION)
CENTERED = "fluctuation_mean_removed"
HIGH_REMOVED = "fluctuation_high_removed"
LOW_REMOVED = "fluctuation_low_removed"
MID_ONLY = "fluctuation_mid_only"
LOW_CUTOFF_HZ = 1.0
HIGH_CUTOFF_HZ = 80.0
INTERVAL_TOLERANCE = 0.01


@dataclass
class FrequencyComparison:
    rows: pd.DataFrame
    segment: slice
    edges: np.ndarray
    frequencies: np.ndarray
    amplitudes: np.ndarray
    metadata: dict
    groups: list[dict]


def _regular_edges(time: np.ndarray, frame: np.ndarray, frame_rate: float) -> np.ndarray:
    interval = 1.0 / frame_rate
    # Allow for one timestamp ULP when subtracting large or rounded timestamps.
    roundoff = np.maximum(np.spacing(np.abs(time[:-1])), np.spacing(np.abs(time[1:])))
    regular = np.abs(np.diff(time) - interval) <= interval * INTERVAL_TOLERANCE + roundoff
    return continuous_edges(time, source_frames=frame, max_dt=np.inf) & regular


def _longest_segment(edges: np.ndarray, valid: np.ndarray) -> slice:
    if not valid.any():
        return slice(0, 0)
    joins = edges & valid[:-1] & valid[1:]
    starts = np.flatnonzero(valid & np.r_[True, ~joins])
    stops = np.flatnonzero(valid & np.r_[~joins, True]) + 1
    longest = np.argmax(stops - starts)
    return slice(int(starts[longest]), int(stops[longest]))


def _group_contrasts(series: pd.DataFrame, reason: str) -> list[dict]:
    q1 = q3 = None
    low = high = None
    if not reason:
        raw = series[FLUCTUATION].to_numpy(float)
        q1, q3 = np.quantile(raw, [0.25, 0.75])
        if q1 == q3:
            reason = "quartiles_coincide"
        else:
            low, high = raw <= q1, raw >= q3

    groups = []
    for name in (FLUCTUATION, HIGH_REMOVED, LOW_REMOVED, MID_ONLY):
        values = series[name].to_numpy(float)
        low_mean = high_mean = contrast = None
        if low is not None and high is not None:
            low_mean = float(values[low].mean())
            high_mean = float(values[high].mean())
            contrast = high_mean - low_mean
        groups.append(
            {
                "series": name,
                "q1_original": q1,
                "q3_original": q3,
                "low_count": None if low is None else int(low.sum()),
                "high_count": None if high is None else int(high.sum()),
                "low_mean": low_mean,
                "high_mean": high_mean,
                "high_minus_low": contrast,
                "reason": reason,
            }
        )
    return groups


def compare_fluctuation(observations: pd.DataFrame, frame_rate: float) -> FrequencyComparison:
    """Keep original rows and compare bands from the longest regular segment."""
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("FrameRate must be finite and positive")
    rows = observations.loc[:, list(INPUT_COLUMNS)].copy()
    frame = rows[FRAME].to_numpy(float)
    time = rows[TIME].to_numpy(float)
    fluctuation = rows[FLUCTUATION].to_numpy(float)
    valid_frame = np.isfinite(frame) & (frame >= 1) & (frame == np.floor(frame))
    edges = _regular_edges(time, frame, frame_rate) & valid_frame[:-1] & valid_frame[1:]
    segment = _longest_segment(edges, valid_frame & np.isfinite(time) & np.isfinite(fluctuation))
    count = segment.stop - segment.start
    reason = "" if count >= 2 else ("no_valid_observations" if count == 0 else "fewer_than_two_samples")
    chosen = np.zeros(len(rows), dtype=bool)
    chosen[segment] = not reason
    rows["in_fft_segment"] = chosen
    mean = float(fluctuation[segment].mean()) if not reason else np.nan
    rows[CENTERED] = np.where(np.isfinite(fluctuation), fluctuation - mean, np.nan)
    for name in (HIGH_REMOVED, LOW_REMOVED, MID_ONLY):
        rows[name] = np.nan

    metadata = {
        "sample_count": count,
        "start_frame_1based": int(frame[segment.start]) if count else None,
        "end_frame_1based": int(frame[segment.stop - 1]) if count else None,
        "start_time_sec": float(time[segment.start]) if count else None,
        "end_time_sec": float(time[segment.stop - 1]) if count else None,
        "frame_rate_hz": frame_rate,
        "frequency_resolution_hz": frame_rate / count if not reason else None,
        "segment_mean": mean,
        "low_bin_count": None,
        "mid_bin_count": None,
        "high_bin_count": None,
        "frequency_notes": "",
        "reason": reason,
    }
    frequencies = amplitudes = np.empty(0)
    if not reason:
        centered = rows[CENTERED].to_numpy(float)[segment]
        spectrum = np.fft.rfft(centered)
        spectrum[0] = 0  # Remove only numerical residue from mean subtraction.
        frequencies = np.arange(len(spectrum)) * frame_rate / count
        low = (frequencies > 0) & (frequencies < LOW_CUTOFF_HZ)
        mid = (frequencies >= LOW_CUTOFF_HZ) & (frequencies < HIGH_CUTOFF_HZ)
        high = frequencies >= HIGH_CUTOFF_HZ

        high_removed = np.fft.irfft(np.where(high, 0, spectrum), n=count)
        low_removed = np.fft.irfft(np.where(low, 0, spectrum), n=count)
        rows[HIGH_REMOVED] = _align_segment(len(rows), segment, high_removed)
        rows[LOW_REMOVED] = _align_segment(len(rows), segment, low_removed)
        rows[MID_ONLY] = _align_segment(len(rows), segment, high_removed + low_removed - centered)

        amplitudes = np.abs(spectrum) / count
        amplitudes[1 : (count + 1) // 2] *= 2
        notes = [
            f"no_exact_{cutoff:g}_hz_bin"
            for cutoff in (LOW_CUTOFF_HZ, HIGH_CUTOFF_HZ)
            if not np.any(frequencies == cutoff)
        ]
        for band, mask in (("low", low), ("mid", mid), ("high", high)):
            bins = int(mask.sum())
            metadata[f"{band}_bin_count"] = bins
            if bins == 0:
                notes.append(f"empty_{band}_band")
        metadata["frequency_notes"] = "|".join(notes)

    return FrequencyComparison(
        rows, segment, edges, frequencies, amplitudes, metadata, _group_contrasts(rows.iloc[segment], reason)
    )


def _align_segment(length: int, segment: slice, values: np.ndarray) -> np.ndarray:
    aligned = np.full(length, np.nan)
    aligned[segment] = values
    return aligned
