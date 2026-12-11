import configparser
import json
import math
import os
import shutil
import tempfile
import threading
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from utils import param
from utils.functions import (
    fluctuation_analysis,
    frequency_analysis,
    get_angular_velocity,
    get_centroid_coordinate,
    get_tiff_info,
    input_data,
    make_graph,
    rot_df_manage,
    save2csv,
)
from utils.functions.repellent_output import response_root
from utils.functions.rotation_center_candidates import estimate_center
from utils.functions.validated_rotation_center import estimate_center_series

_param_io_lock = threading.Lock()


class RotationalAnalysisResult(TypedDict):
    valid_indices: List[int]
    time_list: List[List[float]]
    angle_list: List[List[float]]
    angular_velocity_list: List[List[float]]
    signed_angular_velocity_list: List[List[float]]


def _safe_extract_number(filename: str) -> float:
    try:
        return get_tiff_info.extract_number(filename)
    except Exception:
        return math.inf


def get_tiff_sample_names(day: str) -> List[str]:
    config_path = f"{param.input_dir_bef}/{day}/config.ini"
    if os.path.isfile(config_path):
        try:
            return param.get_tiffinfo_config(day)
        except Exception:
            pass

    tiff_root = f"{param.input_dir_bef}/{day}/tiff_data"
    if not os.path.isdir(tiff_root):
        raise FileNotFoundError(f"tiff_data directory not found: {tiff_root}")
    return sorted([name for name in os.listdir(tiff_root) if os.path.isdir(os.path.join(tiff_root, name))])


def _get_top_right_roi_mean(frame_arr: np.ndarray, roi_size: int = 10) -> float:
    if frame_arr.ndim >= 3:
        frame_arr = frame_arr[..., 0]

    h, w = frame_arr.shape[:2]
    if h <= 0 or w <= 0:
        return float(np.nan)

    roi_h = min(roi_size, h)
    roi_w = min(roi_size, w)
    roi = frame_arr[:roi_h, w - roi_w : w]

    if roi.size == 0:
        return float(np.nan)

    return float(np.mean(roi))


def _load_brightness_data_mean_series(day: str, sample_name: str, target_len: Optional[int] = None) -> List[float]:
    csv_path = f"{param.input_dir_bef}/{day}/brightness_data/{sample_name}.csv"
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"brightness_data csv not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = ["[inch]", "Mean"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in {csv_path}")

    mean_arr = pd.to_numeric(df["Mean"], errors="coerce").to_numpy(dtype=float)

    if target_len is not None:
        mean_arr = mean_arr[: min(len(mean_arr), target_len)]

    return mean_arr.tolist()


def get_background_intensity_time_series(
    day: str,
    roi_size: int = 10,
    time_list: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """Extract background intensity from brightness_data CSV or top-right fixed ROI."""
    tiff_root = f"{param.input_dir_bef}/{day}/tiff_data"
    brightness_root = f"{param.input_dir_bef}/{day}/brightness_data"
    sample_names = get_tiff_sample_names(day)
    if time_list is None:
        time_list = ensure_time_list(day)
    flag_use_brightness_data = param.get_flag_use_brightness_data(day, default_flag=False)

    if flag_use_brightness_data and not os.path.isdir(brightness_root):
        raise FileNotFoundError(f"brightness_data directory not found: {brightness_root}")

    background_list: List[List[float]] = []

    for idx, sample_name in enumerate(sample_names):
        target_len: Optional[int] = None
        if idx < len(time_list):
            target_len = len(time_list[idx])

        if flag_use_brightness_data:
            brightness_bg = _load_brightness_data_mean_series(
                day=day,
                sample_name=sample_name,
                target_len=target_len,
            )
            background_list.append(brightness_bg)
            continue

        sample_dir = os.path.join(tiff_root, sample_name)
        if not os.path.isdir(sample_dir):
            background_list.append([])
            continue

        frame_names = [
            name for name in os.listdir(sample_dir) if name.lower().endswith(".tif") or name.lower().endswith(".tiff")
        ]
        frame_names = sorted(frame_names, key=_safe_extract_number)

        roi_bg: List[float] = []
        for frame_name in frame_names:
            frame_path = os.path.join(sample_dir, frame_name)
            with Image.open(frame_path) as img:
                frame_arr = np.asarray(img)

            roi_bg.append(_get_top_right_roi_mean(frame_arr, roi_size=roi_size))

        if target_len is not None:
            roi_bg = roi_bg[: min(len(roi_bg), target_len)]

        background_list.append(roi_bg)

    return background_list


def _count_sign_switches(values: np.ndarray) -> int:
    sign_arr = np.sign(values)
    if sign_arr.size < 2:
        return 0
    pairs = np.isfinite(sign_arr[:-1]) & np.isfinite(sign_arr[1:]) & (sign_arr[:-1] != 0) & (sign_arr[1:] != 0)
    return int(np.sum((sign_arr[:-1] != sign_arr[1:]) & pairs))


def calculate_angular_velocity_switching_count(
    time_list: Sequence[Sequence[float]],
    angular_velocity_list: Sequence[Sequence[float]],
    window_width_sec: float = 1.0,
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Calculate sign-switching count in sliding windows.

    - Use all-time angular velocity series.
    - Window width is fixed in seconds.
    - Window shift is 1 data point (i.e. 1 / FrameRate when sampling is regular).
    - Each output time is the center time of the window.
    """
    out_time: List[List[float]] = []
    out_count: List[List[float]] = []

    for time_arr, av_arr in zip(time_list, angular_velocity_list):
        t, av = _align_interval_times_and_av(time_arr, av_arr)
        w_times: List[float] = []
        w_counts: List[float] = []
        dt = np.diff(t)
        nominal = np.median(dt[np.isfinite(dt) & (dt > 0)]) if np.any(dt > 0) else np.nan

        for window_start in t[np.isfinite(t)]:
            window_mask = (t >= window_start) & (t <= window_start + window_width_sec)
            w_times.append(float(window_start + window_width_sec / 2.0))
            window_av = av[window_mask]
            valid_sign = np.isfinite(window_av) & (window_av != 0)
            # A missing interval breaks the direction sequence; do not join
            # signs on opposite sides of a rejected-center window.
            if not np.any(valid_sign[:-1] & valid_sign[1:]):
                w_counts.append(float("nan"))
            else:
                window_t = t[window_mask]
                pairs = valid_sign[:-1] & valid_sign[1:] & (np.diff(window_t) <= 1.5 * nominal)
                if not pairs.any():
                    w_counts.append(float("nan"))
                else:
                    w_counts.append(float(np.sum((np.sign(window_av[:-1]) != np.sign(window_av[1:])) & pairs)))
        out_time.append(w_times)
        out_count.append(w_counts)

    return out_time, out_count


def calculate_angular_velocity_cw_rate(
    time_list: Sequence[Sequence[float]],
    angular_velocity_list: Sequence[Sequence[float]],
    window_width_sec: float = 1.0,
    missing_breaks_window: bool = False,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Calculate CW fraction (CW positive, CCW negative).

    For V2, reject a window containing missing values so it cannot combine
    accepted measurements from opposite sides of a recording gap.
    """
    out_time: List[List[float]] = []
    out_rate: List[List[float]] = []

    for time_arr, av_arr in zip(time_list, angular_velocity_list):
        t, av = _align_interval_times_and_av(time_arr, av_arr)
        w_times: List[float] = []
        w_rates: List[float] = []

        for window_start in t[np.isfinite(t)]:
            window_mask = (t >= window_start) & (t <= window_start + window_width_sec)
            window_av = av[window_mask]
            w_times.append(float(window_start + window_width_sec / 2.0))
            if window_av.size == 0 or (missing_breaks_window and not np.isfinite(window_av).all()):
                w_rates.append(float("nan"))
            else:
                finite = window_av[np.isfinite(window_av)]
                w_rates.append(float(np.count_nonzero(finite > 0.0) / finite.size) if finite.size else float("nan"))

        out_time.append(w_times)
        out_rate.append(w_rates)

    return out_time, out_rate


def _align_interval_times_and_av(time_arr: Sequence[float], av_arr: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Align interval AV with its start timestamps without compacting NaNs."""
    t = np.asarray(time_arr, dtype=float)
    av = np.asarray(av_arr, dtype=float)
    n = min(t.size, av.size)
    return t[:n], av[:n]


def detect_rise_index(
    values,
    baseline_ratio=0.5,
    sigma_threshold=3.0,
    min_consecutive=3,
    *,
    times=None,
    source_frames=None,
    segment_ids=None,
    max_dt=None,
    method="sustained",
    rise_settings=None,
):
    """Keep the numeric result keys; sustained detection requires original time.

    The first three parameters describe only the legacy detector. Explicit
    sustained settings use seconds and are saved separately in the diagnostics.
    """
    if method == "legacy":
        result = _detect_rise_index_legacy(values, baseline_ratio, sigma_threshold, min_consecutive)
        return result
    if method != "sustained":
        raise ValueError("rise method must be sustained or legacy")
    from utils.functions.background_rise import RiseSettings, detect_sustained_rise

    settings = RiseSettings(**(rise_settings or {}))
    if times is None:
        result = detect_sustained_rise(values, np.full(len(values), np.nan), settings=settings)
        result["reason"] = "original_timestamps_required"
        return result
    return detect_sustained_rise(
        values, times, source_frames=source_frames, segment_ids=segment_ids, max_dt=max_dt, settings=settings
    )


def _detect_rise_index_legacy(
    values: Sequence[float],
    baseline_ratio: float = 0.5,
    sigma_threshold: float = 3.0,
    min_consecutive: int = 3,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {
            "rise_index": np.nan,
            "baseline_mean": np.nan,
            "baseline_std": np.nan,
            "threshold": np.nan,
        }

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return {
            "rise_index": np.nan,
            "baseline_mean": np.nan,
            "baseline_std": np.nan,
            "threshold": np.nan,
        }

    # Interpolate NaN to avoid breaking whole-series change-point evaluation.
    arr_work = arr.copy()
    if not np.all(finite_mask):
        interp_idx = np.arange(arr_work.size)
        arr_work[~finite_mask] = np.interp(interp_idx[~finite_mask], interp_idx[finite_mask], arr_work[finite_mask])

    n = arr_work.size
    min_segment_ratio = max(0.05, min(0.25, baseline_ratio / 2.0))
    min_segment = max(min_consecutive, int(n * min_segment_ratio))
    min_segment = min(min_segment, max(1, n // 2))

    if n < 2 * min_segment + 1:
        min_segment = max(1, n // 4)
    if n < 3 or min_segment < 1 or (n - min_segment) <= min_segment:
        baseline = arr_work[np.isfinite(arr_work)]
        baseline_mean = float(np.mean(baseline)) if baseline.size else np.nan
        baseline_std = float(np.std(baseline)) if baseline.size else np.nan
        return {
            "rise_index": np.nan,
            "baseline_mean": baseline_mean,
            "baseline_std": baseline_std,
            "threshold": np.nan,
        }

    candidate_indices = range(min_segment, n - min_segment + 1)
    scores = []
    for k in candidate_indices:
        before = arr_work[:k]
        after = arr_work[k:]
        scores.append(float(np.mean(after) - np.mean(before)))

    scores_arr = np.asarray(scores, dtype=float)
    best_local_idx = int(np.argmax(scores_arr))
    best_k = min_segment + best_local_idx
    best_score = float(scores_arr[best_local_idx])

    if not np.isfinite(best_score) or best_score <= 0:
        baseline = arr_work[:best_k]
        baseline_mean = float(np.mean(baseline)) if baseline.size else np.nan
        baseline_std = float(np.std(baseline)) if baseline.size else np.nan
        return {
            "rise_index": np.nan,
            "baseline_mean": baseline_mean,
            "baseline_std": baseline_std,
            "threshold": np.nan,
        }

    # Find the strongest rising region, then backtrack to its onset.
    smooth_window = min(11, n if n % 2 == 1 else n - 1)
    smooth_window = max(3, smooth_window)
    kernel = np.ones(smooth_window, dtype=float) / float(smooth_window)
    smooth = np.convolve(arr_work, kernel, mode="same")
    diff = np.diff(smooth)

    search_half_width = max(5, smooth_window * 2)
    left = max(0, best_k - search_half_width)
    right = min(diff.size, best_k + search_half_width)
    if right > left and np.nanmax(diff[left:right]) > 0:
        peak_slope_idx = int(left + np.nanargmax(diff[left:right]))
    else:
        peak_slope_idx = int(max(0, best_k - 1))

    baseline_diff_end = max(min_segment, peak_slope_idx // 2)
    baseline_diff = diff[:baseline_diff_end]
    baseline_diff = baseline_diff[np.isfinite(baseline_diff)]
    if baseline_diff.size == 0:
        diff_threshold = float(np.nanpercentile(diff, 60))
    else:
        diff_threshold = float(np.mean(baseline_diff) + 0.5 * sigma_threshold * np.std(baseline_diff))
        diff_threshold = max(diff_threshold, float(np.nanpercentile(diff, 60)))

    backtrack_width = max(min_segment * 4, smooth_window * 3)
    start_search = max(0, peak_slope_idx - backtrack_width)
    local_diff = diff[start_search : peak_slope_idx + 1]

    rise_index = peak_slope_idx
    if local_diff.size > 0 and np.isfinite(np.nanmax(local_diff)):
        active_threshold = max(diff_threshold, 0.35 * float(np.nanmax(local_diff)))
        active_mask = local_diff > active_threshold

        runs: List[Tuple[int, int]] = []
        run_start: Optional[int] = None
        for i, flag in enumerate(active_mask):
            if flag and run_start is None:
                run_start = i
            elif not flag and run_start is not None:
                runs.append((run_start, i - 1))
                run_start = None
        if run_start is not None:
            runs.append((run_start, len(active_mask) - 1))

        if runs:
            # Prefer the rising block closest to the peak slope.
            selected_run = max(runs, key=lambda x: x[1])
            if (selected_run[1] - selected_run[0] + 1) < min_consecutive:
                selected_run = max(runs, key=lambda x: np.nanmax(local_diff[x[0] : x[1] + 1]))
            rise_index = int(start_search + selected_run[0])

    # Fallback to first intensity crossing before the slope peak.
    if rise_index >= peak_slope_idx:
        rough_baseline = arr_work[: max(1, peak_slope_idx // 2)]
        rough_baseline = rough_baseline[np.isfinite(rough_baseline)]
        if rough_baseline.size > 0:
            base_mean = float(np.mean(rough_baseline))
            base_std = float(np.std(rough_baseline))
            intensity_threshold = base_mean + max(base_std, best_score / max(4.0, sigma_threshold))
            crossings = np.where(smooth[start_search : peak_slope_idx + 1] > intensity_threshold)[0]
            if crossings.size > 0:
                rise_index = int(start_search + crossings[0])

    baseline = arr_work[: max(1, rise_index)]
    baseline_mean = float(np.mean(baseline)) if baseline.size else np.nan
    baseline_std = float(np.std(baseline)) if baseline.size else np.nan
    threshold = baseline_mean + sigma_threshold * baseline_std
    return {
        "rise_index": float(rise_index),
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "threshold": float(threshold),
    }


def detect_rise_points(
    background_list: Sequence[Sequence[float]],
    baseline_ratio: float = 0.5,
    sigma_threshold: float = 3.0,
    min_consecutive: int = 3,
    *,
    time_list=None,
    source_frame_list=None,
    acquisition_gap_limits: Sequence[Optional[float]] = (),
    method="sustained",
    rise_settings=None,
):
    results = []
    for i, values in enumerate(background_list):
        times = None if time_list is None else time_list[i]
        limit = acquisition_gap_limits[i] if i < len(acquisition_gap_limits) else None
        segments = None
        if method == "sustained" and times is not None and limit is not None:
            # Keep the detector's nominal-gap rule and also honor acquisition gaps.
            segments = np.cumsum(np.diff(np.asarray(times, float), prepend=np.nan) > limit)
        result = detect_rise_index(
            values=values,
            baseline_ratio=baseline_ratio,
            sigma_threshold=sigma_threshold,
            min_consecutive=min_consecutive,
            times=times,
            source_frames=None if source_frame_list is None else source_frame_list[i],
            segment_ids=segments,
            method=method,
            rise_settings=rise_settings,
        )
        if segments is not None:
            result["acquisition_max_dt_sec"] = limit
        result["sample_no"] = float(i + 1)
        result["num_frames"] = float(len(values))
        results.append(result)
    return results


def _normalize_rise_index(rise_index: float, max_len: int) -> int:
    if max_len <= 0:
        return 0
    if rise_index is None or not np.isfinite(rise_index):
        return max_len
    rise_idx = int(rise_index)
    return max(0, min(max_len, rise_idx))


def _fill_center_nan_with_previous(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float).copy()
    if arr.size == 0:
        return arr
    if np.isnan(arr).all():
        return np.zeros(arr.size, dtype=float)

    valid = np.where(np.isfinite(arr))[0]
    first_valid = int(valid[0])
    arr[:first_valid] = arr[first_valid]
    for i in range(first_valid + 1, arr.size):
        if not np.isfinite(arr[i]):
            arr[i] = arr[i - 1]
    return arr


def _write_temp_config(config_path: str, sample_num: int) -> None:
    cfg = configparser.ConfigParser()
    cfg["Settings"] = {
        "sample_num": str(sample_num),
        "FrameRate": "1",
        "total_time": "1",
        "flag_use_tiff_log": "True",
        "px2um_x": "1.0",
        "px2um_y": "1.0",
    }
    cfg["Tiff_info"] = {"tiff_data": ", ".join(["dummy"] * max(1, sample_num))}
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as fp:
        cfg.write(fp)


def _write_dummy_angle_fft(day: str, sample_num: int) -> None:
    save_dir = f"{param.save_dir_bef}/{day}/angular_velocity"
    os.makedirs(save_dir, exist_ok=True)

    data = {}
    for i in range(sample_num):
        data[f"No.{i + 1}_freq"] = pd.Series([0.0], dtype="float64")
        data[f"No.{i + 1}_Amp"] = pd.Series([1.0], dtype="float64")
    pd.DataFrame(data).to_csv(f"{save_dir}/angle_FFT.csv", index=False)


def _copytree_replace(src: str, dst: str) -> None:
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _save_centroid_coordinate_csv(
    day: str, x_list: Sequence[Sequence[float]], y_list: Sequence[Sequence[float]]
) -> None:
    n = min(len(x_list), len(y_list))
    save_dir = f"{param.save_dir_bef}/{day}"
    os.makedirs(save_dir, exist_ok=True)
    csv_path = f"{save_dir}/centroid_coordinate.csv"

    data = {}
    for i in range(n):
        data[f"x_{i + 1}"] = pd.Series(np.asarray(x_list[i], dtype=float))
        data[f"y_{i + 1}"] = pd.Series(np.asarray(y_list[i], dtype=float))
    pd.DataFrame(data).to_csv(csv_path, index=False)


def _prepare_valid_rotational_inputs(
    time_list: Sequence[Sequence[float]],
    x_list: Sequence[Sequence[float]],
    y_list: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[int]]:
    n = min(len(time_list), len(x_list), len(y_list))
    selected_time_list: List[List[float]] = []
    selected_x_list: List[List[float]] = []
    selected_y_list: List[List[float]] = []
    valid_indices: List[int] = []

    for i in range(n):
        time_arr = np.asarray(time_list[i], dtype=float)
        x_arr = np.asarray(x_list[i], dtype=float)
        y_arr = np.asarray(y_list[i], dtype=float)

        m = min(time_arr.size, x_arr.size, y_arr.size)
        if m < 3:
            continue
        time_arr = time_arr[:m]
        x_arr = x_arr[:m]
        y_arr = y_arr[:m]
        if not np.isfinite(time_arr[-1]) or not np.isfinite(time_arr[0]) or float(time_arr[-1]) <= float(time_arr[0]):
            continue

        selected_time_list.append(time_arr.tolist())
        selected_x_list.append(x_arr.tolist())
        selected_y_list.append(y_arr.tolist())
        valid_indices.append(i)

    return selected_time_list, selected_x_list, selected_y_list, valid_indices


def save_repellent_segment_centroid_series(
    time_list: Sequence[Sequence[float]],
    x_list: Sequence[Sequence[float]],
    y_list: Sequence[Sequence[float]],
    day: str,
    segment_subdir: str,
    csv_name: str = "centroid_time_series.csv",
) -> None:
    n = min(len(time_list), len(x_list), len(y_list))
    save_dir = f"{response_root(day)}/{segment_subdir}/centroid_coordinate"
    os.makedirs(save_dir, exist_ok=True)
    csv_path = f"{save_dir}/{csv_name}"

    data = {}
    for i in range(n):
        t_arr = pd.Series(np.asarray(time_list[i], dtype=float), dtype="float64")
        x_arr = pd.Series(np.asarray(x_list[i], dtype=float), dtype="float64")
        y_arr = pd.Series(np.asarray(y_list[i], dtype=float), dtype="float64")
        m = min(len(t_arr), len(x_arr), len(y_arr))
        data[f"No.{i + 1}_time"] = t_arr.iloc[:m].reset_index(drop=True)
        data[f"No.{i + 1}_x"] = x_arr.iloc[:m].reset_index(drop=True)
        data[f"No.{i + 1}_y"] = y_arr.iloc[:m].reset_index(drop=True)
    pd.DataFrame(data).to_csv(csv_path, index=False)


def run_segment_rotational_analysis(
    day: str,
    segment_subdir: str,
    time_list: Sequence[Sequence[float]],
    x_list: Sequence[Sequence[float]],
    y_list: Sequence[Sequence[float]],
    run_fluctuation: bool = False,
    write_time_list: bool = True,
) -> RotationalAnalysisResult:
    target_dir = f"{response_root(day)}/{segment_subdir}"
    os.makedirs(target_dir, exist_ok=True)

    selected_time_list, selected_x_list, selected_y_list, valid_indices = _prepare_valid_rotational_inputs(
        time_list=time_list,
        x_list=x_list,
        y_list=y_list,
    )
    if not valid_indices:
        pd.DataFrame([{"message": "No sample has enough data for rotational analysis.", "analyzed_samples": 0}]).to_csv(
            f"{target_dir}/summary.csv", index=False
        )
        return RotationalAnalysisResult(
            valid_indices=[],
            time_list=[],
            angle_list=[],
            angular_velocity_list=[],
            signed_angular_velocity_list=[],
        )

    tmp_day = f"repellent_tmp_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_input_root = os.path.join(tmp_root, "data")
        tmp_output_root = os.path.join(tmp_root, "outputs")
        os.makedirs(tmp_input_root, exist_ok=True)
        os.makedirs(tmp_output_root, exist_ok=True)
        _write_temp_config(f"{tmp_input_root}/{tmp_day}/config.ini", len(valid_indices))

        with _param_io_lock:
            orig_input_root = param.input_dir_bef
            orig_output_root = param.save_dir_bef
            try:
                param.input_dir_bef = tmp_input_root
                param.save_dir_bef = tmp_output_root

                save2csv.save_time_list(selected_time_list, tmp_day)
                _save_centroid_coordinate_csv(tmp_day, selected_x_list, selected_y_list)
                rot_df_manage.create_rot_df(tmp_day)
                _write_dummy_angle_fft(tmp_day, len(valid_indices))
                angle_list, angular_velocity_list, signed_angular_velocity_list = (
                    get_angular_velocity.get_angular_velocity(
                        selected_x_list,
                        selected_y_list,
                        tmp_day,
                        time_list=selected_time_list,
                        return_signed_angular_velocity=True,
                        image_y_down=True,
                    )
                )

                if run_fluctuation:
                    fluctuation_analysis.main(angular_velocity_list, tmp_day)
                    make_graph.plot_rot_param(tmp_day)
            finally:
                param.input_dir_bef = orig_input_root
                param.save_dir_bef = orig_output_root

        src_base = f"{tmp_output_root}/{tmp_day}"
        if os.path.isdir(f"{src_base}/angular_velocity"):
            _copytree_replace(f"{src_base}/angular_velocity", f"{target_dir}/angular_velocity")
        if run_fluctuation and os.path.isdir(f"{src_base}/fluctuation_analysis"):
            _copytree_replace(f"{src_base}/fluctuation_analysis", f"{target_dir}/fluctuation_analysis")

    map_df = pd.DataFrame(
        {
            "segment_no": [i + 1 for i in range(len(valid_indices))],
            "original_sample_no": [idx + 1 for idx in valid_indices],
        }
    )
    map_df.to_csv(f"{target_dir}/sample_index_map.csv", index=False)

    if write_time_list:
        time_data = {}
        for i, t_series in enumerate(selected_time_list):
            time_data[f"No.{i + 1}"] = pd.Series(np.asarray(t_series, dtype=float), dtype="float64")
        pd.DataFrame(time_data).to_csv(f"{target_dir}/time_list.csv", index=False)
    return RotationalAnalysisResult(
        valid_indices=valid_indices,
        time_list=selected_time_list,
        angle_list=[np.asarray(a, dtype=float).tolist() for a in angle_list],
        angular_velocity_list=[np.asarray(v, dtype=float).tolist() for v in angular_velocity_list],
        signed_angular_velocity_list=[np.asarray(v, dtype=float).tolist() for v in signed_angular_velocity_list],
    )


def _correct_center_outlier_like_standard(center_series: Sequence[float]) -> List[float]:
    data = np.asarray(center_series, dtype=float).copy()
    if data.size == 0:
        return []

    complement_index_set = set()
    if param.mode_correct_center_outlier == 1:
        mean = float(np.nanmean(data))
        std = float(np.nanstd(data))
        lower_th = mean - param.num_std_center * std
        upper_th = mean + param.num_std_center * std
        complement_index_set.update(np.where((data < lower_th) | (data > upper_th))[0].tolist())
    elif param.mode_correct_center_outlier == 2:
        med = float(np.nanmedian(data))
        mad = float(np.nanmedian(np.abs(data - med)))
        eps = np.finfo(float).eps
        mz = 0.6745 * (data - med) / (mad + eps)
        complement_index_set.update(np.where(np.abs(mz) > 10.0)[0].tolist())

    if not complement_index_set:
        return data.tolist()

    data_aft = data.copy()
    n_neighbors = 2
    for idx in sorted(complement_index_set):
        neighbors = []
        for k in range(1, n_neighbors + 1):
            left = idx - k
            right = idx + k
            if left >= 0 and left not in complement_index_set and np.isfinite(data[left]):
                neighbors.append(float(data[left]))
            if right < len(data) and right not in complement_index_set and np.isfinite(data[right]):
                neighbors.append(float(data[right]))
        if neighbors:
            data_aft[idx] = float(np.nanmean(neighbors))
        else:
            valid = [float(v) for j, v in enumerate(data) if (j not in complement_index_set) and np.isfinite(v)]
            data_aft[idx] = float(np.nanmean(valid)) if valid else np.nan
    return data_aft.tolist()


def estimate_rotation_center_like_standard(
    time_list: Sequence[Sequence[float]],
    x_raw_list: Sequence[Sequence[float]],
    y_raw_list: Sequence[Sequence[float]],
    rise_indices: Optional[Sequence[float]] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    n = min(len(time_list), len(x_raw_list), len(y_raw_list))
    center_x_all: List[List[float]] = []
    center_y_all: List[List[float]] = []

    for i in range(n):
        time_arr = np.asarray(time_list[i], dtype=float)
        x_arr = np.asarray(x_raw_list[i], dtype=float)
        y_arr = np.asarray(y_raw_list[i], dtype=float)
        m = min(len(time_arr), len(x_arr), len(y_arr))
        time_arr = time_arr[:m]
        x_arr = x_arr[:m]
        y_arr = y_arr[:m]

        if m <= 0:
            center_x_all.append([])
            center_y_all.append([])
            continue

        finite_time = np.isfinite(time_arr)
        finite_xy = np.isfinite(x_arr) & np.isfinite(y_arr)
        valid_mask = finite_time & finite_xy
        if np.count_nonzero(valid_mask) < max(3, param.min_ref_centroid_num):
            center_x_mean = float(np.nanmean(x_arr)) if np.isfinite(x_arr).any() else 0.0
            center_y_mean = float(np.nanmean(y_arr)) if np.isfinite(y_arr).any() else 0.0
            center_x_all.append([center_x_mean] * m)
            center_y_all.append([center_y_mean] * m)
            continue

        t = time_arr[valid_mask]
        x = x_arr[valid_mask]
        y = y_arr[valid_mask]
        total_duration_all = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        if total_duration_all <= 0:
            center_x_mean = float(np.nanmean(x)) if np.isfinite(x).any() else 0.0
            center_y_mean = float(np.nanmean(y)) if np.isfinite(y).any() else 0.0
            center_x_all.append([center_x_mean] * m)
            center_y_all.append([center_y_mean] * m)
            continue

        rise_idx = m
        if rise_indices is not None and i < len(rise_indices):
            rise_idx = _normalize_rise_index(float(rise_indices[i]), m)
        pre_mask = valid_mask & (np.arange(m) < rise_idx)
        fft_mask = pre_mask if np.count_nonzero(pre_mask) >= max(3, param.min_ref_centroid_num) else valid_mask
        fft_source = "pre-rise" if fft_mask is pre_mask else "all-time"

        t_fft = time_arr[fft_mask]
        x_fft = x_arr[fft_mask]
        y_fft = y_arr[fft_mask]
        total_duration_fft = float(t_fft[-1] - t_fft[0]) if len(t_fft) > 1 else 0.0
        if total_duration_fft <= 0:
            total_duration_fft = total_duration_all
            t_fft = t
            x_fft = x
            y_fft = y
            fft_source = "all-time"

        frame_rate_fft = max(1e-6, float(len(t_fft)) / total_duration_fft)
        frame_rate_all = max(1e-6, float(len(t)) / total_duration_all)
        x_freq, x_amp = frequency_analysis.fft(x_fft, 1.0 / frame_rate_fft)
        y_freq, y_amp = frequency_analysis.fft(y_fft, 1.0 / frame_rate_fft)
        freq_th = 5.0
        x_mask = np.asarray(x_freq) > freq_th
        y_mask = np.asarray(y_freq) > freq_th
        x_freq = np.asarray(x_freq)[x_mask]
        x_amp = np.asarray(x_amp)[x_mask]
        y_freq = np.asarray(y_freq)[y_mask]
        y_amp = np.asarray(y_amp)[y_mask]

        peak_candidates = []
        if x_freq.size > 0 and x_amp.size > 0 and np.isfinite(x_amp).any():
            peak_candidates.append(float(x_freq[int(np.nanargmax(x_amp))]))
        if y_freq.size > 0 and y_amp.size > 0 and np.isfinite(y_amp).any():
            peak_candidates.append(float(y_freq[int(np.nanargmax(y_amp))]))
        if peak_candidates:
            peak_freq = max(peak_candidates)
        else:
            peak_freq = max(0.1, 1.0 / max(total_duration_fft, 1e-6))

        width_time = param.n_rotations / max(peak_freq, 1e-6)
        width_time = min(max(width_time, 1.0 / frame_rate_fft), total_duration_fft)
        print(f"No.{i + 1} width_time ({fft_source}): {width_time:.3f} s")

        center_x_series: List[float] = []
        center_y_series: List[float] = []
        start_time = float(t[0])
        dt = 1.0 / frame_rate_all
        while True:
            cond = (t >= start_time) & (t < start_time + width_time)
            x_win = x[cond]
            y_win = y[cond]
            if len(x_win) < param.min_ref_centroid_num:
                center_x = np.nan
                center_y = np.nan
            else:
                center_x, center_y, _, _, _ = get_centroid_coordinate.calculate_ellipse_properties(
                    x_win.reshape(-1, 1),
                    y_win.reshape(-1, 1),
                )
            center_x_series.append(float(center_x))
            center_y_series.append(float(center_y))

            start_time += dt
            if start_time + width_time >= float(t[-1]):
                rest = len(t) - len(center_x_series)
                cx_valid = np.asarray(center_x_series, dtype=float)
                cy_valid = np.asarray(center_y_series, dtype=float)
                if np.isnan(cx_valid).any():
                    mean_x = float(np.nanmean(cx_valid)) if np.isfinite(cx_valid).any() else 0.0
                    cx_valid = np.where(np.isnan(cx_valid), mean_x, cx_valid)
                if np.isnan(cy_valid).any():
                    mean_y = float(np.nanmean(cy_valid)) if np.isfinite(cy_valid).any() else 0.0
                    cy_valid = np.where(np.isnan(cy_valid), mean_y, cy_valid)
                center_x_series = cx_valid.tolist()
                center_y_series = cy_valid.tolist()
                if rest > 0 and center_x_series:
                    center_x_series.extend([center_x_series[-1]] * rest)
                    center_y_series.extend([center_y_series[-1]] * rest)
                break

        if param.flag_correct_center_outlier:
            center_x_series = _correct_center_outlier_like_standard(center_x_series)
            center_y_series = _correct_center_outlier_like_standard(center_y_series)

        # Expand back to original length (including invalid points) by nearest previous value.
        cx_full = np.full(m, np.nan, dtype=float)
        cy_full = np.full(m, np.nan, dtype=float)
        cx_full[valid_mask] = np.asarray(center_x_series, dtype=float)[: np.count_nonzero(valid_mask)]
        cy_full[valid_mask] = np.asarray(center_y_series, dtype=float)[: np.count_nonzero(valid_mask)]
        for arr in [cx_full, cy_full]:
            if np.isnan(arr).all():
                arr[:] = 0.0
            else:
                first_valid = np.where(~np.isnan(arr))[0][0]
                arr[:first_valid] = arr[first_valid]
                for k in range(first_valid + 1, len(arr)):
                    if np.isnan(arr[k]):
                        arr[k] = arr[k - 1]

        center_x_all.append(cx_full.tolist())
        center_y_all.append(cy_full.tolist())

    return center_x_all, center_y_all


def estimate_rotation_center_validated(
    time_list: Sequence[Sequence[float]],
    x_raw_list: Sequence[Sequence[float]],
    y_raw_list: Sequence[Sequence[float]],
    stop_indices: Optional[Sequence[float]] = None,
) -> Tuple[List[List[float]], List[List[float]], List[dict]]:
    """Fit supported centroid orbits without carrying centers through invalid spans."""
    n = min(len(time_list), len(x_raw_list), len(y_raw_list))
    center_x_all: List[List[float]] = []
    center_y_all: List[List[float]] = []
    assessments: List[dict] = []
    for i in range(n):
        t = np.asarray(time_list[i], dtype=float)
        x = np.asarray(x_raw_list[i], dtype=float)
        y = np.asarray(y_raw_list[i], dtype=float)
        m = min(len(t), len(x), len(y))
        centers = np.full((m, 2), np.nan)
        stop = m
        if stop_indices is not None and i < len(stop_indices) and np.isfinite(stop_indices[i]):
            stop = _normalize_rise_index(float(stop_indices[i]), m)
        if stop >= 30:
            centers[:stop], rows = estimate_center_series(t[:stop], np.column_stack((x[:stop], y[:stop])))
        else:
            rows = []
        for row in rows:
            row["sample_no"] = i + 1
            row["anchor_time_sec"] = float(t[row["anchor_frame_0based"]])
            row["stop_frame_0based"] = stop if stop < m else np.nan
            assessments.append(row)
        center_x_all.append(centers[:, 0].tolist())
        center_y_all.append(centers[:, 1].tolist())
    return center_x_all, center_y_all, assessments


def _estimate_window_frames_from_fft(
    time_arr: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray, rise_idx: Optional[int] = None
) -> int:
    finite_time = np.isfinite(time_arr)
    finite_xy = np.isfinite(x_arr) & np.isfinite(y_arr)
    valid_mask = finite_time & finite_xy
    if np.count_nonzero(valid_mask) < max(3, param.min_ref_centroid_num):
        base = min(len(time_arr), len(x_arr), len(y_arr))
        return max(3, min(base if base % 2 == 1 else max(3, base - 1), 301))

    if rise_idx is None:
        rise_idx = len(time_arr)
    rise_idx = max(0, min(int(rise_idx), len(time_arr)))
    pre_mask = valid_mask & (np.arange(len(time_arr)) < rise_idx)
    fft_mask = pre_mask if np.count_nonzero(pre_mask) >= max(3, param.min_ref_centroid_num) else valid_mask

    t = time_arr[fft_mask]
    x = x_arr[fft_mask]
    y = y_arr[fft_mask]
    total_duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    if total_duration <= 0:
        return 3

    frame_rate = max(1e-6, float(len(t)) / total_duration)
    x_freq, x_amp = frequency_analysis.fft(x, 1.0 / frame_rate)
    y_freq, y_amp = frequency_analysis.fft(y, 1.0 / frame_rate)
    freq_th = 5.0
    x_mask = np.asarray(x_freq) > freq_th
    y_mask = np.asarray(y_freq) > freq_th
    x_freq = np.asarray(x_freq)[x_mask]
    x_amp = np.asarray(x_amp)[x_mask]
    y_freq = np.asarray(y_freq)[y_mask]
    y_amp = np.asarray(y_amp)[y_mask]

    peak_candidates = []
    if x_freq.size > 0 and x_amp.size > 0 and np.isfinite(x_amp).any():
        peak_candidates.append(float(x_freq[int(np.nanargmax(x_amp))]))
    if y_freq.size > 0 and y_amp.size > 0 and np.isfinite(y_amp).any():
        peak_candidates.append(float(y_freq[int(np.nanargmax(y_amp))]))
    if peak_candidates:
        peak_freq = max(peak_candidates)
    else:
        peak_freq = max(0.1, 1.0 / max(total_duration, 1e-6))

    width_time = param.n_rotations / max(peak_freq, 1e-6)
    width_time = min(max(width_time, 1.0 / frame_rate), total_duration)
    frames = max(3, int(round(width_time * frame_rate)))
    if frames % 2 == 0:
        frames += 1
    max_valid = max(3, int(np.count_nonzero(valid_mask)))
    frames = min(frames, max_valid if max_valid % 2 == 1 else max(3, max_valid - 1))
    return max(3, frames)


def _rolling_stat(arr: np.ndarray, window: int, stat: Literal["mean", "median"]) -> np.ndarray:
    s = pd.Series(arr, dtype="float64")
    if stat == "mean":
        out = s.rolling(window=window, center=True, min_periods=1).mean()
    else:
        out = s.rolling(window=window, center=True, min_periods=1).median()
    return out.to_numpy(dtype=float)


def detect_rotation_stop_indices(
    time_list: Sequence[Sequence[float]],
    x_raw_list: Sequence[Sequence[float]],
    y_raw_list: Sequence[Sequence[float]],
    rise_indices: Sequence[float],
    activity_ratio: float = param.stop_activity_ratio,
    min_duration_rotations: float = param.stop_min_duration_rotations,
) -> List[float]:
    """Return the first post-rise frame of sustained low rotational activity.

    Activity is the RMS spatial spread in a one-rotation trailing window.  Its
    pre-rise median is the per-sample reference, so absolute coordinate units
    and bead sizes do not affect the threshold.  Windows with insufficient
    finite points are ignored rather than treated as stationary.
    """
    if not 0.0 < activity_ratio < 1.0:
        raise ValueError("activity_ratio must be between 0 and 1.")
    if min_duration_rotations <= 0.0:
        raise ValueError("min_duration_rotations must be positive.")

    n = min(len(time_list), len(x_raw_list), len(y_raw_list), len(rise_indices))
    stop_indices: List[float] = []
    for i in range(n):
        t = np.asarray(time_list[i], dtype=float)
        x = np.asarray(x_raw_list[i], dtype=float)
        y = np.asarray(y_raw_list[i], dtype=float)
        m = min(len(t), len(x), len(y))
        if m <= 0:
            stop_indices.append(float("nan"))
            continue

        t, x, y = t[:m], x[:m], y[:m]
        rise_idx = _normalize_rise_index(float(rise_indices[i]), m)
        window = _estimate_window_frames_from_fft(t, x, y, rise_idx=rise_idx)
        # A sparse acquisition can contain a long missing interval after
        # stopping.  Require enough actual observations to measure spread, but
        # do not require every frame in the nominal one-rotation window.
        min_finite = max(param.min_ref_centroid_num, int(np.ceil(window * 0.2)))
        activity = np.full(m, np.nan, dtype=float)
        for end in range(window - 1, m):
            sl = slice(end - window + 1, end + 1)
            finite = np.isfinite(x[sl]) & np.isfinite(y[sl])
            if np.count_nonzero(finite) < min_finite:
                continue
            x_win, y_win = x[sl][finite], y[sl][finite]
            activity[end] = float(np.sqrt(np.var(x_win) + np.var(y_win)))

        baseline = activity[window - 1 : rise_idx]
        baseline = baseline[np.isfinite(baseline) & (baseline > 0.0)]
        if baseline.size == 0:
            stop_indices.append(float("nan"))
            continue

        threshold = float(np.median(baseline) * activity_ratio)
        duration = max(1, int(np.ceil(window * min_duration_rotations)))
        post_start = max(rise_idx + window - 1, window - 1)
        low_run = 0
        low_start = -1
        detected = float("nan")
        for idx in range(post_start, m):
            if not np.isfinite(activity[idx]):
                # Missing observations cannot establish a stop, but also
                # should not discard a low-activity run observed on both
                # sides of a gap.
                continue
            if activity[idx] < threshold:
                if low_run == 0:
                    low_start = idx
                low_run += 1
                if low_run >= duration:
                    detected = float(low_start)
                    break
            else:
                low_run = 0
                low_start = -1
        stop_indices.append(detected)

    return stop_indices


def resolve_rotation_stop_indices(
    time_list: Sequence[Sequence[float]],
    rise_indices: Sequence[float],
    automatic_stop_indices: Sequence[float],
    manual_stop_indices: Optional[Sequence[Optional[int]]] = None,
    *,
    require_rise_boundary: bool = False,
) -> Tuple[List[float], List[str]]:
    """Prefer valid manual stop indices, with automatic detection as fallback."""
    n = min(len(time_list), len(rise_indices), len(automatic_stop_indices))
    resolved: List[float] = []
    sources: List[str] = []
    for i in range(n):
        m = len(time_list[i])
        boundary = float(rise_indices[i])
        if require_rise_boundary and not np.isfinite(boundary):
            resolved.append(float("nan"))
            sources.append("rise_boundary_unavailable")
            continue
        rise_idx = _normalize_rise_index(boundary, m)
        manual_idx = (
            manual_stop_indices[i] if manual_stop_indices is not None and i < len(manual_stop_indices) else None
        )
        if manual_idx is not None:
            if manual_idx >= m:
                raise ValueError(f"Manual stop-frame index for sample No.{i + 1} is outside the series: {manual_idx}")
            if manual_idx <= rise_idx:
                raise ValueError(
                    f"Manual stop-frame index for sample No.{i + 1} must be after the rise index: {manual_idx}"
                )
            resolved.append(float(manual_idx))
            sources.append("manual")
        elif np.isfinite(automatic_stop_indices[i]):
            resolved.append(float(automatic_stop_indices[i]))
            sources.append("auto")
        else:
            resolved.append(float("nan"))
            sources.append("none")
    return resolved, sources


def apply_post_rise_center_strategy(
    time_list: Sequence[Sequence[float]],
    x_raw_list: Sequence[Sequence[float]],
    y_raw_list: Sequence[Sequence[float]],
    center_x_standard_list: Sequence[Sequence[float]],
    center_y_standard_list: Sequence[Sequence[float]],
    rise_indices: Sequence[float],
    post_rise_center_mode: int = 2,
    stop_indices: Optional[Sequence[float]] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    n = min(
        len(time_list),
        len(x_raw_list),
        len(y_raw_list),
        len(center_x_standard_list),
        len(center_y_standard_list),
        len(rise_indices),
    )
    out_center_x_list: List[List[float]] = []
    out_center_y_list: List[List[float]] = []

    for i in range(n):
        t = np.asarray(time_list[i], dtype=float)
        x_raw = np.asarray(x_raw_list[i], dtype=float)
        y_raw = np.asarray(y_raw_list[i], dtype=float)
        cx_std = np.asarray(center_x_standard_list[i], dtype=float)
        cy_std = np.asarray(center_y_standard_list[i], dtype=float)
        m = min(len(t), len(x_raw), len(y_raw), len(cx_std), len(cy_std))
        if m <= 0:
            out_center_x_list.append([])
            out_center_y_list.append([])
            continue

        t = t[:m]
        x_raw = x_raw[:m]
        y_raw = y_raw[:m]
        cx_std = _fill_center_nan_with_previous(cx_std[:m].tolist())
        cy_std = _fill_center_nan_with_previous(cy_std[:m].tolist())
        rise_idx = _normalize_rise_index(float(rise_indices[i]), m)

        cx_final = cx_std.copy()
        cy_final = cy_std.copy()
        if rise_idx < m:
            if post_rise_center_mode == 3:
                x_post = x_raw[rise_idx:]
                y_post = y_raw[rise_idx:]
                cx_post = float(np.nanmean(x_post)) if np.isfinite(x_post).any() else float(np.nanmean(x_raw))
                cy_post = float(np.nanmean(y_post)) if np.isfinite(y_post).any() else float(np.nanmean(y_raw))
                if not np.isfinite(cx_post):
                    cx_post = 0.0
                if not np.isfinite(cy_post):
                    cy_post = 0.0
                cx_final[rise_idx:] = cx_post
                cy_final[rise_idx:] = cy_post
            else:
                window = _estimate_window_frames_from_fft(t, x_raw, y_raw, rise_idx=rise_idx)
                stat_mode: Literal["mean", "median"] = "mean" if post_rise_center_mode == 1 else "median"
                cx_slide = _rolling_stat(x_raw, window=window, stat=stat_mode)
                cy_slide = _rolling_stat(y_raw, window=window, stat=stat_mode)
                cx_slide = _fill_center_nan_with_previous(cx_slide.tolist())
                cy_slide = _fill_center_nan_with_previous(cy_slide.tolist())
                cx_final[rise_idx:] = cx_slide[rise_idx:]
                cy_final[rise_idx:] = cy_slide[rise_idx:]

        if stop_indices is not None and i < len(stop_indices) and np.isfinite(stop_indices[i]):
            stop_idx = _normalize_rise_index(float(stop_indices[i]), m)
            if stop_idx > rise_idx:
                # Fit directly to the final complete pre-stop rotation.  The
                # standard-center series is forward-looking, so using its last
                # values would contaminate this snapshot with stationary data.
                window = _estimate_window_frames_from_fft(t, x_raw, y_raw, rise_idx=rise_idx)
                ref_start = max(rise_idx, stop_idx - window)
                ref_x = x_raw[ref_start:stop_idx]
                ref_y = y_raw[ref_start:stop_idx]
                finite = np.isfinite(ref_x) & np.isfinite(ref_y)
                if np.count_nonzero(finite) >= param.min_ref_centroid_num:
                    # The unconstrained origin-dependent conic can displace
                    # the center even for a perfectly circular final orbit.
                    snapshot = estimate_center(np.column_stack((ref_x[finite], ref_y[finite])), "ellipse_constrained")
                    if snapshot.computationally_ok and snapshot.center is not None:
                        cx_final[stop_idx:] = float(snapshot.center[0])
                        cy_final[stop_idx:] = float(snapshot.center[1])

        out_center_x_list.append(cx_final.tolist())
        out_center_y_list.append(cy_final.tolist())

    return out_center_x_list, out_center_y_list


def save_segment_center_coordinate(
    day: str,
    segment_subdir: str,
    center_x_list: Sequence[Sequence[float]],
    center_y_list: Sequence[Sequence[float]],
) -> None:
    n = min(len(center_x_list), len(center_y_list))
    save_dir = f"{response_root(day)}/{segment_subdir}/center_coordinate"
    os.makedirs(save_dir, exist_ok=True)
    data = {}
    for i in range(n):
        data[f"No.{i + 1}_x"] = pd.Series(np.asarray(center_x_list[i], dtype=float), dtype="float64")
        data[f"No.{i + 1}_y"] = pd.Series(np.asarray(center_y_list[i], dtype=float), dtype="float64")
    pd.DataFrame(data).to_csv(f"{save_dir}/center_coordinate.csv", index=False)


def save_center_assessments(day: str, assessments: Sequence[dict]) -> None:
    """Save window decisions separately from the unchanged center CSV columns."""
    save_dir = f"{response_root(day)}/00_all_rotational_analysis/center_coordinate"
    os.makedirs(save_dir, exist_ok=True)
    data = pd.DataFrame(assessments)
    required = ["sample_no", "anchor_frame_0based", "anchor_time_sec", "gate_pass", "gate_failure"]
    data = data.reindex(columns=required + [column for column in data.columns if column not in required])
    data.to_csv(f"{save_dir}/center_assessment.csv", index=False)


def subtract_center_from_raw(
    x_raw_list: Sequence[Sequence[float]],
    y_raw_list: Sequence[Sequence[float]],
    center_x_list: Sequence[Sequence[float]],
    center_y_list: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[List[float]]]:
    n = min(len(x_raw_list), len(y_raw_list), len(center_x_list), len(center_y_list))
    x_corr_list: List[List[float]] = []
    y_corr_list: List[List[float]] = []
    for i in range(n):
        xr = np.asarray(x_raw_list[i], dtype=float)
        yr = np.asarray(y_raw_list[i], dtype=float)
        cx = np.asarray(center_x_list[i], dtype=float)
        cy = np.asarray(center_y_list[i], dtype=float)
        m = min(len(xr), len(yr), len(cx), len(cy))
        x_corr_list.append((xr[:m] - cx[:m]).tolist())
        y_corr_list.append((yr[:m] - cy[:m]).tolist())
    return x_corr_list, y_corr_list


def split_coordinate_components_by_rise(
    time_list: Sequence[Sequence[float]],
    x_before_list: Sequence[Sequence[float]],
    y_before_list: Sequence[Sequence[float]],
    x_center_list: Sequence[Sequence[float]],
    y_center_list: Sequence[Sequence[float]],
    x_corr_list: Sequence[Sequence[float]],
    y_corr_list: Sequence[Sequence[float]],
    rise_indices: Sequence[float],
    mode: str,
    *,
    require_rise_boundary: bool = False,
) -> Tuple[
    List[List[float]],
    List[List[float]],
    List[List[float]],
    List[List[float]],
    List[List[float]],
    List[List[float]],
    List[List[float]],
]:
    n = min(
        len(time_list),
        len(x_before_list),
        len(y_before_list),
        len(x_center_list),
        len(y_center_list),
        len(x_corr_list),
        len(y_corr_list),
        len(rise_indices),
    )
    out_t: List[List[float]] = []
    out_x_before: List[List[float]] = []
    out_y_before: List[List[float]] = []
    out_x_center: List[List[float]] = []
    out_y_center: List[List[float]] = []
    out_x_corr: List[List[float]] = []
    out_y_corr: List[List[float]] = []

    for i in range(n):
        t = np.asarray(time_list[i], dtype=float)
        xb = np.asarray(x_before_list[i], dtype=float)
        yb = np.asarray(y_before_list[i], dtype=float)
        xc = np.asarray(x_center_list[i], dtype=float)
        yc = np.asarray(y_center_list[i], dtype=float)
        xg = np.asarray(x_corr_list[i], dtype=float)
        yg = np.asarray(y_corr_list[i], dtype=float)
        m = min(len(t), len(xb), len(yb), len(xc), len(yc), len(xg), len(yg))
        boundary = float(rise_indices[i])
        if m <= 0 or (require_rise_boundary and not np.isfinite(boundary)):
            out_t.append([])
            out_x_before.append([])
            out_y_before.append([])
            out_x_center.append([])
            out_y_center.append([])
            out_x_corr.append([])
            out_y_corr.append([])
            continue

        t = t[:m]
        xb = xb[:m]
        yb = yb[:m]
        xc = xc[:m]
        yc = yc[:m]
        xg = xg[:m]
        yg = yg[:m]
        rise_idx = _normalize_rise_index(boundary, m)

        if mode == "pre":
            sl = slice(0, rise_idx)
        elif mode == "post":
            sl = slice(rise_idx, m)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        out_t.append(t[sl].tolist())
        out_x_before.append(xb[sl].tolist())
        out_y_before.append(yb[sl].tolist())
        out_x_center.append(xc[sl].tolist())
        out_y_center.append(yc[sl].tolist())
        out_x_corr.append(xg[sl].tolist())
        out_y_corr.append(yg[sl].tolist())

    return out_t, out_x_before, out_y_before, out_x_center, out_y_center, out_x_corr, out_y_corr


def split_rotational_series_by_rise(
    time_list: Sequence[Sequence[float]],
    angle_list: Sequence[Sequence[float]],
    angular_velocity_list: Sequence[Sequence[float]],
    valid_indices: Sequence[int],
    rise_indices: Sequence[float],
    mode: str,
    rise_time_list: Optional[Sequence[float]] = None,
    *,
    require_rise_boundary: bool = False,
) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
    out_time: List[List[float]] = []
    out_angle: List[List[float]] = []
    out_av: List[List[float]] = []

    n = min(len(time_list), len(angle_list), len(angular_velocity_list), len(valid_indices))
    for i in range(n):
        t = np.asarray(time_list[i], dtype=float)
        ang = np.asarray(angle_list[i], dtype=float)
        av = np.asarray(angular_velocity_list[i], dtype=float)
        m = min(len(t), len(ang), len(av) + 1)
        t = t[:m]
        ang = ang[:m]
        point_sampled = len(av) == len(t)
        av = av[:m] if point_sampled else av[: max(0, m - 1)]

        orig_idx = int(valid_indices[i])
        boundary = float(rise_indices[orig_idx]) if orig_idx < len(rise_indices) else np.nan
        if require_rise_boundary and not np.isfinite(boundary):
            out_time.append([])
            out_angle.append([])
            out_av.append([])
            continue

        rise_idx = _normalize_rise_index(boundary, m)
        if rise_time_list is not None:
            rise_time = rise_time_list[orig_idx] if orig_idx < len(rise_time_list) else np.nan
            rise_idx = int(np.searchsorted(t, rise_time)) if np.isfinite(rise_time) else m
        if mode == "pre":
            t_seg = t[:rise_idx]
            ang_seg = ang[:rise_idx]
            av_seg = av[:rise_idx] if point_sampled else av[: max(0, rise_idx - 1)]
        elif mode == "post":
            t_seg = t[rise_idx:]
            ang_seg = ang[rise_idx:]
            av_seg = av[rise_idx:]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        out_time.append(t_seg.tolist())
        out_angle.append(ang_seg.tolist())
        out_av.append(av_seg.tolist())

    return out_time, out_angle, out_av


def save_segment_angular_velocity_outputs(
    day: str,
    segment_subdir: str,
    time_list: Sequence[Sequence[float]],
    angle_list: Sequence[Sequence[float]],
    angular_velocity_list: Sequence[Sequence[float]],
    original_sample_indices: Optional[Sequence[int]] = None,
    rise_time_list: Optional[Sequence[float]] = None,
    write_time_list: bool = True,
    source_frame_list: Optional[Sequence[Sequence[float]]] = None,
) -> None:
    save_dir = f"{response_root(day)}/{segment_subdir}/angular_velocity"
    os.makedirs(save_dir, exist_ok=True)

    n = min(len(time_list), len(angle_list), len(angular_velocity_list))
    angle_df = {}
    av_df = {}
    for i in range(n):
        a = np.asarray(angle_list[i], dtype=float)
        v = np.asarray(angular_velocity_list[i], dtype=float)
        angle_df[f"No.{i + 1}"] = pd.Series(a, dtype="float64")
        av_df[f"No.{i + 1}"] = pd.Series(v, dtype="float64")

    pd.DataFrame(angle_df).to_csv(f"{save_dir}/angle_time-series.csv", index=False)
    pd.DataFrame(av_df).to_csv(f"{save_dir}/angular-velocity_time-series.csv", index=False)
    if source_frame_list is not None:
        if len(source_frame_list) != n or any(len(source_frame_list[i]) != len(time_list[i]) for i in range(n)):
            raise ValueError("source_frame_list must match the saved time series")
        source_df = {f"No.{i + 1}": pd.Series(source_frame_list[i], dtype="Int64") for i in range(n)}
        pd.DataFrame(source_df).to_csv(f"{save_dir}/source_frame_1based_time-series.csv", index=False)
    if write_time_list:
        time_df = {}
        for i in range(n):
            time_df[f"No.{i + 1}"] = pd.Series(np.asarray(time_list[i], dtype=float), dtype="float64")
        pd.DataFrame(time_df).to_csv(f"{response_root(day)}/{segment_subdir}/time_list.csv", index=False)

    if original_sample_indices is not None:
        map_df = pd.DataFrame(
            {
                "segment_no": [i + 1 for i in range(n)],
                "original_sample_no": [int(original_sample_indices[i]) + 1 for i in range(n)],
            }
        )
        map_df.to_csv(f"{response_root(day)}/{segment_subdir}/sample_index_map.csv", index=False)

    make_graph.plot_repellent_angular_velocity_onecol(
        time_list,
        angle_list,
        angular_velocity_list,
        save_dir,
        rise_time_list=rise_time_list,
    )


def _get_valid_pre_rise_indices(
    pre_time_list: Sequence[Sequence[float]],
    pre_angular_velocity_list: Sequence[Sequence[float]],
) -> List[int]:
    valid_indices: List[int] = []
    for i, (time_i, av_i) in enumerate(zip(pre_time_list, pre_angular_velocity_list)):
        if len(time_i) < 2 or len(av_i) < 3:
            continue
        if float(time_i[-1]) <= float(time_i[0]):
            continue
        if np.count_nonzero(np.isfinite(np.asarray(av_i, dtype=float))) < max(3, param.min_ref_av_num):
            continue
        valid_indices.append(i)
    return valid_indices


def run_pre_rise_fluctuation(
    pre_time_list: Sequence[Sequence[float]],
    pre_angular_velocity_list: Sequence[Sequence[float]],
    day: str,
    original_sample_indices: Optional[Sequence[int]] = None,
) -> List[int]:
    target_dir = f"{response_root(day)}/02_pre_rise_fluctuation"
    os.makedirs(target_dir, exist_ok=True)

    valid_indices = _get_valid_pre_rise_indices(pre_time_list, pre_angular_velocity_list)
    if not valid_indices:
        pd.DataFrame(
            [{"message": "No sample has enough pre-rise data for fluctuation analysis.", "analyzed_samples": 0}]
        ).to_csv(f"{target_dir}/summary.csv", index=False)
        return []

    selected_time_list = [list(pre_time_list[i]) for i in valid_indices]
    selected_av_list = [np.asarray(pre_angular_velocity_list[i], dtype=float) for i in valid_indices]

    tmp_day = f"repellent_tmp_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_input_root = os.path.join(tmp_root, "data")
        tmp_output_root = os.path.join(tmp_root, "outputs")
        os.makedirs(tmp_input_root, exist_ok=True)
        os.makedirs(tmp_output_root, exist_ok=True)

        _write_temp_config(f"{tmp_input_root}/{tmp_day}/config.ini", len(valid_indices))

        orig_input_root = param.input_dir_bef
        orig_output_root = param.save_dir_bef
        try:
            param.input_dir_bef = tmp_input_root
            param.save_dir_bef = tmp_output_root

            save2csv.save_time_list(selected_time_list, tmp_day)
            rot_df_manage.create_rot_df(tmp_day)
            _write_dummy_angle_fft(tmp_day, len(valid_indices))
            fluctuation_analysis.main(selected_av_list, tmp_day)
            make_graph.plot_rot_param(tmp_day)
        finally:
            param.input_dir_bef = orig_input_root
            param.save_dir_bef = orig_output_root

        src_dir = f"{tmp_output_root}/{tmp_day}/fluctuation_analysis"
        target_fluc_dir = f"{target_dir}/fluctuation_analysis"
        if os.path.isdir(target_fluc_dir):
            shutil.rmtree(target_fluc_dir)
        shutil.copytree(src_dir, target_fluc_dir)

    if original_sample_indices is None:
        original_indices = [idx + 1 for idx in valid_indices]
    else:
        original_indices = []
        for idx in valid_indices:
            if idx < len(original_sample_indices):
                original_indices.append(int(original_sample_indices[idx]) + 1)
            else:
                original_indices.append(int(idx) + 1)

    map_df = pd.DataFrame(
        {
            "pre_rise_fluctuation_no": [i + 1 for i in range(len(valid_indices))],
            "original_sample_no": original_indices,
        }
    )
    map_df.to_csv(f"{target_dir}/sample_index_map.csv", index=False)
    return valid_indices


def add_rise_time_to_results(
    day: str,
    results: List[Dict[str, Any]],
    time_list: Sequence[Sequence[float]],
) -> None:
    flag_use_manual_rise_time = param.get_flag_use_manual_rise_time(day, default_flag=False)
    manual_override_list: List[bool] = [False] * len(results)

    if flag_use_manual_rise_time:
        manual_rise_time_list = param.get_manual_rise_time_sec_config(day)

        if len(manual_rise_time_list) != len(results):
            raise ValueError(
                "Length mismatch: manual_rise_time_sec must have the same number of values "
                f"as samples. manual={len(manual_rise_time_list)}, results={len(results)}"
            )

        for i, result in enumerate(results):
            manual_rise_time = manual_rise_time_list[i]
            # None, NaN, auto, and blank config values deliberately preserve
            # the automatic detection for that individual sample.
            if manual_rise_time is None:
                continue
            manual_rise_time = float(manual_rise_time)
            manual_override_list[i] = True
            if "method" in result:
                result["automatic_detection"] = dict(result)
                result.update(method="manual_time_config", status="provided", reason="manual_time_config")
                result["rise_time_sec"] = None
                result["rise_source_frame"] = None

            if i >= len(time_list):
                result["rise_index"] = np.nan
                result["rise_time"] = manual_rise_time
                continue

            t = np.asarray(time_list[i], dtype=float)

            if t.size == 0:
                result["rise_index"] = np.nan
                result["rise_time"] = manual_rise_time
                continue

            finite_idx = np.flatnonzero(np.isfinite(t))
            if finite_idx.size == 0:
                result["rise_index"] = np.nan
                result["rise_time"] = manual_rise_time
                continue

            finite_t = t[finite_idx]
            insert_pos = int(np.searchsorted(finite_t, manual_rise_time, side="left"))

            if insert_pos >= finite_idx.size:
                rise_idx = len(t)
            else:
                rise_idx = int(finite_idx[insert_pos])

            result["rise_index"] = float(rise_idx)
            result["rise_time"] = manual_rise_time
            result["baseline_mean"] = np.nan
            result["baseline_std"] = np.nan
            result["threshold"] = np.nan
            result["num_frames"] = float(len(t))
            result["sample_no"] = float(i + 1)

    for i, result in enumerate(results):
        if manual_override_list[i]:
            continue
        if i >= len(time_list):
            result["rise_time"] = np.nan
            continue

        t = np.asarray(time_list[i], dtype=float)
        if t.size == 0:
            result["rise_time"] = np.nan
            continue

        rise_index = result.get("rise_index", np.nan)
        if rise_index is None or not np.isfinite(rise_index):
            result["rise_time"] = np.nan
            continue

        rise_idx = int(rise_index)
        if rise_idx < 0:
            result["rise_time"] = np.nan
            continue
        if rise_idx >= len(t):
            finite_t = t[np.isfinite(t)]
            result["rise_time"] = float(finite_t[-1]) if finite_t.size > 0 else np.nan
            continue

        rise_time = t[rise_idx]
        result["rise_time"] = float(rise_time) if np.isfinite(rise_time) else np.nan


def ensure_time_list(day: str) -> List[List[float]]:
    # Reuse the canonical raw timeline; a response run never rewrites existing artifacts.
    if os.path.isfile(f"{param.save_dir_bef}/{day}/time_list.csv"):
        table = pd.read_csv(f"{param.save_dir_bef}/{day}/time_list.csv")
        # Source-frame counts disambiguate ragged padding from unavailable final timestamps.
        try:
            avi_paths = input_data.get_ordered_avi_paths(day)
        except FileNotFoundError:
            avi_paths = []
        timelines = []
        for index, (_, column) in enumerate(table.items()):
            valid_indices = np.flatnonzero(column.notna().to_numpy())
            count = int(valid_indices[-1]) + 1 if len(valid_indices) else 0
            if index < len(avi_paths):
                name = os.path.splitext(os.path.basename(avi_paths[index]))[0]
                sidecar = f"{param.save_dir_bef}/{day}/raw_centroid/{name}.json"
                if os.path.isfile(sidecar):
                    with open(sidecar, encoding="utf-8") as stream:
                        source_count = int(json.load(stream)["frame_count"])
                else:
                    capture = cv2.VideoCapture(str(avi_paths[index]))
                    try:
                        source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
                    finally:
                        capture.release()
                    if source_count <= 0:
                        raise ValueError("Cannot establish the source-frame count for the cached timeline")
                if count > source_count:
                    raise ValueError("Cached timeline exceeds the raw source-frame count")
                count = source_count
            timelines.append(column.reindex(range(count)).to_list())
        return timelines
    try:
        get_tiff_info.get_timelist(day)
    except Exception:
        # Fallback: derive time list directly from TIFF metadata if config-based path is unavailable.
        tiff_root = f"{param.input_dir_bef}/{day}/tiff_data"
        sample_names = get_tiff_sample_names(day)
        time_list_all: List[List[float]] = []

        for sample_name in sample_names:
            sample_dir = os.path.join(tiff_root, sample_name)
            # If the expected sample directory does not exist, append an empty/default
            # time list and continue. This prevents FileNotFoundError when sample
            # names from configuration are missing or misspelled.
            if not os.path.isdir(sample_dir):
                time_list_all.append([])
                continue

            frame_names = [
                name
                for name in os.listdir(sample_dir)
                if name.lower().endswith(".tif") or name.lower().endswith(".tiff")
            ]
            frame_names = sorted(frame_names, key=_safe_extract_number)

            base_time = None
            sample_time_list = []
            for frame_name in frame_names:
                frame_path = os.path.join(sample_dir, frame_name)
                with Image.open(frame_path) as img:
                    metadata = getattr(img, "tag_v2", None)
                    if metadata is None:
                        sample_time_list.append(np.nan)
                        continue
                    time_raw = metadata.get(306, None)
                    if time_raw is None:
                        sample_time_list.append(np.nan)
                        continue
                    try:
                        frame_time = datetime.strptime(time_raw, "%m/%d/%Y %H:%M:%S.%f")
                    except (TypeError, ValueError):
                        sample_time_list.append(np.nan)
                        continue
                    if base_time is None:
                        base_time = frame_time
                    sample_time_list.append((frame_time - base_time).total_seconds())
            time_list_all.append(sample_time_list)

        save2csv.save_time_list(time_list_all, day)
        return time_list_all
    return ensure_time_list(day)


def apply_analysis_frame_ranges(
    time_list: Sequence[Sequence[float]],
    series_lists: Sequence[Sequence[Sequence[float]]],
    frame_ranges: Sequence[Optional[Tuple[int, int]]],
) -> Tuple[List[List[float]], List[List[List[float]]], List[Dict[str, object]]]:
    """Synchronously select configured 1-based inclusive source-frame ranges.

    Short series are padded with NaN before selection so every returned value
    retains the same source-frame index as its corresponding timestamp.
    """
    if frame_ranges and len(frame_ranges) != len(time_list):
        raise ValueError(
            "RepellentResponse.analysis_frame_ranges must contain one range per time series. "
            f"ranges={len(frame_ranges)}, samples={len(time_list)}"
        )
    normalized_ranges = list(frame_ranges) if frame_ranges else [None] * len(time_list)
    selected_time: List[List[float]] = []
    selected_series: List[List[List[float]]] = [[] for _ in series_lists]
    range_rows: List[Dict[str, object]] = []

    for sample_index, raw_time in enumerate(time_list):
        t = np.asarray(raw_time, dtype=float)
        source_count = len(t)
        configured_range = normalized_ranges[sample_index]
        if configured_range is None:
            start_1based, end_1based = 1, source_count
        else:
            start_1based, end_1based = configured_range
        if source_count == 0:
            if configured_range is not None:
                raise ValueError(f"No.{sample_index + 1} has no timestamps for configured frame range.")
            start_1based, end_1based = 1, 0
        elif end_1based > source_count:
            raise ValueError(
                f"No.{sample_index + 1} analysis frame range {start_1based}-{end_1based} "
                f"exceeds available frames ({source_count})."
            )
        start = start_1based - 1
        end = end_1based
        selected_t = t[start:end]
        selected_time.append(selected_t.tolist())

        for series_index, all_samples in enumerate(series_lists):
            raw_values = all_samples[sample_index] if sample_index < len(all_samples) else []
            values = np.asarray(raw_values, dtype=float)
            aligned = np.full(source_count, np.nan, dtype=float)
            aligned[: min(source_count, len(values))] = values[:source_count]
            selected_series[series_index].append(aligned[start:end].tolist())

        range_rows.append(
            {
                "sample_no": sample_index + 1,
                "source_start_frame_1based": start_1based,
                "source_end_frame_1based": end_1based,
                "source_start_index_0based": start,
                "source_end_index_0based": end - 1,
                "selected_frame_count": len(selected_t),
                "start_time_sec": float(selected_t[0]) if len(selected_t) else np.nan,
                "end_time_sec": float(selected_t[-1]) if len(selected_t) else np.nan,
            }
        )
    return selected_time, selected_series, range_rows


def cleanup_legacy_repellent_outputs(day: str) -> None:
    root = f"{response_root(day)}"
    # These directories are owned by this analysis.  Do not remove the root
    # itself: users may keep notes or other manual artifacts alongside them.
    generated_dirs = [
        "00_time_list",
        "sign_reference_v2",
        "rotation_center",
        "01_brightness_change",
        "00_all_rotational_analysis",
        "02_pre_rise_fluctuation",
        "03_post_rise_analysis",
        # Legacy generated locations from earlier layouts.
        "center_coordinate",
        "pre_rise_fluctuation",
    ]
    for directory in generated_dirs:
        path = os.path.join(root, directory)
        if os.path.isdir(path):
            shutil.rmtree(path)

    legacy_files = [
        "analysis_method.json",
        "background_intensity_time_series.csv",
        "background_intensity_time_series.png",
        "post_rise_centroid_time_series.csv",
        "rise_summary.csv",
    ]
    for filename in legacy_files:
        path = os.path.join(root, filename)
        if os.path.isfile(path):
            os.remove(path)
