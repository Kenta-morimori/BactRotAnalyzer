"""Synthetic checks for long-axis and frame-aligned fluctuation measurements."""

import numpy as np

from utils.functions.long_axis_fluctuation import (
    analyze_angular_fluctuation,
    axis_angular_velocity,
    major_axis_deg,
    wrapped_angle_spectrum,
)


def test_long_axis_angular_velocity_recovers_after_missing_frame_without_crossing_it():
    time = np.arange(6) / 200.0
    axis = np.array([10.0, 20.0, np.nan, 40.0, 50.0, 60.0])
    angle, omega = axis_angular_velocity(time, axis)
    assert np.isnan(omega[0])
    assert np.isfinite(omega[1])
    assert np.isnan(omega[2:4]).all()
    assert np.isfinite(omega[4:]).all()
    assert angle[3] == 0.0
    assert np.allclose(omega[4:], -np.deg2rad(10) * 200)


def test_long_axis_sign_on_known_ccw_motion():
    time = np.arange(200) / 200.0
    speed = 2 * np.pi * 7
    ccw_axis = -np.rad2deg(speed * time) % 180.0
    _, ccw = axis_angular_velocity(time, ccw_axis)
    _, cw = axis_angular_velocity(time, -ccw_axis)
    assert np.allclose(ccw[1:], speed)
    assert np.allclose(cw[1:], -speed)


def test_fluctuation_preserves_rows_and_missing_window():
    time = np.arange(100) / 100.0
    omega = 5 + np.sin(2 * np.pi * 2 * time)
    omega[50] = np.nan
    result = analyze_angular_fluctuation(time, omega, windows=(0.1,))
    assert len(result.frame) == len(time)
    assert np.isnan(result.frame.loc[50, "sd_per_mean_0.1s"])
    assert np.isnan(result.frame.loc[48:52, "sd_per_mean_0.1s"]).all()
    assert np.isfinite(result.frame.loc[30, "sd_per_mean_0.1s"])
    assert result.metadata[0]["sample_count"] < 100


def test_fluctuation_window_slides_one_frame_at_both_acquisition_rates():
    for rate in (200, 250):
        time = np.arange(6 * rate) / rate
        omega = 10 + np.sin(2 * np.pi * 2 * time)
        frame = analyze_angular_fluctuation(time, omega, windows=(0.1,)).frame
        interior_second = (time >= 2) & (time < 3)
        assert frame.loc[interior_second, "sd_per_mean_0.1s"].notna().sum() == rate


def test_major_axis_mapping_from_opencv_ellipse():
    # With the long axis as the second returned dimension, OpenCV's angle
    # describes the perpendicular short axis.
    assert major_axis_deg(((0, 0), (30, 120), 90)) == 0
    assert major_axis_deg(((0, 0), (120, 30), 45)) == 45
    assert np.isnan(major_axis_deg(None))


def test_long_axis_phase_breaks_at_timestamp_gap():
    time = np.array([0.0, 0.01, 0.02, 0.20, 0.21, 0.22])
    axis = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    angle, omega = axis_angular_velocity(time, axis)
    assert np.isnan(angle[3])
    assert np.isnan(omega[3:5]).all()
    assert angle[4] == 0.0
    assert np.isfinite(omega[5])


def test_wrapped_angle_fft_uses_longest_continuous_interval():
    time = np.arange(1200) / 200
    phase = (2 * np.pi * 7 * time + np.pi) % (2 * np.pi) - np.pi
    phase[400:500] = np.nan
    spectrum, metadata = wrapped_angle_spectrum(time, phase)
    assert metadata["sample_count"] == 700
    assert metadata["start_index"] == 500
    assert spectrum.frequency_hz.max() < 100
    assert abs(spectrum.loc[spectrum.amplitude_rad.idxmax(), "frequency_hz"] - 7) < 0.3


def test_timestamp_gap_and_missing_timestamp_remain_in_the_fluctuation_series():
    time = np.arange(250) / 200.0
    time[60] = np.nan
    time[130:] += 0.2
    speed = 10 + np.sin(2 * np.pi * 3 * np.arange(250) / 200.0)
    result = analyze_angular_fluctuation(time, speed, windows=(0.1,))
    np.testing.assert_equal(result.frame.time_sec.to_numpy(), time)
    assert result.frame.loc[56:64, "sd_per_mean_0.1s"].isna().all()
    assert result.frame.loc[126:133, "sd_per_mean_0.1s"].isna().all()
    assert np.isfinite(result.frame.loc[170, "sd_per_mean_0.1s"])
    assert result.metadata[0]["start_index"] >= 130
