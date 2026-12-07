"""Synthetic checks for original-frame coordinates and signed orbit velocity."""

import numpy as np
import pytest

from utils.functions.centered_orbit import align_orbit_coordinates, orbit_kinematics


def _orbit(time, phase, *, frames=None):
    return align_orbit_coordinates(
        time,
        np.cos(phase),
        -np.sin(phase),
        np.zeros(len(time)),
        np.zeros(len(time)),
        source_frames=frames,
    )


def test_restores_absolute_coordinates_and_tracks_center_adjustments():
    frame = align_orbit_coordinates(
        [0, 0.005, 0.01],
        [1, 0, -1],
        [0, -1, 0],
        [5, 5, 5],
        [7, 7, 7],
        original_center=([5, 4, 5], [7, 7, 7]),
    )
    assert frame.source_frame_1based.tolist() == [1, 2, 3]
    assert frame.centroid_x_um.tolist() == [6, 5, 4]
    assert frame.centroid_y_um.tolist() == [7, 6, 7]
    assert frame.radius_um.tolist() == [1, 1, 1]
    assert frame.source_center_adjusted.tolist() == [False, True, False]


@pytest.mark.parametrize("direction", [1, -1])
def test_orbit_velocity_sign_and_wrap(direction):
    time = np.arange(5) / 200
    phase = direction * np.array([2.8, 3.0, 3.2, 3.4, 3.6])
    frame = orbit_kinematics(_orbit(time, phase))
    assert np.isnan(frame.orbit_omega_rad_s.iloc[0])
    np.testing.assert_allclose(frame.orbit_omega_rad_s.iloc[1:], direction * 40)
    np.testing.assert_allclose(frame.orbit_abs_omega_rad_s.iloc[1:], 40)
    assert frame.orbit_angle_rad.between(-np.pi, np.pi, inclusive="left").all()


def test_padded_columns_and_missing_interior_rows_keep_time_and_frame_identity():
    time = np.array([0, 0.005, np.nan, 0.015, 0.02, np.nan])
    frames = np.arange(201, 207)
    df = align_orbit_coordinates(
        time,
        [1, 1, np.nan, 1, 1],
        [0, 0, np.nan, 0, 0],
        [5, 5, np.nan, 5, 5],
        [7, 7, np.nan, 7, 7],
        source_frames=frames,
    )
    result = orbit_kinematics(df)
    np.testing.assert_equal(result.time_sec.to_numpy(), time)
    np.testing.assert_array_equal(result.source_frame_1based, frames)
    assert result.centroid_x_um.isna().tolist() == [False, False, True, False, False, True]
    assert result.valid_velocity.tolist() == [False, True, False, False, True, False]


def test_orbit_velocity_does_not_cross_time_gap_or_skipped_frame():
    time = np.array([0, 0.005, 0.01, 0.1, 0.105, 0.11, 0.115])
    phase = np.arange(len(time)) * 0.2
    frames = [1, 2, 3, 21, 22, 24, 25]
    result = orbit_kinematics(_orbit(time, phase, frames=frames))
    np.testing.assert_allclose(
        result.orbit_omega_rad_s,
        [np.nan, 40, 40, np.nan, 40, np.nan, 40],
    )


def test_zero_lever_arm_and_missing_center_are_unavailable():
    result = orbit_kinematics(
        align_orbit_coordinates(
            np.arange(6) / 200,
            [1, 1, 0, 1, 1, 1],
            np.zeros(6),
            [5, 5, 5, 5, np.nan, 5],
            np.ones(6),
        )
    )
    assert result.orbit_angle_rad.isna().tolist() == [False, False, True, False, True, False]
    assert result.valid_velocity.tolist() == [False, True, False, False, False, False]
