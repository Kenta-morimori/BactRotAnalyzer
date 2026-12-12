import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from utils.functions.fluctuation_frequency_comparison import (
    CENTERED,
    FLUCTUATION,
    FRAME,
    HIGH_REMOVED,
    LOW_REMOVED,
    MID_ONLY,
    OMEGA,
    TIME,
    compare_fluctuation,
)


def _observations(values):
    count = len(values)
    return pd.DataFrame(
        {FRAME: np.arange(1, count + 1), TIME: np.arange(count) / 200, OMEGA: -3.0, FLUCTUATION: values}
    )


def test_masks_preserve_amplitude_and_phase_at_both_boundaries():
    time = np.arange(2000) / 200
    low = 0.4 * np.sin(2 * np.pi * 0.5 * time + 0.3)
    mid = 0.3 * np.sin(2 * np.pi * 1.0 * time - 0.6) + 0.1 * np.sin(2 * np.pi * 20 * time + 0.4)
    high = 0.2 * np.sin(2 * np.pi * 80 * time + 0.7) + 0.05 * (-1.0) ** np.arange(len(time))
    raw = 2 + low + mid + high
    result = compare_fluctuation(_observations(raw), 200)
    rows = result.rows
    np.testing.assert_allclose(rows[FLUCTUATION], raw)
    np.testing.assert_allclose(rows[CENTERED], low + mid + high, atol=1e-12)
    np.testing.assert_allclose(rows[HIGH_REMOVED], low + mid, atol=1e-12)
    np.testing.assert_allclose(rows[LOW_REMOVED], mid + high, atol=1e-12)
    np.testing.assert_allclose(rows[MID_ONLY], mid, atol=1e-12)
    total = (rows[HIGH_REMOVED] - rows[MID_ONLY]) + rows[MID_ONLY] + (rows[LOW_REMOVED] - rows[MID_ONLY])
    np.testing.assert_allclose(total, rows[CENTERED], atol=1e-12)
    np.testing.assert_allclose(result.amplitudes[[5, 10, 200, 800, 1000]], [0.4, 0.3, 0.1, 0.2, 0.05])
    assert result.metadata["frequency_resolution_hz"] == 0.1
    assert result.metadata["frequency_notes"] == ""

    q1, q3 = np.quantile(raw, [0.25, 0.75])
    low_group, high_group = raw <= q1, raw >= q3
    for record, values in zip(result.groups, (raw, low + mid, mid + high, mid)):
        assert record["low_count"] == sum(low_group)
        assert record["high_count"] == sum(high_group)
        assert record["low_mean"] == pytest.approx(values[low_group].mean())
        assert record["high_mean"] == pytest.approx(values[high_group].mean())
        assert record["high_minus_low"] == pytest.approx(values[high_group].mean() - values[low_group].mean())


def test_odd_length_keeps_last_sample_and_reports_absent_cutoff_bins():
    count = 199
    time = np.arange(count)
    mid = 0.25 * np.sin(2 * np.pi * 18 * time / count + 0.4)
    high = 0.5 * np.sin(2 * np.pi * 99 * time / count - 0.4)
    result = compare_fluctuation(_observations(1 + mid + high), 200)
    np.testing.assert_allclose(result.rows[HIGH_REMOVED], mid, atol=1e-12)
    np.testing.assert_allclose(result.rows[LOW_REMOVED], mid + high, atol=1e-12)
    np.testing.assert_allclose(result.amplitudes[[18, 99]], [0.25, 0.5])
    assert result.frequencies[-1] < 100
    assert result.metadata["frequency_notes"] == "no_exact_1_hz_bin|no_exact_80_hz_bin|empty_low_band"
    assert result.metadata["low_bin_count"] == 0
    assert result.metadata["high_bin_count"] > 0


@pytest.mark.parametrize("gap", ["missing_fluctuation", "missing_time", "source_frame", "long_dt", "short_dt", "reset"])
def test_equal_length_segments_choose_first_without_reindexing(gap):
    rows = _observations(np.arange(7.0) + 1)
    if gap == "missing_fluctuation":
        rows.loc[3, FLUCTUATION] = np.nan
    elif gap == "missing_time":
        rows.loc[3, TIME] = np.nan
    else:
        rows = rows.iloc[:6].copy()
        if gap == "source_frame":
            rows.loc[3:, FRAME] += 1
        else:
            rows.loc[3:, TIME] += {"long_dt": 0.000051, "short_dt": -0.000051, "reset": -0.015}[gap]
    rows[OMEGA] = np.nan
    result = compare_fluctuation(rows, 200)
    pd.testing.assert_frame_equal(result.rows[rows.columns], rows)
    assert result.rows["in_fft_segment"].tolist() == [True, True, True] + [False] * (len(rows) - 3)
    assert result.metadata["start_frame_1based"] == 1
    assert result.metadata["end_frame_1based"] == 3
    assert result.metadata["end_time_sec"] == 0.01
    assert result.rows[[HIGH_REMOVED, LOW_REMOVED, MID_ONLY]].iloc[3:].isna().all().all()


def test_inclusive_timestamp_tolerance_with_original_times():
    rows = _observations(np.arange(3.0))
    rows[TIME] = [4.0, 4.00495, 4.01]
    result = compare_fluctuation(rows, 200)
    assert result.metadata["sample_count"] == 3


@pytest.mark.parametrize(
    "values,count,reason,group_reason",
    [
        ([], 0, "no_valid_observations", "no_valid_observations"),
        ([np.nan], 0, "no_valid_observations", "no_valid_observations"),
        ([np.nan, 1], 1, "fewer_than_two_samples", "fewer_than_two_samples"),
        ([1, 1, 1], 3, "", "quartiles_coincide"),
    ],
)
def test_unavailable_results_have_reasons(values, count, reason, group_reason):
    result = compare_fluctuation(_observations(values), 200)
    assert result.metadata["sample_count"] == count
    assert result.metadata["reason"] == reason
    assert all(group["reason"] == group_reason and group["high_minus_low"] is None for group in result.groups)
    if reason:
        assert result.frequencies.size == 0
        assert not result.rows["in_fft_segment"].any()
        assert result.rows[[CENTERED, HIGH_REMOVED, LOW_REMOVED, MID_ONLY]].isna().all().all()


def test_cli_preserves_7_cells_and_runs_only_from_clean_git(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    workspace = Path(__file__).resolve().parents[1]
    script = "scripts/compare_fluctuation_frequency.py"
    for file in (
        script,
        "utils/functions/fluctuation_frequency_comparison.py",
        "utils/functions/observation_timebase.py",
        "utils/run_context.py",
    ):
        destination = root / file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workspace / file, destination)
    (root / ".gitignore").write_text("outputs/\n__pycache__/\n")
    source = tmp_path / "input"
    source.mkdir()
    config = source / "config.ini"
    config.write_text("[Settings]\nFrameRate = 200\n")
    for cell in range(1, 8):
        rows = _observations([np.nan, 1, 2, 3] if cell < 7 else [np.nan])
        rows.to_csv(source / f"No.{cell:02d}_time_series.csv", index=False)
    output = root / "outputs" / "comparison"

    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Test",
        ],
        check=True,
        capture_output=True,
    )
    cmd = [
        sys.executable,
        str(root / script),
        "--input-dir",
        str(source),
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    dirty = root / "untracked.txt"
    dirty.touch()
    failed = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "未コミット変更" in failed.stderr
    assert not (root / "outputs").exists()
    dirty.unlink()

    completed = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert len(list((output / "tables").glob("*.csv"))) == 7
    assert len(list((output / "figures").glob("*.png"))) == 7
    with Image.open(output / "figures" / "No.07.png") as figure:
        figure.verify()
    intervals = pd.read_csv(output / "fft_intervals.csv")
    assert intervals["sample_count"].tolist() == [3, 3, 3, 3, 3, 3, 0]
    notes = pd.read_csv(output / "qualitative_notes.csv")
    assert notes["status"].tolist() == ["pending_review"] * 6 + ["analysis_unavailable"]
    assert len(pd.read_csv(output / "quartile_contrasts.csv")) == 28
    saved = pd.read_csv(output / "tables" / "No.01_time_series.csv")
    assert saved[FRAME].tolist() == [1, 2, 3, 4]
    assert saved[OMEGA].tolist() == [-3] * 4
    assert saved[FLUCTUATION].iloc[1:].tolist() == [1, 2, 3]
    assert saved[HIGH_REMOVED].isna().tolist() == [True, False, False, False]
    manifest = json.loads(next((root / "outputs" / "_runs").glob("*/*/manifest.json")).read_text())
    assert manifest["status"] == "complete"
    assert len(manifest["inputs"]["files"]) == 8

    failed = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "--output already exists" in failed.stderr
