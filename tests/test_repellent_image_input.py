"""Synthetic images exercise settings, cache isolation and canonical analysis."""

import importlib.util
import json
import runpy
import sys
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from utils.functions import repellent_input as inputs
from utils.functions.repellent_response import detect_rise_index
from utils.functions.repellent_workflow import recalculate_manifest
from utils.run_context import input_inventory
from utils.run_inputs import (
    default_image_settings,
    manifest_inputs,
    repellent_inputs,
    resolve_image_settings,
    tiff_inputs,
)


def recording(tmp_path, *, frames=80, gap=False, frame_period=0.005, missing_time=True):
    root = tmp_path / "data/day/tiff_data/recording"
    root.mkdir(parents=True)
    first = datetime(2026, 1, 1)
    for index in range(frames):
        frame = index + int(gap and index >= 40)
        plane = np.full((64, 64), 500, np.uint16)
        angle = 2 * np.pi * 12 * index / 200
        if index != 25:
            cv2.circle(plane, (32 + round(5 * np.cos(angle)), 32 - round(5 * np.sin(angle))), 3, 10000, -1)
        stamp = (first + timedelta(seconds=frame * frame_period)).strftime("%m/%d/%Y %H:%M:%S.%f")
        if missing_time and index == 30:
            stamp = "unavailable"
        Image.fromarray(plane).save(
            root / f"recording_{frame:05}.tif",
            tiffinfo={306: stamp, 40092: f"a\tb\tINTERNAL FRAME INTERVAL\t{frame_period}".encode("utf-16le")},
        )
    return root


def settings_file(tmp_path, **kwargs):
    recording(tmp_path, **kwargs)
    settings = inputs.draft_settings("day", "tiff", tmp_path / "data", px2um=[0.2, 0.2])
    settings["order_confirmed"] = True
    settings["samples"][0].update(
        sample_no=7,
        target_confirmed=True,
        threshold=2000,
        roi=[15, 15, 34, 34],
        seeds={"1": [37, 32], "32": [35, 36], "42": [28, 29]},
    )
    # Seeds after missing timestamps and frame gaps are explicitly specified.
    paths = sorted((tmp_path / "data/day/tiff_data/recording").glob("*.tif"))
    for no in list(settings["samples"][0]["seeds"]):
        matching = [p for p in paths if int(p.stem.rsplit("_", 1)[1]) + 1 == int(no)]
        if matching:
            with Image.open(matching[0]) as image:
                mask = np.asarray(image) > 2000
                y, x = np.nonzero(mask)
                settings["samples"][0]["seeds"][no] = [float(x.mean()), float(y.mean())]
        else:
            del settings["samples"][0]["seeds"][no]
    path = tmp_path / "settings.json"
    inputs._write(path, settings)
    return path, settings


def prepare(path, **kwargs):
    return inputs.prepare_measurements(path, path.parent / "outputs", source="tiff", day="day", **kwargs)


def test_draft_never_borrows_avi_calibration_or_selects_an_unconfirmed_target(tmp_path):
    recording(tmp_path)
    config = tmp_path / "data/day/config.ini"
    config.write_text(
        "[Settings]\npx2um_x=0.02\npx2um_y=0.02\n[Tiff_info]\ntiff_data=recording\n"
        "[RepellentResponse]\nanalysis_frame_ranges=5-60\n"
    )
    with pytest.raises(ValueError, match="calibration"):
        inputs.draft_settings("day", "tiff", tmp_path / "data")
    spec = inputs.draft_settings("day", "tiff", tmp_path / "data", px2um=[0.2, 0.2])
    assert spec["order_confirmed"] and spec["samples"][0]["analysis_frame_range"] == [5, 60]
    assert spec["samples"][0]["px2um_x"] == 0.2 and spec["samples"][0]["threshold"] is None
    path = tmp_path / "settings.json"
    inputs._write(path, spec)
    with pytest.raises(ValueError, match="confirm target"):
        prepare(path)
    assert not (tmp_path / "outputs").exists()


def test_tiff_bridge_keeps_original_frames_missing_time_reason_and_reacquisition(tmp_path):
    path, _ = settings_file(tmp_path, gap=True)
    manifest = prepare(path)
    entry = json.loads(manifest.read_text())["samples"][0]
    raw = pd.read_csv(entry["centroids"])
    assert len(raw) == 80 and 41 not in raw.source_frame_1based.to_list()
    assert raw[["x_um", "y_um"]].iloc[25].isna().all()
    assert raw[["time_sec", "x_um", "y_um"]].iloc[30].isna().all()
    assert raw.reason.iloc[30] == "invalid_time"
    np.testing.assert_allclose(raw.x_um, raw.x_px * 0.2, equal_nan=True)
    bundle, features = recalculate_manifest(manifest)
    observed = bundle["observations"]
    assert observed.sample_no.eq(7).all() and observed.source_id.eq("recording").all()
    np.testing.assert_array_equal(observed.source_frame_1based, raw.source_frame_1based)
    np.testing.assert_allclose(observed.time_sec, raw.time_sec, equal_nan=True)
    assert observed.angular_velocity_rad_s.iloc[[25, 26, 27, 30, 31, 40]].isna().all()
    assert bundle["fluctuation"] is None and bundle["candidates"] is None and features is None
    assert bundle["settings"]["image_input"]["background_policy"] == "external_only"
    assert not list((tmp_path / "outputs").rglob("sample7"))


def test_missing_first_tiff_time_keeps_first_observation_and_mean_row(tmp_path):
    path, settings = settings_file(tmp_path, frames=24)
    sample = settings["samples"][0]
    first = Path(sample["tiff_directory"]) / "recording_00000.tif"
    with Image.open(first) as image:
        plane, tags = np.array(image), dict(image.tag_v2)
    del tags[306]
    Image.fromarray(plane).save(first, tiffinfo=tags)
    mean = tmp_path / "mean.csv"
    pd.DataFrame({"[inch]": np.arange(24), "Mean": np.arange(24) + 10}).to_csv(mean, index=False)
    sample.update(seeds={"2": [37, 30]}, background=dict(csv=str(mean), format="imagej_mean"))
    inputs._write(path, settings)

    manifest = prepare(path)
    entry = json.loads(manifest.read_text())["samples"][0]
    assert Path(entry["acquisition_tiff"]).name == "recording_00001.tif"
    raw = pd.read_csv(entry["centroids"])
    assert raw.source_frame_1based.to_list() == list(range(1, 25))
    assert raw.loc[0, ["time_sec", "x_um", "y_um"]].isna().all()
    assert raw.loc[0, "reason"] == "invalid_time"
    assert raw.loc[1, "time_sec"] == 0 and np.isfinite(raw.loc[1, "x_um"])
    bundle, _ = recalculate_manifest(manifest)
    observed = bundle["observations"]
    np.testing.assert_array_equal(observed.source_frame_1based, raw.source_frame_1based)
    np.testing.assert_allclose(observed.time_sec, raw.time_sec, equal_nan=True)
    assert observed.loc[:1, "angular_velocity_rad_s"].isna().all()
    assert observed.background_intensity.to_list() == list(range(10, 34))


@pytest.mark.parametrize("input_key", ["centroids", "background"])
def test_recalculate_rejects_changed_generated_csv(tmp_path, input_key):
    path, settings = settings_file(tmp_path, frames=24)
    mean = tmp_path / "mean.csv"
    pd.DataFrame({"[inch]": np.arange(24), "Mean": np.arange(24) + 10}).to_csv(mean, index=False)
    settings["samples"][0]["background"] = dict(csv=str(mean), format="imagej_mean")
    inputs._write(path, settings)
    manifest = prepare(path)
    entry = json.loads(manifest.read_text())["samples"][0]

    csv = Path(entry[input_key])
    table = pd.read_csv(csv)
    if input_key == "centroids":
        table.loc[0, ["x_px", "x_um"]] = [35.0, 7.0]
    else:
        table.loc[0, "background_intensity"] = 999
    table.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="CSV changed; regenerate"):
        recalculate_manifest(manifest)


def test_cache_reuse_setting_changes_input_changes_and_tampering_are_distinct(tmp_path, monkeypatch):
    path, settings = settings_file(tmp_path)
    first = prepare(path)
    csv = Path(json.loads(first.read_text())["samples"][0]["centroids"])
    before = csv.read_bytes(), csv.stat().st_mtime_ns
    original = inputs._extract
    monkeypatch.setattr(inputs, "_extract", lambda *args: pytest.fail("unchanged measurement should reuse cache"))
    assert prepare(path) == first
    assert before == (csv.read_bytes(), csv.stat().st_mtime_ns)
    monkeypatch.setattr(inputs, "_extract", original)
    settings["samples"][0]["threshold"] = 2500
    inputs._write(path, settings)
    changed = prepare(path)
    assert changed != first and csv.read_bytes() == before[0]
    with pytest.raises(ValueError, match="regenerate"):
        recalculate_manifest(first)
    other_csv = Path(json.loads(changed.read_text())["samples"][0]["centroids"])
    other_csv.write_text("corrupt")
    prepare(path)
    assert len(pd.read_csv(other_csv)) == 80
    metadata = other_csv.with_suffix(".json")
    altered = json.loads(metadata.read_text())
    altered["method"] = "incorrect outer method label"
    inputs._write(metadata, altered)
    prepare(path)
    assert json.loads(metadata.read_text())["method"] == inputs.TIFF_METHOD
    image = next((tmp_path / "data").rglob("*.tif"))
    with Image.open(image) as im:
        plane, tags = np.array(im), dict(im.tag_v2)
    plane[0, 0] += 1
    Image.fromarray(plane).save(image, tiffinfo=tags)
    assert prepare(path) != changed


def test_source_scope_external_background_and_original_numbers(tmp_path, monkeypatch):
    path, settings = settings_file(tmp_path)
    settings["samples"][0]["analysis_frame_range"] = [11, 60]
    inputs._write(path, settings)
    manifest = prepare(path, numbers=[7])
    raw = pd.read_csv(json.loads(manifest.read_text())["samples"][0]["centroids"], float_precision="round_trip")
    assert [raw.source_frame_1based.iloc[0], raw.source_frame_1based.iloc[-1]] == [11, 60]
    bg = raw[["source_frame_1based", "time_sec"]].copy()
    bg["background_intensity"] = np.arange(len(bg), dtype=float)
    bg.to_csv(tmp_path / "background.csv", index=False, float_format="%.17g")
    settings["samples"][0]["background"] = dict(csv="background.csv", rise_source_frame=45)
    inputs._write(path, settings)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            inputs, "_extract", lambda *args: pytest.fail("background changes must reuse image measurements")
        )
        bundle, _ = recalculate_manifest(prepare(path))
    assert bundle["settings"]["rise_source_frames"] == {"7": 45}
    assert "background_intensity" in bundle["observations"]
    bg.loc[1, "source_frame_1based"] = 13
    bg.to_csv(tmp_path / "background.csv", index=False, float_format="%.17g")
    with pytest.raises(ValueError, match="frames and timestamps"):
        prepare(path)
    settings["samples"][0]["background"] = None
    inputs._write(path, settings)
    full = json.loads(prepare(path, all_frames=True).read_text())
    assert len(pd.read_csv(full["samples"][0]["centroids"])) == 80


def test_calibrated_ccw_images_produce_finite_positive_standard_velocity(tmp_path):
    path, _ = settings_file(tmp_path, frames=240)
    bundle, _ = recalculate_manifest(prepare(path))
    observed = bundle["observations"]
    omega = observed.angular_velocity_rad_s.to_numpy()
    assert np.isfinite(omega).sum() > 150
    assert np.nanmedian(omega) == pytest.approx(2 * np.pi * 12, rel=0.1)
    assert np.isnan(observed.angular_velocity_rad_s.iloc[41])  # crossing an explicit re-selection is unavailable
    assert np.isfinite(observed.angular_velocity_rad_s.iloc[42])  # the next edge belongs entirely to the new track
    assert np.nanmedian(observed.center_x_um) == pytest.approx(6.4, abs=0.2)
    assert np.nanmedian(observed.center_y_um) == pytest.approx(6.4, abs=0.2)


def test_settings_order_source_day_and_sample_selection_must_be_explicit(tmp_path):
    path, settings = settings_file(tmp_path)
    settings["order_confirmed"] = False
    inputs._write(path, settings)
    with pytest.raises(ValueError, match="order"):
        prepare(path)
    with pytest.raises(ValueError, match="source"):
        inputs.prepare_measurements(path, tmp_path / "out", source="avi", day="day")
    with pytest.raises(ValueError, match="day"):
        inputs.prepare_measurements(path, tmp_path / "out", source="tiff", day="other")
    for selection in ([1], [7, 7], []):
        with pytest.raises(ValueError, match="selection"):
            inputs.selected_samples(settings, selection)


def test_interactive_choices_are_saved_and_a_cancel_preserves_old_settings(tmp_path, monkeypatch):
    path, settings = settings_file(tmp_path, gap=True)
    calls = []

    def pick(image):
        calls.append(True)
        y, x = np.nonzero(image > 2000)
        return [float(x.mean()), float(y.mean())]

    monkeypatch.setattr(inputs.io, "pick_target", pick)
    monkeypatch.setattr(inputs, "choose_threshold", lambda image, seed, initial: 2100.0)
    monkeypatch.setattr(inputs.io, "confirm_roi", lambda image, roi: inputs.ROI(15, 15, 34, 34))
    result = inputs.configure_settings(path)
    sample = result["samples"][0]
    assert sample["target_confirmed"] and sample["threshold"] == 2100
    assert set(sample["seeds"]) == {"1", "32", "42"} and len(calls) == 3
    saved = path.read_bytes()
    monkeypatch.setattr(inputs.io, "pick_target", lambda image: (_ for _ in ()).throw(ValueError("cancelled")))
    with pytest.raises(ValueError, match="cancelled"):
        inputs.configure_settings(path)
    assert path.read_bytes() == saved


@pytest.mark.parametrize("all_missing", [False, True], ids=["leading-missing", "all-missing"])
def test_opencv_configuration_starts_at_first_valid_tiff_time(tmp_path, monkeypatch, all_missing):
    path, settings = settings_file(tmp_path, frames=45, gap=True)
    sample = settings["samples"][0]
    sample.update(roi=None, seeds={}, target_confirmed=False)
    inputs._write(path, settings)
    before = path.read_bytes()
    folder = Path(sample["tiff_directory"])
    planes = sorted(folder.glob("*.tif"))
    for source in planes if all_missing else planes[:2]:
        with Image.open(source) as image:
            pixels, tags = np.array(image), dict(image.tag_v2)
        del tags[306]
        Image.fromarray(pixels).save(source, tiffinfo=tags)

    with Image.open(planes[2]) as image:
        first_timed_plane = np.array(image)
    picked = []

    def pick_target(image):
        assert not all_missing, "the editor must reject missing times before opening a target picker"
        picked.append(image)
        y, x = np.nonzero(image > 2000)
        return [float(x.mean()), float(y.mean())]

    def confirm_roi(image, roi):
        np.testing.assert_array_equal(image, first_timed_plane)
        assert roi is not None, "ROI must be inferred from the contiguous run starting at the first valid time"
        return roi

    monkeypatch.setattr(inputs.io, "pick_target", pick_target)
    monkeypatch.setattr(inputs.io, "confirm_roi", confirm_roi)
    monkeypatch.setattr(inputs, "choose_threshold", lambda image, seed, initial: 2000.0)
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_repellent_input.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--configure", "--opencv", "--settings", str(path)])

    if all_missing:
        with pytest.raises(ValueError, match=r"No\.7: at least one valid TIFF timestamp is required"):
            runpy.run_path(str(script), run_name="__main__")
        assert path.read_bytes() == before
        return

    runpy.run_path(str(script), run_name="__main__")
    assert len(picked) == 3
    np.testing.assert_array_equal(picked[0], first_timed_plane)
    sample = json.loads(path.read_text())["samples"][0]
    assert sample["target_confirmed"] and sample["threshold"] == 2000
    assert set(sample["seeds"]) == {"3", "32", "42"}
    manifest = prepare(path)
    entry = json.loads(manifest.read_text())["samples"][0]
    raw = pd.read_csv(entry["centroids"])
    assert raw.source_frame_1based.to_list() == list(range(1, 41)) + list(range(42, 47))
    assert raw.loc[:1, ["time_sec", "x_um", "y_um"]].isna().all().all()
    assert raw.reason.iloc[:2].to_list() == ["invalid_time", "invalid_time"]
    assert raw.loc[2, "time_sec"] == 0 and np.isfinite(raw.loc[2, "x_um"])


def test_avi_uses_separate_method_and_native_calibration_and_refuses_count_mismatch(tmp_path):
    recording(tmp_path, frames=10)
    avi = tmp_path / "data/day/recording.avi"
    writer = cv2.VideoWriter(str(avi), getattr(cv2, "VideoWriter_fourcc")(*"FFV1"), 200, (64, 64))
    assert writer.isOpened()
    for _ in range(10):
        image = np.zeros((64, 64, 3), np.uint8)
        cv2.circle(image, (32, 32), 5, (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    spec = inputs.draft_settings("day", "avi", tmp_path / "data", px2um=[0.02, 0.02])
    spec["order_confirmed"] = True
    path = tmp_path / "settings.json"
    inputs._write(path, spec)
    manifest = inputs.prepare_measurements(path, tmp_path / "outputs", source="avi", day="day")
    entry = json.loads(manifest.read_text())["samples"][0]
    raw = pd.read_csv(entry["centroids"])
    np.testing.assert_allclose(raw.x_um, raw.x_px * 0.02)
    assert raw.avi_frame_1based.to_list() == list(range(1, 11))
    assert inputs.AVI_METHOD in entry["centroids"] and inputs.TIFF_METHOD not in entry["centroids"]
    next((tmp_path / "data").rglob("*.tif")).unlink()
    with pytest.raises(ValueError, match="counts differ"):
        inputs.prepare_measurements(path, tmp_path / "outputs", source="avi", day="day")


def test_analysis_cli_generates_a_manifest_and_publishes_grouped_outputs(tmp_path, monkeypatch):
    path, _ = settings_file(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts/04_repellent_response_analysis.py"
    spec = importlib.util.spec_from_file_location("image_analysis", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.param, "save_dir_bef", str(tmp_path / "outputs"))
    from utils.functions import repellent_result_export

    exported = []
    monkeypatch.setattr(
        repellent_result_export, "export_results", lambda destination, **bundle: exported.append((destination, bundle))
    )
    options = dict(
        day="day",
        baseline_ratio=0.5,
        sigma_threshold=3,
        min_consecutive=3,
        post_rise_center_mode=2,
        stop_activity_ratio=0.1,
        stop_min_duration_rotations=2,
        output_suffix=None,
        input_settings=str(path),
        input_source="tiff",
    )
    module.main(**options)
    assert exported[0][0] == tmp_path / "outputs/reanalysis_tiff/day/repellent_response"
    assert exported[0][1]["observations"].sample_no.eq(7).all()
    module.main(**dict(options, input_source=None))
    assert exported[-1][0] == exported[0][0]
    with pytest.raises(ValueError, match="mutually exclusive"):
        module.main(**options, measurement_input="other.json")


def test_default_settings_resolution_is_opt_in_and_validates_source_and_day(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_image_settings("day") == (None, None)
    with pytest.raises(ValueError, match="--init"):
        resolve_image_settings("day", source="tiff")
    default = default_image_settings("day")
    inputs._write(default, dict(day="day", source="tiff"))
    assert resolve_image_settings("day") == (str(default.resolve()), "tiff")
    with pytest.raises(ValueError, match="differs"):
        resolve_image_settings("day", source="avi")
    alternate = tmp_path / "alternate.json"
    inputs._write(alternate, dict(day="day", source="avi"))
    assert resolve_image_settings("day", alternate)[1] == "avi"
    inputs._write(default, dict(day="other", source="tiff"))
    with pytest.raises(ValueError, match="requested day"):
        resolve_image_settings("day")


def test_execution_inventory_includes_external_settings_tiffs_background_and_manifest_sources(tmp_path):
    path, settings = settings_file(tmp_path, frames=10)
    settings["samples"][0]["background"] = dict(csv="background.csv")
    (tmp_path / "background.csv").write_text("synthetic background")
    inputs._write(path, settings)
    args = Namespace(input_settings=str(path), input_samples=[7], input_source="tiff", output_suffix=None, day="day")
    saved = input_inventory(repellent_inputs(args))
    files = {item["path"] for item in saved["files"]}
    assert str(path) in files and str(tmp_path / "background.csv") in files
    assert len([name for name in files if name.endswith(".tif")]) == 10
    settings["samples"][0]["background"] = None
    inputs._write(path, settings)
    # The standalone TIFF manifest has different references, but the same path rules as its loader.
    descriptor = tmp_path / "tiff.json"
    frame = next((tmp_path / "data").rglob("*.tif"))
    descriptor.write_text(json.dumps(dict(samples=[dict(frames=[dict(path=str(frame))])])))
    assert set(tiff_inputs(Namespace(manifest=descriptor))) == {descriptor, frame}
    manifest = prepare(path)
    inventory = input_inventory(manifest_inputs(manifest, "measurement"))
    assert str(path) in {item["path"] for item in inventory["files"]}
    assert len([item for item in inventory["files"] if item["path"].endswith(".tif")]) == 10


def mean_csv(tmp_path, count=80, values=None):
    root = tmp_path / "data/day/brightness_data"
    root.mkdir(exist_ok=True)
    path = root / "recording.csv"
    if values is None:
        values = np.r_[np.full(count // 2, 100.0), np.full(count - count // 2, 200.0)]
    pd.DataFrame({"[inch]": np.linspace(0, 256, count), "Mean": values}).to_csv(path, index=False, float_format="%.17g")
    return path


def test_mean_csv_draft_and_attachment_preserve_target_and_require_same_name(tmp_path):
    path, settings = settings_file(tmp_path)
    csv = mean_csv(tmp_path)
    draft = inputs.draft_settings("day", "tiff", tmp_path / "data", px2um=[0.2, 0.2])
    expected = dict(csv=str(csv), format="imagej_mean", rise_detection="auto")
    assert draft["samples"][0]["background"] == expected
    updated = inputs.attach_brightness_settings(path)
    sample = updated["samples"][0]
    assert sample["background"] == expected and sample["seeds"] == settings["samples"][0]["seeds"]
    assert sample["sample_no"] == 7 and updated["order_confirmed"] is True
    saved = path.read_bytes()
    assert inputs.attach_brightness_settings(path) == updated
    csv.rename(csv.with_name("different-recording.csv"))
    with pytest.raises(FileNotFoundError, match="same-name"):
        inputs.attach_brightness_settings(path)
    assert path.read_bytes() == saved


def test_mean_csv_maps_saved_tiff_order_and_real_clocks_before_existing_detection(tmp_path, monkeypatch):
    path, settings = settings_file(tmp_path, gap=True)
    settings["samples"][0]["analysis_frame_range"] = [11, 70]
    inputs._write(path, settings)
    csv = mean_csv(tmp_path)
    initial_manifest = prepare(path)
    initial_csv = json.loads(initial_manifest.read_text())["samples"][0]["centroids"]
    attached = inputs.attach_brightness_settings(path)
    attached["samples"][0]["background"]["rise_method"] = "legacy"
    inputs._write(path, attached)
    options = dict(baseline_ratio=0.4, sigma_threshold=2.5, min_consecutive=4)
    with monkeypatch.context() as scope:
        scope.setattr(inputs, "_extract", lambda *args: pytest.fail("brightness must reuse centroid measurements"))
        manifest = prepare(path, rise_detection=options)
    document = json.loads(manifest.read_text())
    entry = document["samples"][0]
    assert entry["centroids"] == initial_csv
    bg = pd.read_csv(entry["background"], float_precision="round_trip")
    assert len(bg) == 59 and 41 not in bg.source_frame_1based.to_list()
    assert bg.loc[bg.source_frame_1based.eq(31), "time_sec"].isna().all()
    assert bg.time_sec.iloc[-1] == pytest.approx(69 / 200)  # never use the CSV's inch axis
    result = detect_rise_index(
        bg.background_intensity.to_numpy(), baseline_ratio=0.4, sigma_threshold=2.5, min_consecutive=4, method="legacy"
    )
    expected_frame = int(bg.source_frame_1based.iloc[int(result["rise_index"])])
    assert entry["rise_source_frame"] == expected_frame
    summary = document["image_input"]["rise_results"]["7"]
    assert summary["method"] == "auto" and summary["status"] == "detected" and summary["parameters"] == options
    assert str(csv) in document["image_input"]["input_hashes"]
    bundle, _ = recalculate_manifest(manifest)
    assert bundle["settings"]["rise_source_frames"] == {"7": expected_frame}
    np.testing.assert_allclose(bundle["observations"].time_sec, bg.time_sec, equal_nan=True)


def test_mean_csv_count_mismatch_fails_and_manual_boundary_overrides_auto(tmp_path):
    path, settings = settings_file(tmp_path)
    mean_csv(tmp_path)
    attached = inputs.attach_brightness_settings(path)
    attached["samples"][0]["background"]["rise_source_frame"] = 45
    inputs._write(path, attached)
    document = json.loads(prepare(path).read_text())
    assert document["samples"][0]["rise_source_frame"] == 45
    assert document["image_input"]["rise_results"]["7"]["method"] == "manual"
    mean_csv(tmp_path, count=79)
    with pytest.raises(ValueError, match="one row per saved TIFF"):
        prepare(path)


@pytest.mark.parametrize("missing", [False, True])
def test_mean_csv_no_detectable_rise_stays_unavailable(tmp_path, missing):
    path, _ = settings_file(tmp_path)
    mean_csv(tmp_path, values=np.full(80, np.nan if missing else 100.0))
    inputs.attach_brightness_settings(path)
    manifest = prepare(path)
    document = json.loads(manifest.read_text())
    assert document["samples"][0]["rise_source_frame"] is None
    assert document["image_input"]["rise_results"]["7"]["status"] == "not_detected"
    bundle, features = recalculate_manifest(manifest)
    assert bundle["settings"]["rise_source_frames"] == {} and features is None


def test_mean_csv_missing_boundary_timestamp_is_not_fabricated(tmp_path, monkeypatch):
    path, _ = settings_file(tmp_path)
    mean_csv(tmp_path)
    inputs.attach_brightness_settings(path)
    from utils.functions import repellent_response

    monkeypatch.setattr(
        repellent_response,
        "detect_rise_index",
        lambda values, **options: dict(rise_index=30.0, baseline_mean=100.0, baseline_std=0.0, threshold=100.0),
    )
    document = json.loads(prepare(path).read_text())
    assert document["samples"][0]["rise_source_frame"] is None
    assert document["image_input"]["rise_results"]["7"]["status"] == "invalid_boundary_observation"


def test_sustained_default_detection_exports_reason_settings_and_original_boundary(tmp_path, monkeypatch):
    from utils.functions.background_rise import RiseSettings
    from utils.functions.repellent_result_export import export_results

    path, _ = settings_file(tmp_path, frames=100, frame_period=0.5, missing_time=False)
    y = 100 + np.random.default_rng(42079).normal(0, 0.25, 100) + 20 * (np.arange(100) >= 50)
    mean_csv(tmp_path, count=100, values=y)
    inputs.attach_brightness_settings(path)
    initial = prepare(path)
    initial_entry = json.loads(initial.read_text())["samples"][0]
    monkeypatch.setattr(inputs, "_extract", lambda *a: pytest.fail("background must reuse image measurements"))
    document = json.loads(prepare(path).read_text())
    entry = document["samples"][0]
    rise = document["image_input"]["rise_results"]["7"]
    assert rise["detector_method"] == "robust-piecewise-sustained-v1" and rise["status"] == "detected"
    assert rise["parameters"]["persistence_sec"] == RiseSettings().persistence_sec
    assert abs(rise["rise_time_sec"] - 25) <= 0.5 and rise["rise_source_frame"] == 51
    assert entry["centroids"] == initial_entry["centroids"]
    assert set(rise["code_sha256"]) == {"repellent_input.py", "repellent_response.py", "background_rise.py"}
    bundle, features = recalculate_manifest(initial)
    assert bundle["settings"]["rise_source_frames"] == {"7": 51}
    output = tmp_path / "results"
    export_results(output, fft_features=features, **bundle)
    summary = pd.read_csv(output / "01_brightness_change/rise_summary.csv")
    assert summary.rise_reason.iloc[0] == "sustained_rise"
    assert summary.rise_candidate_count.iloc[0] == 1
    assert summary.rise_time_sec.iloc[0] == 25
    # Manual selection still wins, even with malformed unused auto settings.
    settings = json.loads(path.read_text())
    settings["samples"][0]["background"].update(rise_source_frame=45, rise_parameters={"persistence_sec": -1})
    inputs._write(path, settings)
    manual = json.loads(prepare(path).read_text())["image_input"]["rise_results"]["7"]
    assert manual["status"] == "provided" and manual["rise_source_frame"] == 45


def test_default_short_recording_has_reason_and_no_zero_boundary(tmp_path):
    path, _ = settings_file(tmp_path)
    mean_csv(tmp_path)
    inputs.attach_brightness_settings(path)
    document = json.loads(prepare(path).read_text())
    rise = document["image_input"]["rise_results"]["7"]
    assert rise["status"] == "not_detected" and rise["rise_source_frame"] is None
    assert rise["rise_time_sec"] is None and "insufficient_continuous" in rise["reason"]


def test_mean_rise_cannot_use_support_across_tiff_acquisition_gap(tmp_path):
    path, settings = settings_file(tmp_path, frames=40, frame_period=1.0, missing_time=False)
    folder = Path(settings["samples"][0]["tiff_directory"])
    for frame in sorted(folder.glob("*.tif"))[15:]:
        with Image.open(frame) as image:
            plane, tags = np.array(image), dict(image.tag_v2)
        stamp = datetime.strptime(tags[306], "%m/%d/%Y %H:%M:%S.%f") + timedelta(seconds=0.25)
        tags[306] = stamp.strftime("%m/%d/%Y %H:%M:%S.%f")
        Image.fromarray(plane).save(frame, tiffinfo=tags)
    time = np.arange(40, dtype=float)
    time[15:] += 0.25
    values = 100 + 20 * (time >= 15) + 0.02 * np.sin(2.3 * time)
    mean_csv(tmp_path, count=len(time), values=values)
    inputs.attach_brightness_settings(path)

    # The empirical clock alone sees a typical one-second interval here.
    assert detect_rise_index(values, times=time)["status"] == "detected"
    document = json.loads(prepare(path).read_text())
    entry = document["samples"][0]
    raw = pd.read_csv(entry["centroids"])
    assert raw.segment_id.to_list() == [0] * 15 + [1] * 25
    np.testing.assert_allclose(raw.time_sec, time)
    assert entry["rise_source_frame"] is None
    rise = document["image_input"]["rise_results"]["7"]
    assert rise["status"] == "not_detected" and rise["reason"] == "gap_or_missing_observations"
