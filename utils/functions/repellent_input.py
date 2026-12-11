"""Explicit image inputs for the source-aligned repellent measurement workflow.

Local settings describe user choices; immutable CSV/JSON cache pairs describe
measurements. User-provided Mean CSVs feed the existing background-rise detector.
"""

import configparser
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from utils.functions import tiff_roi_io as io
from utils.functions.get_centroid_coordinate import contours
from utils.functions.repellent_workflow import acquisition_policy
from utils.functions.tiff_roi import ROI, Tracker, nominal_max_dt
from utils.run_inputs import approved_image_numbers

TIFF_METHOD = "tiff-seeded-fixed-roi-area-centroid-v1"
AVI_METHOD = "avi-largest-contour-area-centroid-threshold-120-v3"
TIFF_INITIAL_THRESHOLD = 2000


def initial_threshold(sample):
    """Reuse a saved choice; only an unset threshold gets the report's candidate."""
    value = sample.get("threshold")
    return TIFF_INITIAL_THRESHOLD if value is None else value


def missing_tiff_setup(sample):
    """Describe the same saved choices required before image extraction."""
    return [
        label
        for missing, label in (
            (sample.get("target_confirmed") is not True, "確認済みとして保存"),
            (sample.get("threshold") is None, "閾値"),
            (sample.get("roi") is None, "固定ROI"),
            (not sample.get("seeds"), "対象点"),
        )
        if missing
    ]


def invalidate_review(settings, sample):
    """Legacy editing cannot silently retain approval of an older movie."""
    review = settings.get("review")
    if review is not None:
        sample["target_confirmed"] = False
        review["accepted_samples"] = [n for n in review["accepted_samples"] if n != sample["sample_no"]]
        review["held_samples"] = [
            s["sample_no"] for s in settings["samples"] if s["sample_no"] not in review["accepted_samples"]
        ]


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _resolve(settings_path, value):
    return (Path(settings_path).resolve().parent / value).resolve()


def draft_settings(day, source, data_root, *, px2um=None):
    """List recordings without selecting a target or reading whole recordings."""
    if source not in {"tiff", "avi"}:
        raise ValueError("source must be tiff or avi")
    day_path = Path(day)
    if day_path.is_absolute() or ".." in day_path.parts or day_path.parts[:1] == ("outputs",):
        raise ValueError("day must be a data identifier, without outputs/ or parent traversal")
    root = Path(data_root).resolve() / day
    directories = {p.name: p for p in (root / "tiff_data").iterdir() if p.is_dir()}
    config = configparser.ConfigParser()
    config.read(root / "config.ini")
    ordered = config.get("Tiff_info", "tiff_data", fallback="")
    names = [name.strip() for name in ordered.split(",")] if ordered else sorted(directories)
    if not names or len(set(names)) != len(names) or set(names) != set(directories):
        raise ValueError("explicit TIFF order must identify every recording exactly once")
    if px2um is None and source == "avi":
        px2um = [config.getfloat("Settings", "px2um_x"), config.getfloat("Settings", "px2um_y")]
    if px2um is None or len(px2um) != 2 or not np.isfinite(px2um).all() or min(px2um) <= 0:
        raise ValueError("explicit positive source-pixel calibration required; AVI calibration is not TIFF calibration")
    ranges = config.get("RepellentResponse", "analysis_frame_ranges", fallback="")
    scopes = [item.strip() for item in ranges.split(",")] if ranges else ["auto"] * len(names)
    if len(scopes) != len(names):
        raise ValueError("configured frame ranges and recording count differ")
    samples = []
    for number, (name, scope) in enumerate(zip(names, scopes), 1):
        frame_range = None if scope.lower() in {"auto", "none", "nan", ""} else [int(v) for v in scope.split("-")]
        sample = dict(
            sample_no=number,
            input_id=name,
            tiff_directory=str(directories[name]),
            px2um_x=float(px2um[0]),
            px2um_y=float(px2um[1]),
            analysis_frame_range=frame_range,
            background=None,
        )
        if source == "tiff":
            sample.update(threshold=None, roi=None, seeds={}, target_confirmed=False)
        else:
            avi = root / (name + ".avi")
            if not avi.is_file():
                raise ValueError(f"missing AVI corresponding to recording: {name}")
            sample["avi"] = str(avi)
        brightness = root / "brightness_data" / (name + ".csv")
        if brightness.is_file():
            sample["background"] = dict(csv=str(brightness), format="imagej_mean", rise_detection="auto")
        samples.append(sample)
    return dict(
        version=1,
        day=day,
        source=source,
        order_confirmed=bool(ordered),
        order_origin="config.ini" if ordered else "directory names; awaiting user confirmation",
        background_policy="external_only",
        samples=samples,
    )


def selected_samples(settings, numbers=None):
    samples = settings["samples"]
    ids = [s["sample_no"] for s in samples]
    if not ids or any(type(n) is not int or n < 1 for n in ids) or len(set(ids)) != len(ids):
        raise ValueError("unique positive original sample numbers required")
    inputs = [s["input_id"] for s in samples]
    if len(set(inputs)) != len(inputs):
        raise ValueError("unique recording identifiers required")
    if numbers is not None and (not numbers or len(set(numbers)) != len(numbers) or not set(numbers) <= set(ids)):
        raise ValueError("sample selection must identify existing original numbers without duplicates")
    return [s for s in samples if numbers is None or s["sample_no"] in numbers]


def _load(path, source=None, day=None):
    settings = json.loads(Path(path).read_text())
    if settings.get("version") != 1 or settings.get("source") not in {"tiff", "avi"}:
        raise ValueError("unsupported image input settings")
    if source is not None and source != settings["source"]:
        raise ValueError("CLI source differs from settings source")
    if day is not None and day != settings["day"]:
        raise ValueError("CLI day differs from settings day")
    if settings.get("background_policy") != "external_only":
        raise ValueError("background must be externally supplied")
    return settings


def attach_brightness_settings(path, *, numbers=None, brightness_root=None):
    """Register same-name Mean CSVs without changing target or recording choices."""
    settings = _load(path)
    for sample in selected_samples(settings, numbers):
        root = (
            Path(brightness_root).resolve()
            if brightness_root is not None
            else _resolve(path, sample["tiff_directory"]).parent.parent / "brightness_data"
        )
        csv = root / (sample["input_id"] + ".csv")
        if not csv.is_file():
            raise FileNotFoundError(f"missing same-name Mean CSV for No.{sample['sample_no']}: {csv}")
        header = pd.read_csv(csv, nrows=0, encoding="utf-8-sig")
        if not {"[inch]", "Mean"}.issubset(header):
            raise ValueError("brightness_data CSV requires [inch] and Mean columns")
        background = dict(csv=str(csv), format="imagej_mean", rise_detection="auto")
        if sample.get("background") not in (None, background):
            raise ValueError("existing background choices differ; edit the JSON explicitly to replace them")
        sample["background"] = background
    _write(path, settings)
    return settings


def choose_threshold(image, seed, initial=TIFF_INITIAL_THRESHOLD):
    """Preview the actual 10x mask and explicitly accept its fixed threshold."""
    from utils.functions.centroid_review import display_limits, gray_display
    from utils.functions.tiff_roi import binary_regions

    window = "Threshold: slider; ENTER accept; ESC cancel"
    maximum = int(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else int(image.max())
    cv2.namedWindow(window)
    getattr(cv2, "createTrackbar")("Threshold", window, max(1, int(initial)), max(1, maximum), lambda value: None)
    original = gray_display(image, display_limits(image))
    try:
        while True:
            threshold = max(1, cv2.getTrackbarPos("Threshold", window))
            mask, _, _ = binary_regions(image, ROI(0, 0, image.shape[1], image.shape[0]), threshold)
            binary = cv2.resize(mask.astype(np.uint8) * 255, (image.shape[1], image.shape[0]))
            canvas = cv2.cvtColor(np.hstack([original, binary]), cv2.COLOR_GRAY2BGR)
            for offset in (0, image.shape[1]):
                cv2.drawMarker(canvas, (int(round(seed[0])) + offset, int(round(seed[1]))), (0, 0, 255))
            cv2.imshow(window, cv2.resize(canvas, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
            key = cv2.waitKey(30) & 255
            if key in (10, 13):
                return float(threshold)
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Threshold confirmation cancelled")
    finally:
        cv2.destroyWindow(window)


def configure_settings(path, *, numbers=None, confirm_order=False):
    """Confirm native-pixel choices; gaps require explicit target reselection."""
    settings = _load(path)
    if settings["order_confirmed"] is not True and not confirm_order:
        raise ValueError("review sample order and pass --confirm-order, or edit the settings explicitly")
    settings["order_confirmed"] = True
    for sample in selected_samples(settings, numbers):
        if settings["source"] == "avi":
            continue
        rows = io.directory_rows(_resolve(path, sample["tiff_directory"]))
        start = next((index for index, row in enumerate(rows) if row["time_sec"] is not None), len(rows))
        setup_rows = rows[start:]
        if not setup_rows:
            raise ValueError(f"No.{sample['sample_no']}: at least one valid TIFF timestamp is required")
        first = setup_rows[0]
        image = io.load_image(first["path"])
        seed = io.pick_target(image)
        threshold = choose_threshold(image, seed, initial_threshold(sample))
        configured = dict(
            sample, frames=setup_rows, seeds={str(first["source_frame_1based"]): seed}, threshold=threshold
        )
        roi, seeds, _, _, _ = io.prepare(configured, interactive=True)
        maximum = nominal_max_dt(rows)
        for previous, row in zip(setup_rows, setup_rows[1:]):
            if row["time_sec"] is not None and io.recording_boundary(previous, row, maximum):
                seeds[str(row["source_frame_1based"])] = io.pick_target(io.load_image(row["path"]))
        for row in setup_rows:
            seed = seeds.get(str(row["source_frame_1based"]))
            if seed is not None:
                result = Tracker(roi, threshold, max_dt=maximum).step(
                    io.load_image(row["path"]), row["source_frame_1based"], row["time_sec"], row["segment_id"], seed
                )
                if result.point is None:
                    raise ValueError(f"target seed is invalid inside the fixed ROI: {result.reason}")
        sample.update(
            threshold=threshold, roi=[roi.x, roi.y, roi.width, roi.height], seeds=seeds, target_confirmed=True
        )
        invalidate_review(settings, sample)
        _write(path, settings)
    _write(path, settings)
    return settings


def _scope(raw, sample, all_frames):
    bounds = None if all_frames else sample.get("analysis_frame_range")
    if bounds is None:
        return raw.copy()
    if (
        len(bounds) != 2
        or any(type(n) is not int or n < 1 for n in bounds)
        or bounds[0] > bounds[1]
        or not set(bounds) <= set(raw.source_frame_1based)
    ):
        raise ValueError("analysis range endpoints must be existing original frames")
    return raw[raw.source_frame_1based.between(*bounds)].copy()


def _observations(sample, rows, source, settings_path):
    """Yield each measurement together with the exact image and tracking result."""
    capture = None
    selection = None
    if source == "tiff":
        io.validate_sample(dict(sample, frames=rows))
        tracker = Tracker(ROI(*sample["roi"]), sample["threshold"], max_dt=nominal_max_dt(rows))
    else:
        capture = cv2.VideoCapture(str(_resolve(settings_path, sample["avi"])))
        if not capture.isOpened():
            capture.release()
            raise ValueError("could not open source AVI")
    try:
        for index, row in enumerate(rows):
            if source == "tiff":
                stamp = np.nan if row["time_sec"] is None else row["time_sec"]
                seed = sample["seeds"].get(str(row["source_frame_1based"]))
                if seed is not None:
                    selection = row["source_frame_1based"]
                plane = io.load_image(row["path"])
                result = tracker.step(
                    plane,
                    row["source_frame_1based"],
                    stamp,
                    row["segment_id"],
                    seed,
                )
                x, y = result.point if result.point is not None else (np.nan, np.nan)
                detected, reason, reacquired = result.point is not None, result.reason, result.reacquired
            else:
                assert capture is not None
                ok, image = capture.read()
                if not ok:
                    raise ValueError("AVI/TIFF observation counts differ; original mapping cannot be assumed")
                x, y, _ = contours(image)
                detected = bool(np.isfinite([x, y]).all() and row["time_sec"] is not None)
                if not detected:
                    x = y = np.nan
                reason, reacquired = ("" if detected else "missing_centroid_or_time"), False
            yield (
                dict(
                    source_frame_1based=row["source_frame_1based"],
                    time_sec=row["time_sec"],
                    source_timestamp=row["source_timestamp"],
                    segment_id=row["segment_id"],
                    x_px=x,
                    y_px=y,
                    x_um=x * sample["px2um_x"],
                    y_um=y * sample["px2um_y"],
                    detected=detected,
                    reason=reason,
                    reacquired=reacquired,
                    target_id=f"{sample['input_id']}@selection-{selection}" if source == "tiff" else sample["input_id"],
                    source_input=row["path"],
                    avi_frame_1based=index + 1 if source == "avi" else None,
                ),
                plane if source == "tiff" else None,
                result if source == "tiff" else None,
            )
        if capture is not None and capture.read()[0]:
            raise ValueError("AVI/TIFF observation counts differ; original mapping cannot be assumed")
    finally:
        if capture is not None:
            capture.release()


def _extract(sample, rows, source, settings_path):
    return pd.DataFrame(record for record, _, _ in _observations(sample, rows, source, settings_path))


def _background_series(background, path, rows, sample, raw, all_frames):
    bg_path = _resolve(path, background["csv"])
    bg = pd.read_csv(bg_path, float_precision="round_trip", encoding="utf-8-sig")
    format_name = background.get("format", "source_aligned")
    if format_name == "imagej_mean":
        if not {"[inch]", "Mean"}.issubset(bg) or len(bg) != len(rows):
            raise ValueError("Mean CSV requires [inch]/Mean columns and exactly one row per saved TIFF")
        # The ImageJ plot axis is not a clock or a source frame. Reuse the
        # established saved-stack row convention and retain its assumption.
        bg = pd.DataFrame(
            dict(
                source_frame_1based=[row["source_frame_1based"] for row in rows],
                time_sec=[row["time_sec"] for row in rows],
                background_intensity=pd.to_numeric(bg.Mean, errors="coerce"),
            )
        )
    elif format_name != "source_aligned":
        raise ValueError("background format must be imagej_mean or source_aligned")
    if not {"source_frame_1based", "time_sec", "background_intensity"}.issubset(bg):
        raise ValueError("source-aligned background requires original frames, timestamps and intensity")
    bg = _scope(bg, sample, all_frames).reset_index(drop=True)
    if not np.array_equal(bg.source_frame_1based, raw.source_frame_1based) or not np.array_equal(
        bg.time_sec.to_numpy(), raw.time_sec.to_numpy(), equal_nan=True
    ):
        raise ValueError("external background must match original frames and timestamps exactly")
    return bg


def _background_rise(background, bg, options, *, segment_ids):
    from utils.functions.repellent_response import detect_rise_index

    manual = background.get("rise_source_frame")
    mode = "manual" if manual is not None else background.get("rise_detection", "none")
    summary = dict(method=mode, status="not_requested", rise_source_frame=None, rise_time_sec=None)
    if mode == "auto":
        from utils.functions.background_rise import json_diagnostics

        effective = dict(options)
        method = effective.pop("method", background.get("rise_method", "sustained"))
        settings = effective.pop("rise_settings", background.get("rise_parameters"))
        result = detect_rise_index(
            bg.background_intensity.to_numpy(float),
            times=bg.time_sec.to_numpy(float),
            source_frames=bg.source_frame_1based.to_numpy(),
            segment_ids=segment_ids,
            method=method,
            rise_settings=settings,
            **effective,
        )
        summary.update(
            status=result.get("status", "not_detected") if not np.isfinite(result["rise_index"]) else "not_detected",
            detector_method=result.get("method", "legacy"),
            reason=result.get("reason", "legacy_no_rise"),
            parameters=result.get("parameters", effective),
            diagnostics=json_diagnostics(result),
            code_sha256={
                name: _hash(Path(__file__).with_name(name))
                for name in ("repellent_input.py", "repellent_response.py", "background_rise.py")
            },
        )
        index = result["rise_index"]
        if np.isfinite(index):
            row = bg.iloc[int(index)]
            if np.isfinite(row.time_sec) and np.isfinite(row.background_intensity):
                summary.update(status="detected", rise_source_frame=int(row.source_frame_1based))
                summary["rise_time_sec"] = float(row.time_sec)
                summary["reason"] = result.get("reason", "legacy_detected")
            else:
                summary["status"] = "invalid_boundary_observation"
    elif mode == "manual":
        if type(manual) is not int or manual not in bg.source_frame_1based.to_numpy():
            raise ValueError("manual rise must identify an existing original frame within the analysis range")
        if not np.isfinite(bg.loc[bg.source_frame_1based.eq(manual), "time_sec"].iloc[0]):
            raise ValueError("manual rise frame requires an available original timestamp")
        summary.update(
            status="provided",
            rise_source_frame=manual,
            rise_time_sec=float(bg.loc[bg.source_frame_1based.eq(manual), "time_sec"].iloc[0]),
            reason="manual_source_frame",
        )
    elif mode != "none":
        raise ValueError("rise_detection must be auto or none; manual rise_source_frame overrides it")
    return summary


def prepare_measurements(
    path, output_root, *, source, day, numbers=None, all_frames=False, force=False, rise_detection=None
):
    """Generate canonical measurements and a manifest, without touching legacy caches."""
    path, output_root = Path(path).resolve(), Path(output_root).resolve()
    from utils.functions.repellent_identity import measurement_cache, measurement_code

    settings = _load(path, source, day)
    if settings.get("order_confirmed") is not True:
        raise ValueError("recording order has not been confirmed")
    samples = selected_samples(settings, approved_image_numbers(settings, numbers))
    for sample in samples:
        if source == "tiff" and missing_tiff_setup(sample):
            raise ValueError(
                f"No.{sample['sample_no']}: confirm target, threshold and fixed ROI first. "
                f"不足: {'・'.join(missing_tiff_setup(sample))}。"
                f"HTMLで対象指定・確認済み保存を行ってください。設定ファイル: {path}"
            )
        if (
            not np.isfinite([sample["px2um_x"], sample["px2um_y"]]).all()
            or min(sample["px2um_x"], sample["px2um_y"]) <= 0
        ):
            raise ValueError("source-pixel calibration must be positive")
    method = TIFF_METHOD if source == "tiff" else AVI_METHOD
    code_paths = [
        Path(__file__),
        Path(io.__file__),
        Path(io.__file__).with_name("tiff_roi.py"),
        Path(io.__file__).with_name("centroid_diagnostics.py"),
        Path(io.__file__).with_name("get_centroid_coordinate.py"),
    ]
    code = measurement_code(code_paths)
    input_hashes = {str(path): _hash(path)}
    entries = []
    rise_results = {}
    background_sources = {}
    rise_options = dict(baseline_ratio=0.5, sigma_threshold=3.0, min_consecutive=3)
    if rise_detection is not None:
        rise_options.update(rise_detection)
    for sample in samples:
        rows = io.directory_rows(_resolve(path, sample["tiff_directory"]))
        acquisition_tiff = next((row["path"] for row in rows if row["time_sec"] is not None), None)
        if acquisition_tiff is None:
            raise ValueError(f"No.{sample['sample_no']}: at least one valid TIFF timestamp is required")
        policy = acquisition_policy(acquisition_tiff)
        paths = [Path(row["path"]) for row in rows]
        if source == "avi":
            paths.append(_resolve(path, sample["avi"]))
        hashes = {str(p): _hash(p) for p in paths}
        input_hashes.update(hashes)
        reviewed = None
        review_path = None
        if settings.get("review") is not None:
            from utils.functions.repellent_review import verify_artifact

            if not sample.get("review_artifact"):
                raise ValueError("承認した確認動画がありません。HTMLで再生成・承認してください")
            review_path = _resolve(path, sample["review_artifact"])
            reviewed = verify_artifact(review_path, sample, verify_images=False, settings_path=path)
            if not reviewed["eligible"] or reviewed["input_hashes"] != hashes:
                raise ValueError("元TIFFが確認動画から変わりました。再生成・承認してください")
            input_hashes[str(review_path)] = _hash(review_path)
            for name, digest in reviewed["artifact_hashes"].items():
                input_hashes[str(review_path.parent / name)] = digest
        provenance = dict(
            source=source,
            method=method,
            sample={name: value for name, value in sample.items() if name != "background"},
            input_hashes=hashes,
            code_sha256=code,
            code_identity="image-scope-ast-v1",
            all_frames=all_frames,
            acquisition_policy=policy,
            runtime_versions={
                name: version(name) for name in ("opencv-python", "numpy", "pandas", "Pillow", "tifffile")
            },
        )
        metadata_fields = dict(
            sample_no=sample["sample_no"],
            frame_count=len(_scope(pd.DataFrame(rows), sample, all_frames)),
            method=method,
            px2um_x=sample["px2um_x"],
            px2um_y=sample["px2um_y"],
            source_id=sample["input_id"],
            provenance=provenance,
        )
        cache, provenance = measurement_cache(output_root, method, provenance, metadata_fields, force=force)
        metadata_fields["provenance"] = provenance
        key = cache.name
        csv, metadata = cache.with_suffix(".csv"), cache.with_suffix(".json")
        reusable = False
        if not force and csv.is_file() and metadata.is_file():
            try:
                saved = json.loads(metadata.read_text())
                reusable = (
                    isinstance(saved, dict)
                    and all(saved.get(name) == value for name, value in metadata_fields.items())
                    and saved.get("csv_sha256") == _hash(csv)
                )
            except (ValueError, OSError):
                reusable = False
        if not reusable:
            extracted = (
                pd.read_csv(review_path.parent / "centroids.csv", float_precision="round_trip")
                if reviewed is not None and review_path is not None and not force
                else _extract(sample, rows, source, path)
            )
            raw = _scope(extracted, sample, all_frames).reset_index(drop=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = csv.with_suffix(".csv.tmp")
            raw.to_csv(temporary, index=False, float_format="%.17g")
            temporary.replace(csv)
            _write(
                metadata,
                dict(metadata_fields, csv_sha256=_hash(csv)),
            )
        raw = pd.read_csv(csv, float_precision="round_trip")
        entry = dict(
            sample_no=sample["sample_no"],
            centroids=str(csv),
            metadata=str(metadata),
            acquisition_tiff=acquisition_tiff,
            identity=(
                "batch reviewed central/manual target within independent continuous runs; unverified physical identity"
                if reviewed is not None
                else (
                    "user selected observed target within continuous runs; unverified physical identity"
                    if source == "tiff"
                    else "AVI ordinal matched to TIFF suffix order by recording name and count; unverified target identity"
                )
            ),
        )
        background = sample.get("background")
        if background is not None:
            bg_path = _resolve(path, background["csv"])
            input_hashes[str(bg_path)] = _hash(bg_path)
            bg = _background_series(background, path, rows, sample, raw, all_frames)
            format_name = background.get("format", "source_aligned")
            background_sources[str(sample["sample_no"])] = dict(
                csv=str(bg_path),
                format=format_name,
                row_mapping=(
                    "same recording name and saved TIFF row order; no independent CSV frame identity"
                    if format_name == "imagej_mean"
                    else "explicit original frames and timestamps"
                ),
            )
            rise = _background_rise(background, bg, rise_options, segment_ids=raw.segment_id.to_numpy())
            rise_results[str(sample["sample_no"])] = rise
            bg_key = hashlib.sha256(
                (key + _hash(bg_path) + background.get("format", "source_aligned")).encode()
            ).hexdigest()
            bg_cache = cache.with_name(bg_key + ".background.csv")
            bg.to_csv(bg_cache, index=False, float_format="%.17g")
            entry.update(
                background=str(bg_cache),
                background_sha256=_hash(bg_cache),
                background_time_column="time_sec",
                background_column="background_intensity",
                rise_source_frame=rise["rise_source_frame"],
            )
        entries.append(entry)
    if any(_hash(name) != value for name, value in input_hashes.items()):
        raise RuntimeError("input changed during image extraction")
    manifest = dict(
        samples=entries,
        image_input=dict(
            source=source,
            method=method,
            input_hashes=input_hashes,
            source_settings=str(path),
            background_policy="external_only",
            rise_results=rise_results,
            background_sources=background_sources,
        ),
    )
    for option in ("details", "samples_per_page", "zoom_ranges"):
        if option in settings:
            manifest[option] = settings[option]
    manifest_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    destination = output_root / "measurement_input" / (source + "-" + manifest_key + ".json")
    _write(destination, manifest)
    return destination
