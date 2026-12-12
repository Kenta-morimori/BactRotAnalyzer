"""Compare frequency-band removal in the saved SJW46 23°C fluctuation tables."""

import argparse
import csv
import sys
from configparser import ConfigParser
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.functions.fluctuation_frequency_comparison import (
    CENTERED,
    HIGH_CUTOFF_HZ,
    HIGH_REMOVED,
    INPUT_COLUMNS,
    INTERVAL_TOLERANCE,
    LOW_CUTOFF_HZ,
    LOW_REMOVED,
    OMEGA,
    TIME,
    FrequencyComparison,
    compare_fluctuation,
)
from utils.run_context import analysis_run

CELL_IDS = tuple(f"No.{number:02d}" for number in range(1, 8))


def _plot_observations(ax: Axes, time: np.ndarray, values: np.ndarray, edges: np.ndarray, color: str) -> None:
    valid = np.isfinite(time) & np.isfinite(values)
    links = edges & valid[:-1] & valid[1:]
    gaps = np.flatnonzero(~edges) + 1
    ax.plot(
        np.insert(np.where(valid, time, np.nan), gaps, np.nan),
        np.insert(np.where(valid, values, np.nan), gaps, np.nan),
        color=color,
    )
    if valid.any():
        isolated = valid & ~np.r_[False, links] & ~np.r_[links, False]
        ax.plot(time[isolated], values[isolated], linestyle="none", marker=".", color=color)


def _write_figure(path: Path, cell: str, result: FrequencyComparison) -> None:
    figure = Figure(figsize=(12, 11), layout="constrained")
    axes = figure.subplots(nrows=5)
    time = result.rows[TIME].to_numpy(float)
    panels = (
        (0, OMEGA, "1  Angular velocity [rad/s]\nCCW positive", "#455a64"),
        (1, CENTERED, "2  Fluctuation\nSegment mean removed", "#243f78"),
        (3, HIGH_REMOVED, "4  High frequencies removed\n< 80 Hz", "#00745e"),
        (4, LOW_REMOVED, "5  Low frequencies removed\n≥ 1 Hz", "#9a4c12"),
    )
    for index, column, label, color in panels:
        ax = axes[index]
        if index != 0:
            ax.sharex(axes[0])
        if index in (3, 4):
            ax.sharey(axes[1])
        _plot_observations(ax, time, result.rows[column].to_numpy(float), result.edges, color)
        ax.set_ylabel(label)
        if index != 4:
            ax.tick_params(labelbottom=False)
        if result.frequencies.size:
            ax.axvspan(
                time[result.segment.start],
                time[result.segment.stop - 1],
                color="#7e9baf",
                alpha=0.15,
                label="FFT interval",
            )
    if result.frequencies.size:
        axes[0].legend(loc="upper right")
    axes[4].set_xlabel("Original time [s]")

    fft_axis = axes[2]
    fft_axis.set(xlabel="Frequency [Hz]", ylabel="3  FFT amplitude")
    fft_axis.plot(result.frequencies, result.amplitudes, color="#243f78")
    for cutoff in (LOW_CUTOFF_HZ, HIGH_CUTOFF_HZ):
        fft_axis.axvline(cutoff, color="#666666", linestyle="--", linewidth=0.8, label=f"{cutoff:g} Hz")
    fft_axis.set_xlim(0, max(HIGH_CUTOFF_HZ * 1.05, result.metadata["frame_rate_hz"] / 2))
    fft_axis.legend(loc="upper right")
    if result.metadata["reason"]:
        fft_axis.text(
            0.5,
            0.55,
            f"FFT unavailable: {result.metadata['reason'].replace('_', ' ')}",
            transform=fft_axis.transAxes,
            ha="center",
        )
    figure.suptitle(f"SJW46 23°C — {cell}")
    figure.savefig(path, dpi=150)


def _write_tables_and_figures(output: Path, comparisons: list[tuple[str, FrequencyComparison]]) -> None:
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir()
    tables.mkdir()
    intervals = []
    groups: list[dict] = []
    for cell, result in comparisons:
        result.rows.to_csv(tables / f"{cell}_time_series.csv", index=False)
        _write_figure(figures / f"{cell}.png", cell, result)
        intervals.append({"cell": cell, **result.metadata})
        groups.extend({"cell": cell, **group} for group in result.groups)
    pd.DataFrame(intervals).to_csv(output / "fft_intervals.csv", index=False)
    pd.DataFrame(groups).to_csv(output / "quartile_contrasts.csv", index=False)

    with (output / "qualitative_notes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cell",
                "start_time_sec",
                "end_time_sec",
                "original_feature",
                "high_removed",
                "low_removed",
                "status",
                "note",
            ]
        )
        for cell, result in comparisons:
            reason = result.metadata["reason"]
            writer.writerow([cell, "", "", "", "", "", "analysis_unavailable" if reason else "pending_review", reason])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, required=True, help="Directory containing the seven saved time-series CSVs"
    )
    parser.add_argument("--config", type=Path, required=True, help="config.ini containing [Settings] FrameRate")
    parser.add_argument(
        "--output", type=Path, required=True, help="New private directory under this worktree's outputs/"
    )
    args = parser.parse_args(argv)
    input_dir = args.input_dir.resolve()
    config_path = args.config.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs") or output == ROOT / "outputs":
        parser.error("--output must be a new private subdirectory of outputs/")
    if output.is_relative_to(ROOT / "outputs" / "test_data") or output.is_relative_to(input_dir):
        parser.error("--output must be separate from inputs and outputs/test_data")
    if output.exists():
        parser.error("--output already exists; choose a new directory")
    input_tables = [input_dir / f"{cell}_time_series.csv" for cell in CELL_IDS]

    with analysis_run(
        repository=ROOT,
        parameters={
            "input_dir": input_dir,
            "config": config_path,
            "output": output,
            "cells": CELL_IDS,
            "interval_tolerance": INTERVAL_TOLERANCE,
            "low_cutoff_hz": LOW_CUTOFF_HZ,
            "high_cutoff_hz": HIGH_CUTOFF_HZ,
        },
        inputs=[config_path, *input_tables],
        outputs=[output],
    ):
        config = ConfigParser()
        with config_path.open(encoding="utf-8") as stream:
            config.read_file(stream)
        frame_rate = config.getfloat("Settings", "FrameRate")
        comparisons = []
        for cell, path in zip(CELL_IDS, input_tables):
            observations = pd.read_csv(path, usecols=list(INPUT_COLUMNS), float_precision="round_trip")
            comparisons.append((cell, compare_fluctuation(observations, frame_rate)))
        matplotlib.use("Agg")
        output.mkdir(parents=True, exist_ok=False)
        try:
            with TemporaryDirectory(prefix=".frequency-comparison-", dir=output.parent) as temporary:
                staged = Path(temporary) / "results"
                staged.mkdir()
                _write_tables_and_figures(staged, comparisons)
                staged.replace(output)
        except BaseException:
            with suppress(OSError):
                output.rmdir()
            raise
        print(f"Saved {len(comparisons)} cell comparisons to {output}")


if __name__ == "__main__":
    main()
