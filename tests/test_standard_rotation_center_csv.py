"""Regression check for the standard rotation center writer and reader."""

import numpy as np
import pandas as pd

from utils import param
from utils.functions import get_centroid_coordinate, read_csv


def test_center_csv_saves_each_stage_under_the_default_dataset_root(tmp_path, monkeypatch):
    day = "synthetic"
    data_dir = tmp_path / "data" / day
    data_dir.mkdir(parents=True)
    (data_dir / "config.ini").write_text(
        "[Settings]\nflag_use_tiff_log = False\nsample_num = 1\nFrameRate = 200\ntotal_time = 0.01\n"
    )
    root = tmp_path / "outputs"
    monkeypatch.setattr(param, "input_dir_bef", str(tmp_path / "data"))
    monkeypatch.setattr(param, "save_dir_bef", str(root))
    result_dir = root / day

    get_centroid_coordinate.save_center_of_rotation(result_dir, day, [[1.0, 2.0]], [[3.0, 4.0]], flag_bef_correct=True)
    get_centroid_coordinate.save_center_of_rotation(result_dir, day, [[1.0, 2.5]], [[3.0, 4.5]])

    before = result_dir / "center_coordinate/bef_correction/center_coordinate_bef_correct.csv"
    after = result_dir / "center_coordinate/center_coordinate.csv"
    assert set(root.rglob("*.csv")) == {before, after}
    pd.testing.assert_frame_equal(
        pd.read_csv(before),
        pd.DataFrame({"No.1_x": [1.0, 2.0], "No.1_y": [3.0, 4.0]}),
    )
    x, y = read_csv.read_center_coordinates(day)
    np.testing.assert_array_equal(x, [[1.0, 2.5]])
    np.testing.assert_array_equal(y, [[3.0, 4.5]])
