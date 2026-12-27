"""Tests of the folders of the runs"""

from datetime import datetime

import pytest

from training.run_folder import RunFolder

START = datetime(2026, 12, 27, 9, 5, 3)

def add_run(runs_folder, name, finished=True):
    """Create the folder of a run, with or without results"""
    (runs_folder / name).mkdir()
    if finished:
        (runs_folder / name / "results.txt").touch()

def test_folder_is_named_after_the_start(tmp_path):
    run = RunFolder.create(tmp_path / "runs", START)
    assert run.path == tmp_path / "runs/2026_12_27_090503"
    assert run.path.is_dir()
    assert {run.results.parent, run.checkpoints.parent, run.figure.parent} == {run.path}

def test_existing_run_is_not_reused(tmp_path):
    RunFolder.create(tmp_path, START)
    with pytest.raises(FileExistsError):
        RunFolder.create(tmp_path, START)

def test_latest_is_the_most_recent_finished_run(tmp_path):
    add_run(tmp_path, "2026_12_27_235959")
    add_run(tmp_path, "2027_01_01_000000")
    add_run(tmp_path, "2027_01_02_000000", finished=False)
    add_run(tmp_path, "zzz_not_a_run")
    assert RunFolder.latest(tmp_path).path.name == "2027_01_01_000000"

def test_latest_without_finished_runs(tmp_path):
    add_run(tmp_path, "2027_01_02_000000", finished=False)
    with pytest.raises(FileNotFoundError):
        RunFolder.latest(tmp_path)
