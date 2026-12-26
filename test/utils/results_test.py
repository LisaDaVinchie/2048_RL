"""Tests of writing and reading the results files"""

import math

from training.results_writer import write_results
from utils.read_results import find_latest_file, read_data
from utils.training_history import TrainingHistory

from ..conftest import REPO_ROOT

def test_written_results_are_read_back(tmp_path):
    history = TrainingHistory([10, 20], [64, 128], [1, 2], [30, 40], [0.9, 0.8], [1.5, 2.5])
    path = tmp_path / "results_0.txt"
    write_results(path, history, {"agent": {"gamma": 0.99}}, elapsed_time=1.0)
    assert read_data(path) == history
    assert '"gamma": 0.99' in path.read_text(encoding="utf-8")

def test_missing_losses_are_nan(tmp_path):
    path = tmp_path / "results_0.txt"
    path.write_text("Loss:\nNone\tnan\t2.0\n", encoding="utf-8")
    loss = read_data(path).loss
    assert math.isnan(loss[0]) and math.isnan(loss[1]) and loss[2] == 2.0

def test_reads_the_published_results():
    history = read_data(REPO_ROOT / "data/results_171.txt")
    assert all(len(values) == 1000 for values in vars(history).values())

def test_find_latest_file_compares_numbers(tmp_path):
    for name in ("results_2.txt", "results_10.txt", "results_x.txt", "results_11.csv"):
        (tmp_path / name).touch()
    assert find_latest_file(tmp_path / "results") == (tmp_path / "results_10.txt", 10)

def test_find_latest_file_without_files(tmp_path):
    assert find_latest_file(tmp_path / "results") == (None, -1)
