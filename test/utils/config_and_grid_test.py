"""Tests of the configuration reader and of the grid printer"""

from utils.import_params_json import load_config
from utils.visualize_game import print_grid, save_grid_to_file

def test_load_config_selects_categories(write_params):
    path = write_params({"a": {"x": 1}, "b": {"y": 2}})
    assert load_config(path) == {"a": {"x": 1}, "b": {"y": 2}}
    assert load_config(path, ["a", "missing"]) == {"a": {"x": 1}}

def test_print_grid(capsys):
    print_grid([[2, 0], [4, 8]])
    assert "2\t0\n4\t8" in capsys.readouterr().out

def test_save_grid_appends(tmp_path):
    path = tmp_path / "grid.txt"
    save_grid_to_file([[2, 0]], path)
    save_grid_to_file([[4, 8]], path)
    text = path.read_text(encoding="utf-8")
    assert text.index("2 0") < text.index("4 8")
