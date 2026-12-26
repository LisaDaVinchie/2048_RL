"""Read the results of the trainings"""

from pathlib import Path

from utils.training_history import SECTIONS, TrainingHistory

def _to_float(value: str) -> float:
    """Older files have None as loss of the episodes without a training step"""
    return float("nan") if value == "None" else float(value)

def read_data(file_path: Path) -> TrainingHistory:
    """Read the quantities recorded at each episode from a results file"""
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    history = TrainingHistory()
    for i, line in enumerate(lines):
        name = SECTIONS.get(line.strip())
        if name is not None:
            setattr(history, name, list(map(_to_float, lines[i + 1].split())))

    return history

def find_latest_file(basepath: Path, result_file_ext: str = ".txt") -> list:
    """Return the results file with the greatest index, and the index"""
    directory = basepath.parent
    basename = basepath.stem
    max_index = -1
    latest_file = None

    for file in directory.glob(f"{basename}_*{result_file_ext}"):
        try:
            index = int(file.stem.split('_')[-1])
            if index > max_index:
                max_index = index
                latest_file = file
        except ValueError:
            continue

    return latest_file, max_index
