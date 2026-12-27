"""Folder holding everything a training produces"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# The alphabetical order of these names is also the chronological one
NAME_FORMAT = "%Y_%m_%d_%H%M%S"

def _is_run_name(name: str) -> bool:
    """Tell the folders of the runs from any other one"""
    try:
        datetime.strptime(name, NAME_FORMAT)
    except ValueError:
        return False
    return True

@dataclass(frozen=True)
class RunFolder:
    """Paths of the files of a run"""

    path: Path

    @property
    def results(self) -> Path:
        """What was recorded at each episode, and the parameters"""
        return self.path / "results.txt"

    @property
    def checkpoints(self) -> Path:
        """Folder of the weights saved during the training"""
        return self.path / "checkpoints"

    @property
    def figure(self) -> Path:
        """Plot of the results"""
        return self.path / "figure.png"

    @classmethod
    def create(cls, runs_folder: Path, start: datetime) -> "RunFolder":
        """Create the folder of a run, named after the time it started.

        A folder that already exists is an error: another run is using it.
        """
        path = Path(runs_folder) / start.strftime(NAME_FORMAT)
        path.mkdir(parents=True)
        return cls(path)

    @classmethod
    def latest(cls, runs_folder: Path) -> "RunFolder":
        """Return the most recent run with results: an interrupted one has none"""
        runs = [
            cls(path) for path in Path(runs_folder).glob("*") if _is_run_name(path.name)
        ]
        finished = [run for run in runs if run.results.is_file()]
        if not finished:
            raise FileNotFoundError(f"No results found in {runs_folder}")
        return max(finished, key=lambda run: run.path.name)
