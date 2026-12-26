"""Write the results of a training to a file"""

import json
from pathlib import Path

from utils.training_history import SECTIONS, TrainingHistory

def write_results(
        file_path: Path, history: TrainingHistory, params: dict, elapsed_time: float
    ) -> None:
    """Write the time taken, the quantities recorded at each episode and the parameters"""
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(f"Time taken [s]: {elapsed_time}\n\n")

        for header, name in SECTIONS.items():
            values = "\t".join(str(value) for value in getattr(history, name))
            f.write(f"{header}\n{values}\n\n")

        f.write("Parameters:")
        f.write(json.dumps(params, indent=4)[1:-1])
