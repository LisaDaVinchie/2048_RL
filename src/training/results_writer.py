"""Write the results of a training to a file"""

import json
from pathlib import Path

from utils.training_history import SECTIONS, TrainingHistory

def format_duration(seconds: float) -> str:
    """Return a duration as HH:MM:SS, rounded to the second. The hours can exceed 24"""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"

def write_results(
        file_path: Path, history: TrainingHistory, params: dict, elapsed_time: float
    ) -> None:
    """Write the time taken, the quantities recorded at each episode and the parameters"""
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(f"Time taken [HH:MM:SS]: {format_duration(elapsed_time)}\n\n")

        for header, name in SECTIONS.items():
            values = "\t".join(str(value) for value in getattr(history, name))
            f.write(f"{header}\n{values}\n\n")

        f.write("Parameters:")
        f.write(json.dumps(params, indent=4)[1:-1])
