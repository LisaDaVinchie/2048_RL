"""Plot the latest training: python -m training.plot_results --paths <json>"""

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from training.run_folder import RunFolder
from utils.import_params_json import read_json
from utils.read_results import read_data
from utils.training_history import TrainingHistory

def plot_history(history: TrainingHistory, figure_path: Path) -> None:
    """Save a figure with scores, maximum values, epsilon and ratio of useless moves"""
    fig, axs = plt.subplots(2, 2, figsize=(10, 10), sharex=True)

    axs[0, 0].plot(history.final_scores)
    axs[0, 0].set_title("Final Scores")
    axs[0, 0].set_ylabel("Score")

    log_max_values = np.log2(history.max_values)
    axs[0, 1].plot(log_max_values)
    axs[0, 1].set_title("Max Value reached")
    axs[0, 1].set_ylabel("Log2(Value)")
    axs[0, 1].set_yticks(range(int(min(log_max_values)), int(max(log_max_values)) + 1))

    axs[1, 0].plot(history.epsilon)
    axs[1, 0].set_title("Epsilon")
    axs[1, 0].set_xlabel("Episode")
    axs[1, 0].set_ylabel("Value")

    useless_moves = np.array(history.useless_moves)
    axs[1, 1].plot(useless_moves / (np.array(history.valid_moves) + useless_moves))
    axs[1, 1].set_title("Useless Moves")
    axs[1, 1].set_xlabel("Episode")
    axs[1, 1].set_ylabel("Value")

    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)

def main(argv: Sequence[str] = None) -> None:
    """Plot the most recent run, in its own folder"""
    parser = argparse.ArgumentParser(description="Plot the results")
    parser.add_argument(
        '--paths', type = Path, required=True,
        help = "Path to the JSON file containing the paths."
    )
    paths = read_json(parser.parse_args(argv).paths)

    run = RunFolder.latest(paths["runs_folder"])
    print(f"Reading data from: {run.results}")
    plot_history(read_data(run.results), run.figure)
    print(f"Plot saved to {run.figure}")

if __name__ == '__main__':
    main()
