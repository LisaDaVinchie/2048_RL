"""Tests of the plot of a training"""

import matplotlib.pyplot as plt
import pytest

from training.plot_results import plot_history
from utils.training_history import TrainingHistory

def test_plot_shows_the_loss(tmp_path, monkeypatch):
    # The figure is kept open to look at what it shows
    monkeypatch.setattr(plt, "close", lambda figure: None)
    # There is no loss before the first training step
    loss = [float("nan"), 2.5]
    history = TrainingHistory([10, 20], [64, 128], [0, 0], [30, 40], [0.9, 0.8], loss)
    plot_history(history, tmp_path / "figure.png")

    axes = {ax.get_title(): ax for ax in plt.gcf().axes}
    monkeypatch.undo()
    plt.close("all")

    assert set(axes) == {"Final Scores", "Max Value reached", "Epsilon", "Loss"}
    assert axes["Loss"].lines[0].get_ydata().tolist() == pytest.approx(loss, nan_ok=True)
