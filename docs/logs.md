# Log

## 2026-12-27

The agent can train on the GPU. `device` in the `agent` section of `params.json` is `auto` (the GPU
if there is one, else the CPU), `cpu` or `cuda`; without it, the agent stays on the CPU. Weights can
be loaded on a different device from the one they were saved from, so inference follows the same
setting. The training prints the device it uses.

Time per episode of the current `params.json` (average of 20 episodes, after 3 of warm-up; RTX 5070
Laptop):

| Device | Game | Training step |
| --- | --- | --- |
| CPU | 0.06 s | 8.26 s |
| GPU | 0.02 s | 0.36 s |

No full training has been run on the GPU yet.

`requirements.txt` is removed: `pyproject.toml` is the only list of dependencies, and the CI installs
the project from it, with the CPU build of PyTorch. The old file pinned `torch==2.2.2`, too old for
RTX 50 cards. `pyproject.toml` gives a version range to
every package except `torch` and `torchvision`, whose build depends on the machine. The tests pass on
Python 3.10 with the lowest versions allowed, and on 3.11 and 3.14 (the tests that need a GPU ran on
3.14 only).

Each training saves its results, weights and plot in its own folder, `data/runs/YYYY_MM_DD_HHMMSS`,
named after the time it started. The plot was not saved automatically before. `make plot` plots the
latest run again, in its folder. `paths.json` only holds `runs_folder`. The files of the previous
runs stay where they are, and `make plot` does not read them.

Useless moves are ruled out: the agent chooses only among the moves that change the grid
(`Game2048Env.valid_actions`), when it explores, when it plays and in the target of the Q values.
Before, their share grew during the training (from 15% to 26%): the agent repeated the same useless
move until a random one changed the grid, which took longer as epsilon decreased. The penalty
`no_changes_penalty` is removed, as it can no longer apply.

Full trainings of 1000 episodes with the same parameters, one per version. The scores of the first
one do not count the penalties:

| Training | Useless moves | Mean score, first and last 200 episodes | Mean loss, first and last 200 episodes |
| --- | --- | --- | --- |
| Before (`results_0.txt`) | 31657 | 1158, 1260 | 210, 1210 |
| After (`2026_12_27_101954`) | 0 | 1104, 1262 | 128, 1211 |

Mean score over 300 games without exploration, all with the useless moves ruled out (± standard
error):

| Player | Score |
| --- | --- |
| Weights before | 1680 ± 46 |
| Weights after | 1682 ± 43 |
| `weights_171.pth` | 1711 ± 47 |
| Random moves | 1111 ± 31 |

The useless moves are gone, but the agent does not play better. The loss still grows during the
training: this is the next thing to look into.

The plot of a training shows the loss instead of the useless moves, which are now always 0.
`results.txt` gives the time taken as HH:MM:SS; the files of the previous runs keep the seconds.

The weights of a run are in its `checkpoints/` folder, instead of `weights.pth`: one file every
`checkpoint_every` episodes (`training` section of `params.json`), `last.pth` and `best.pth`, the
weights that played the training game with the highest score.

The agent can learn from log-scaled rewards: `reward_scale` in the `training` section of
`params.json` is `log2` (log2(1 + points)) or `none`. The recorded scores are always the points of
the game. Full trainings of 1000 episodes, one per value, the other parameters being the same:

| | `none` (`2026_12_27_101954`) | `log2` (`2026_12_27_200853`) |
| --- | --- | --- |
| Mean training score, last 200 episodes | 1262 ± 45 | 1314 ± 45 |
| Mean score without exploration, 900 games, final weights | 1622 ± 25 | 1644 ± 24 |
| Mean loss, first and last 200 episodes | 128, 1211 | 0.86, 19.65 |
| Predicted value / real discounted return, 100 games | 1.12 | 0.93 |
| Error of the predicted values / mean real return | 0.59 | 0.46 |
| Correlation of predicted and real values | 0.13 | 0.29 |

- The predicted values are better, but the agent does not play measurably better.
- The loss still grows. The values are not clearly overestimated.
- `best.pth` of the `log2` run (episode 635) scores 1495 ± 24, less than its last weights: the
  highest score of a single game does not select the best weights.
- The checkpoints of the `log2` run score 1550 ± 42 after 100 episodes, 1640 ± 46 after 300, and
  1683 to 1690 (± 49) from 500 to 900 (300 games each): the agent stops improving early.

## 2026-12-26

Refactor into packages: `model`, `training`, `inference`, with shared helpers in `utils`.

- **Models:** abstract `BaseModel`, one file per model, each configured by its own section of
  `params.json`. `CNN_model` is now `ConvolutionalModel` and accepts any number of layers.
  `weights_171.pth` still loads.
- **Fixed:**
  - `LinearModel` and `Large_CNN` were configured by the `CNN_model` section.
  - The convolutions of `Large_CNN` were neither trained nor saved, and its dropout stayed on
    in eval mode.
  - The exponential epsilon decay crashed once epsilon reached its minimum.
  - Episodes without a training step wrote `None` as loss, which the plots could not read.
- **Compatibility:** `Large_CNN` and `LinearModel` weights saved before today do not load anymore.
- **Check:** with the same seeds, 6 episodes of the CNN give the same results and weights before
  and after the refactor.
- **Inference:** the demo notebook played with the model in training mode. Average score of
  `weights_171.pth` over 150 games (± standard error):

  | Player | Average score |
  | --- | --- |
  | Agent, eval mode (now used) | 1862 ± 71 |
  | Agent, training mode (before) | 1275 ± 43 |
  | Random moves | 1164 ± 47 |

- **Known issues:**
  - The move that ends a game is never stored in the replay buffer.
  - `no_changes_penalty` has no effect: the penalty is fixed at -10.
  - The `raw` and `log2` representations only work with the linear model.

`LinearModel` and `LargeCNN` (renamed from `Large_CNN`) now build as many layers as
`middle_channels` asks for, as `ConvolutionalModel` does. All the models reject a list that is
too short. The networks built from the current `params.json` are unchanged.

The policies are now classes inheriting from `BasePolicy`, in the `inference.policies` package,
and are built by name with `build_policy`. Each policy declares only the inputs it needs. The
game loop depends only on `BasePolicy`; the command line of `inference.run_agent` is unchanged.

Pylint is configured in `pyproject.toml` and gives 10/10. Renamed: `DQN_Agent` to `DQNAgent`,
`Game2048_env` to `Game2048Env`, `exponential` and `multiply` to `ExponentialDecay` and
`MultiplicativeDecay`. Results of a seeded run are unchanged.

Changes to the training, solving two of the known issues above:

- The move that ends a game is stored in the replay buffer as terminal, without a penalty.
- The penalty for a move that changes nothing is `no_changes_penalty` in `params.json`.

- `Game2048Env.step` checks if the game is over after adding the new tile. Before, it noticed one
  move late: in 300 random games, the last move was always played on a grid that was already lost.
  Scores do not change, and each game is one move shorter.

No full training has been run with these changes yet.

The `raw` and `log2` representations now work with the convolutional models too: the encoded grids
have a channel dimension. This solves the last of the known issues above.

New layout, without changes in behaviour:

- `params.json` and `paths.json` are in `config/`, no longer in `src/`.
- `agent_class.py` is now `agent/dqn_agent.py`, and `game_class.py` is now `game/env.py`. The
  names of the classes are unchanged.
- `epsilon_update.py` moved from `training` to `agent`, its only user: `agent` and `training`
  no longer import each other.
