# 2048_RL
Reinforcement learning final project  

This is a small code used to train a reinforcement learning agent to play 2048. Training parameters are taken from config/params.json

Run these commands from the repository root:
- To train the model, use *make train*
- To play with trained weights and compare the agent with random moves, use *make play*
- To plot the latest training results, use *make plot*
- To test the code, use *make test* (or *python -m pytest*)

*make play* uses data/weights/weights_171.pth and plays 100 games by default. Both can be changed:

```bash
make play WEIGHTS=path/to/weights.pth N_GAMES=10
```

The code in _src/_ is organised as follows, and the tests in _test/_ mirror it:
- _model/_: the models (CNN, linear, large CNN), their abstract base class _BaseModel_ and the factory that builds them
- _training/_: training loop, results writing and plotting
- _inference/_: playing with a trained agent; its _policies/_ package holds the policies (trained agent, random moves), their abstract base class _BasePolicy_ and the factory that builds them
- _utils/_: shared helpers
- _agent_class.py_ and _game_class.py_: the agent and the game, used by both training and inference

Required packages are in _requirements.txt_. Running the tests also needs pytest, which is not listed there (it is in the `dev` extra of _pyproject.toml_):

```bash
pip install pytest
```
