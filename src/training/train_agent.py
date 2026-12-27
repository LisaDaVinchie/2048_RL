"""Train the agent: python -m training.train_agent --params <json> --paths <json>"""

import argparse
from pathlib import Path
from time import time
from typing import Sequence

from agent.dqn_agent import DQNAgent
from game.env import Game2048Env
from model.factory import build_model
from training.builders import build_loss, build_optimizer
from training.results_writer import write_results
from training.trainer import Trainer
from utils.import_params_json import read_json
from utils.representations import build_representation

def parse_args(argv: Sequence[str] = None) -> argparse.Namespace:
    """Parse the command line arguments"""
    parser = argparse.ArgumentParser(description="Training pipeline for the RL agent")
    parser.add_argument(
        '--params', type = Path, required=True,
        help = "Path to the JSON file containing the parameters."
    )
    parser.add_argument(
        '--paths', type = Path, required=True,
        help = "Path to the JSON file containing the paths."
    )
    return parser.parse_args(argv)

def build_trainer(params_path: Path) -> Trainer:
    """Build the model, the agent and the game described by the parameters file"""
    params = read_json(params_path)
    config = params["training"]

    model = build_model(params_path, config["model_kind"])
    loss_function = build_loss(config["loss_kind"])
    optimizer = build_optimizer(config["learning_rate"], config["optimizer_kind"], model)
    agent = DQNAgent(params_path, model, loss_function, optimizer)

    return Trainer(
        agent              = agent,
        game_env           = Game2048Env(size=agent.grid_size),
        encode_function    = build_representation(config["representation_kind"], agent.n_channels),
        print_every        = config["print_every"],
        no_changes_penalty = params["rewards"]["no_changes_penalty"]
    )

def main(argv: Sequence[str] = None) -> None:
    """Train the agent, then save its weights and the results"""
    start_time = time()
    args = parse_args(argv)
    paths = read_json(args.paths)
    params = read_json(args.params)

    trainer = build_trainer(args.params)

    print(f"Training the agent on {trainer.agent.device}\n", flush=True)
    history = trainer.train(params["training"]["n_episodes"])
    elapsed_time = time() - start_time

    write_results(paths["final_result_path"], history, params, elapsed_time)
    print(f"Final scores saved to {paths['final_result_path']}\n", flush=True)

    trainer.agent.save(paths["weights_file_path"])
    print("Model saved\n", flush=True)

    print(f"Training completed in {(elapsed_time / 60):.4f} minutes\n\n", flush=True)

if __name__ == '__main__':
    main()
