"""Play with a trained agent: python -m inference.run_agent --params <json> --weights <pth>"""

import argparse
from pathlib import Path
from typing import List, Sequence

import numpy as np

from agent_class import DQN_Agent
from game_class import Game2048_env
from inference.play import GameResult, play_games
from inference.policies import Policy, agent_policy, random_policy
from model.factory import build_model
from utils.import_params_json import read_json
from utils.representations import build_representation

def load_policy(params_path: Path, weights_path: Path) -> Policy:
    """Build the agent described by the parameters file and load its weights"""
    config = read_json(params_path)["training"]
    agent = DQN_Agent(params_path, build_model(params_path, config["model_kind"]))
    agent.load(weights_path)

    return agent_policy(
        agent, build_representation(config["representation_kind"], agent.n_channels)
    )

def print_summary(name: str, results: List[GameResult]) -> None:
    """Print the average score and how many games reached each maximum tile"""
    scores = [result.score for result in results]
    values, counts = np.unique([result.max_value for result in results], return_counts=True)

    print(f"{name}: average score {np.mean(scores):.1f}, best score {max(scores)}")
    for value, count in zip(values, counts):
        print(f"  max tile {value}: {count} games")

def main(argv: Sequence[str] = None) -> None:
    """Play some games and print a summary"""
    parser = argparse.ArgumentParser(description="Play 2048 with a trained agent")
    parser.add_argument('--params', type=Path, required=True,
                        help="Path to the JSON file the agent was trained with.")
    parser.add_argument('--weights', type=Path, required=True,
                        help="Path to the weights of the agent.")
    parser.add_argument('--n-games', type=int, default=100, help="Number of games to play.")
    parser.add_argument('--compare-random', action='store_true',
                        help="Also play with random moves, as a baseline.")
    args = parser.parse_args(argv)

    if args.n_games < 1:
        parser.error("--n-games must be at least 1")

    policy = load_policy(args.params, args.weights)
    game_env = Game2048_env(size=read_json(args.params)["agent"]["grid_size"])

    print_summary("Agent", play_games(args.n_games, game_env, policy, fallback=random_policy))
    if args.compare_random:
        print_summary("Random", play_games(args.n_games, game_env, random_policy))

if __name__ == '__main__':
    main()
