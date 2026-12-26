"""Read config files"""

import json
from typing import Any

def read_json(json_file: str):
    """Return the content of a JSON file"""
    # Load the JSON file
    with open(json_file, 'r', encoding='utf-8') as file:
        config = json.load(file)

    return config


def load_config(json_file: str, categories: list=None):
    """
    Loads a JSON file and returns a dictionary of the specified categories.

    Parameters:
        json_file (str): Path to the JSON file.
        categories (list, optional): List of categories to import. If None, all categories are
            imported.

    Returns:
        dict: A dictionary containing the loaded variables.
    """
    config = read_json(json_file)
    # If categories are specified, only load those
    if categories:
        result = {}
        for category in categories:
            if category in config:
                result[category] = config[category]
        return result

    # Load all categories if none are specified
    return config

def resolve(value: Any, params: dict, name: str, default: Any) -> Any:
    """Return the explicit value if given, else the configured one, else the default"""
    return value if value is not None else params.get(name, default)
