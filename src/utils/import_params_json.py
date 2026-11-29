"""Read config files"""

import json

def read_json(json_file: str):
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
    else:
        # Load all categories if none are specified
        return config