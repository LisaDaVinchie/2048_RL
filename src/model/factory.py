"""Build a model from its name in the parameters file"""

from pathlib import Path
from typing import Dict, Type

from .base import BaseModel
from .cnn import ConvolutionalModel
from .large_cnn import Large_CNN
from .linear import LinearModel

MODELS: Dict[str, Type[BaseModel]] = {
    "cnn": ConvolutionalModel,
    "linear": LinearModel,
    "large_cnn": Large_CNN,
}

def build_model(params_file_path: Path, model_kind: str) -> BaseModel:
    """Initialise the model of the given kind, configured by the parameters file"""
    if model_kind not in MODELS:
        raise ValueError(f"Invalid model kind: {model_kind}. Choose from {sorted(MODELS)}")

    return MODELS[model_kind](params_file_path)
