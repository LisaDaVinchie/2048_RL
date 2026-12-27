"""Choose where the tensors of the agent live"""

import torch as th

def resolve_device(name: str) -> th.device:
    """Return the device of the given name.

    "auto" is the GPU if there is one, else the CPU. Asking for a GPU that is
    not available is an error, rather than a silent and slower run on the CPU.
    """
    if name == "auto":
        name = "cuda" if th.cuda.is_available() else "cpu"

    device = th.device(name)
    if device.type == "cuda" and not th.cuda.is_available():
        raise ValueError(f"The device {name} was requested, but CUDA is not available")

    return device
