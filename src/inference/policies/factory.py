"""Build a policy from its name"""

from typing import Callable, Dict

from .agent import AgentPolicy
from .base import BasePolicy
from .random import RandomPolicy

# Each builder declares the inputs its policy needs
POLICIES: Dict[str, Callable[..., BasePolicy]] = {
    "agent": AgentPolicy.from_files,
    "random": RandomPolicy,
}

def build_policy(policy_kind: str, **kwargs) -> BasePolicy:
    """Initialise the policy of the given kind, passing the arguments to its builder"""
    if policy_kind not in POLICIES:
        raise ValueError(f"Invalid policy kind: {policy_kind}. Choose from {sorted(POLICIES)}")

    return POLICIES[policy_kind](**kwargs)
