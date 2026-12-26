"""Tests of the epsilon decay strategies"""

import math

import pytest

from training.epsilon_update import ExponentialDecay, MultiplicativeDecay

def test_multiply(params_path):
    assert MultiplicativeDecay(params_path).update(0.5, episode=3) == pytest.approx(0.45)

def test_exponential(params_path):
    expected = 0.1 + 0.4 * math.exp(-0.9 * 2)
    assert ExponentialDecay(params_path).update(0.5, episode=2) == pytest.approx(expected)

@pytest.mark.parametrize("strategy", [ExponentialDecay, MultiplicativeDecay])
@pytest.mark.parametrize("epsilon", [0.1, 0.05])
def test_never_below_minimum(params_path, strategy, epsilon):
    assert strategy(params_path).update(epsilon, episode=1) == 0.1
