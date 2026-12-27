"""Tests of the choice of the device"""

import pytest
import torch as th

from agent.device import resolve_device

@pytest.mark.parametrize("available, expected", [(True, "cuda"), (False, "cpu")])
def test_auto_uses_the_gpu_if_there_is_one(monkeypatch, available, expected):
    monkeypatch.setattr(th.cuda, "is_available", lambda: available)
    assert resolve_device("auto").type == expected

def test_cpu_is_always_accepted():
    assert resolve_device("cpu") == th.device("cpu")

def test_missing_gpu_is_rejected(monkeypatch):
    monkeypatch.setattr(th.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError):
        resolve_device("cuda")
