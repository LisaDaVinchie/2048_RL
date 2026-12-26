"""Tests of the convolutional blocks"""

import pytest
import torch as th
from torch import nn

from model.blocks import ConcatenatedConvBlock, ConvBlock

def test_concatenated_block_keeps_grid_size():
    block = ConcatenatedConvBlock(3, 8, (1, 2, 3, 4))
    assert block(th.rand(2, 3, 4, 4)).shape == (2, 8, 4, 4)

def test_concatenated_block_registers_its_convolutions():
    block = ConcatenatedConvBlock(3, 8, (1, 2, 3, 4))
    assert len(list(block.parameters())) == 8  # weight and bias of 4 convolutions

def test_concatenated_block_rejects_indivisible_output():
    with pytest.raises(ValueError):
        ConcatenatedConvBlock(3, 16, (1, 3, 5))

@pytest.mark.parametrize("middle", [[], [5], [5, 6, 7]])
def test_conv_block_with_any_number_of_layers(middle):
    n = len(middle) + 1
    block = ConvBlock(3, middle, 9, [3] * n, [1] * n, [1] * n)
    assert block(th.rand(2, 3, 4, 4)).shape == (2, 9, 4, 4)

@pytest.mark.parametrize("batchnorm", [True, False])
def test_conv_block_batchnorm_is_optional(batchnorm):
    block = ConvBlock(3, [5], 9, [1, 1], [1, 1], [0, 0], batchnorm=batchnorm)
    n_batchnorms = sum(isinstance(m, nn.BatchNorm2d) for m in block.modules())
    assert n_batchnorms == (2 if batchnorm else 0)
    assert (block(th.rand(2, 3, 4, 4)) >= 0).all()

def test_conv_block_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        ConvBlock(3, [5], 9, [1], [1, 1], [0, 0])
