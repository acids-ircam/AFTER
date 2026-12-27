"""Check Encoder1D activation regularization on CPU with no dataset.

Run from the repository root with python smoke/encoder_ac.py.
"""
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from after.diffusion.networks.encoder import Encoder1D


def check(use_tanh, ac_regularisation):
    encoder = Encoder1D(in_size=1, channels=[1], ratios=[],
                        use_tanh=use_tanh, ac_regularisation=ac_regularisation)
    # Control the exact activations, including values where tanh has zero gradient.
    encoder.net = nn.Identity()
    x = torch.tensor([[[-20., -0.5, 0., 0.5, 20.]]], requires_grad=True)
    expected = x.tanh() if use_tanh else x
    output, mean, penalty = encoder(x, return_full=True)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(mean, expected)
    torch.testing.assert_close(torch.jit.script(encoder).forward_stream(x), expected)

    if ac_regularisation:
        torch.testing.assert_close(penalty, x.new_tensor(38. / 5))
        penalty.backward()
        torch.testing.assert_close(x.grad, x.new_tensor([[[-0.2, 0., 0., 0., 0.2]]]))
    else:
        torch.testing.assert_close(penalty, x.new_tensor(0.))


if __name__ == "__main__":
    check(use_tanh=True, ac_regularisation=True)
    check(use_tanh=False, ac_regularisation=True)
    check(use_tanh=True, ac_regularisation=False)
    print("Encoder1D activation regularization checks passed")
