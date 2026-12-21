"""
Simple feedforward neural network for score function estimation.
"""

import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence


class SimpleScoreNetwork(nn.Module):
    """Simple feedforward neural network for score function estimation."""

    features: Sequence[int]
    activation: str = 'swish'
    dim: int = 20

    def setup(self):
        """Initialize network layers."""
        self.time_embedding = nn.Dense(self.features[0])


        self.input_proj = nn.Dense(self.features[0])

        self.layers = [nn.Dense(feat) for feat in self.features]
        self.output_layer = nn.Dense(self.dim)


        if self.activation == 'swish':
            self.act = nn.swish
        elif self.activation == 'relu':
            self.act = nn.relu
        elif self.activation == 'gelu':
            self.act = nn.gelu
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    @nn.compact
    def __call__(self, s, x):
        """
        Forward pass through the network.

        Args:
            s: Time parameter (scalar)
            x: Input position (vector of shape [dim]) or array of shape [..., dim]

        Returns:
            Score estimate (same shape as x)
        """
        orig_shape = x.shape
        if x.ndim > 1:
            x_flat = x.flatten()
        else:
            x_flat = x


        s_embed = self.time_embedding(jnp.atleast_1d(s))
        s_embed = self.act(s_embed)


        h = self.input_proj(x_flat)
        h = h + s_embed


        for layer in self.layers:
            h = layer(h)
            h = self.act(h)


        score_flat = self.output_layer(h)


        if len(orig_shape) > 1:
            score = score_flat.reshape(orig_shape)
        else:
            score = score_flat

        return score

    def __repr__(self):
        return f"SimpleScoreNetwork(features={self.features}, activation={self.activation}, dim={self.dim})"
