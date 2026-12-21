"""
ResNet-style neural network for score function estimation.
"""

import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence
from .common import TimeEmbedding


class ResidualBlock(nn.Module):
    """Residual block with optional normalization and dropout."""

    features: int
    activation: str = "swish"
    use_normalization: bool = True
    dropout_rate: float = 0.0

    def setup(self):
        """Initialize block components."""

        self.dense1 = nn.Dense(self.features)
        self.dense2 = nn.Dense(self.features)

        if self.use_normalization:
            self.norm1 = nn.LayerNorm()
            self.norm2 = nn.LayerNorm()

        self.residual_proj = nn.Dense(self.features)

        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, x, training: bool = False):
        """Forward pass through residual block."""
        residual = x


        h = self.dense1(x)
        if self.use_normalization:
            h = self.norm1(h)
        h = nn.swish(h)

        if self.dropout_rate > 0:
            h = self.dropout(h, deterministic=not training)

        h = self.dense2(h)
        if self.use_normalization:
            h = self.norm2(h)


        if residual.shape[-1] != self.features:
            residual = self.residual_proj(residual)

        h = h + residual
        h = nn.swish(h)

        return h


class ResNetScoreNetwork(nn.Module):
    """ResNet-style neural network for score function estimation."""

    features: Sequence[int]
    time_embedding_dim: int = 128
    activation: str = 'swish'
    use_normalization: bool = True
    dropout_rate: float = 0.0
    dim: int = 20

    def setup(self):
        """Initialize network components."""

        self.time_embedding = TimeEmbedding(self.time_embedding_dim)


        self.input_proj = nn.Dense(self.features[0])


        self.blocks = [
            ResidualBlock(
                features=feat,
                activation=self.activation,
                use_normalization=self.use_normalization,
                dropout_rate=self.dropout_rate
            ) for feat in self.features
        ]


        self.time_projs = [nn.Dense(feat) for feat in self.features]


        self.output_layer = nn.Dense(self.dim)

    def __call__(self, s, x, training: bool = False):
        """
        Forward pass through the network.

        Args:
            s: Time parameter (scalar)
            x: Input position (vector of shape [dim]) or array of shape [..., dim]
            training: Whether in training mode (for dropout)

        Returns:
            Score estimate (same shape as x)
        """
        orig_shape = x.shape
        if x.ndim > 1:
            x_flat = x.flatten()
        else:
            x_flat = x


        t_embed = self.time_embedding(jnp.atleast_1d(s))


        h = self.input_proj(x_flat)


        for i, block in enumerate(self.blocks):

            t_proj = self.time_projs[i](t_embed)
            h = h + t_proj

            h = block(h, training=training)


        score_flat = self.output_layer(h)


        if len(orig_shape) > 1:
            score = score_flat.reshape(orig_shape)
        else:
            score = score_flat

        return score

    def __repr__(self):
        return f"ResNetScoreNetwork(features={self.features}, time_embedding_dim={self.time_embedding_dim}, activation={self.activation}, use_normalization={self.use_normalization}, dropout_rate={self.dropout_rate}, dim={self.dim})"
