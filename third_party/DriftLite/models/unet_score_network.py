"""
UNet-style neural network for score function estimation.
"""

import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence
from .common import TimeEmbedding


class UNetBlock(nn.Module):
    """UNet building block with time embedding injection."""

    features: int
    time_embedding_dim: int
    activation: str = 'swish'
    use_normalization: bool = True

    def setup(self):
        """Initialize block components."""
        self.dense1 = nn.Dense(self.features)
        self.dense2 = nn.Dense(self.features)
        self.time_proj = nn.Dense(self.features)

        if self.use_normalization:
            self.norm1 = nn.GroupNorm(num_groups=min(32, self.features // 4))
            self.norm2 = nn.GroupNorm(num_groups=min(32, self.features // 4))


        if self.activation == 'swish':
            self.act = nn.swish
        elif self.activation == 'relu':
            self.act = nn.relu
        elif self.activation == 'gelu':
            self.act = nn.gelu
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def __call__(self, x, time_embed):
        """Forward pass through UNet block."""

        h = self.dense1(x)
        if self.use_normalization:
            h = self.norm1(h)
        h = self.act(h)


        h = h + self.time_proj(time_embed)


        h = self.dense2(h)
        if self.use_normalization:
            h = self.norm2(h)
        h = self.act(h)

        return h


class UNetScoreNetwork(nn.Module):
    """UNet-style neural network for score function estimation."""

    encoder_features: Sequence[int] = (128, 256, 512)
    decoder_features: Sequence[int] = (256, 128)
    time_embedding_dim: int = 128
    activation: str = 'swish'
    use_normalization: bool = True
    dim: int = 20

    def setup(self):
        """Initialize network components."""

        self.time_embedding = TimeEmbedding(self.time_embedding_dim)


        self.input_proj = nn.Dense(self.encoder_features[0])


        self.encoder_blocks = [
            UNetBlock(
                features=feat,
                time_embedding_dim=self.time_embedding_dim,
                activation=self.activation,
                use_normalization=self.use_normalization
            ) for feat in self.encoder_features
        ]


        mid_features = self.encoder_features[-1]
        self.middle_block = UNetBlock(
            features=mid_features,
            time_embedding_dim=self.time_embedding_dim,
            activation=self.activation,
            use_normalization=self.use_normalization
        )


        self.decoder_blocks = [
            UNetBlock(
                features=feat,
                time_embedding_dim=self.time_embedding_dim,
                activation=self.activation,
                use_normalization=self.use_normalization
            ) for feat in self.decoder_features
        ]

        self.output_layer = nn.Dense(self.dim)


        decoder_h_dims = [self.encoder_features[-1]] + list(self.decoder_features[:-1])
        num_decoder_blocks = len(self.decoder_features)
        encoder_features_for_skip = list(reversed(self.encoder_features))[:num_decoder_blocks]

        self.skip_projections = [
            nn.Dense(h_dim) if skip_dim != h_dim else None
            for skip_dim, h_dim in zip(encoder_features_for_skip, decoder_h_dims)
        ]

    @nn.compact
    def __call__(self, s, x, training: bool = False):
        """
        Forward pass through the UNet.

        Args:
            s: Time parameter (scalar)
            x: Input position (vector of shape [dim])
            training: Boolean flag for training mode (unused in UNet currently, but kept for interface consistency)

        Returns:
            Score estimate (vector of shape [dim])
        """
        orig_shape = x.shape
        if x.ndim > 1:
            x_flat = x.flatten()
        else:
            x_flat = x

        time_embed = self.time_embedding(jnp.atleast_1d(s))


        h = self.input_proj(x_flat)


        skip_connections = []
        for block in self.encoder_blocks:
            h = block(h, time_embed)
            skip_connections.append(h)


        h = self.middle_block(h, time_embed)


        for i, block in enumerate(self.decoder_blocks):

            if i < len(skip_connections):
                skip = skip_connections[-(i+1)]


                if self.skip_projections[i] is not None:
                    skip = self.skip_projections[i](skip)

                h = h + skip

            h = block(h, time_embed)


        score_flat = self.output_layer(h)


        if len(orig_shape) > 1:
            score = score_flat.reshape(orig_shape)
        else:
            score = score_flat

        return score

    def __repr__(self):
        return f"UNetScoreNetwork(encoder_features={self.encoder_features}, decoder_features={self.decoder_features}, time_embedding_dim={self.time_embedding_dim}, activation={self.activation}, use_normalization={self.use_normalization}, dim={self.dim})"
