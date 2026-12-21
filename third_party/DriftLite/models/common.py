"""
Common modules for score networks.
"""

import jax.numpy as jnp
import flax.linen as nn


class TimeEmbedding(nn.Module):
    """Time embedding for diffusion models."""

    n_channels: int

    def setup(self):
        self.lin1 = nn.Dense(self.n_channels)
        self.lin2 = nn.Dense(self.n_channels)

    def __call__(self, t: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            t: Time values, shape (batch_size,) or scalar
        Returns:
            Time embeddings, shape (batch_size, n_channels) or (n_channels,)
        """

        if t.ndim == 0:
            t = t[None]
            squeeze_output = True
        else:
            squeeze_output = False

        half_dim = self.n_channels // 2
        emb = jnp.log(10000.0) / (half_dim - 1)
        emb = jnp.exp(jnp.arange(half_dim) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=1)

        emb = nn.swish(self.lin1(emb))
        emb = self.lin2(emb)

        if squeeze_output:
            emb = emb[0]

        return emb
