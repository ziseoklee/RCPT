"""
Models package for score networks.

This package provides neural network architectures and utilities for score function estimation
in diffusion models.
"""

import jax
import jax.numpy as jnp
from flax.serialization import to_bytes, from_bytes


from .simple_score_network import SimpleScoreNetwork
from .resnet_score_network import ResNetScoreNetwork
from .unet_score_network import UNetScoreNetwork
from .egnn_score_network import EGNNScoreNetwork

from .edm_training import EDMNetworkWrapper

def create_score_network_from_config(network_config, example_config):
    network_type = network_config.network_type

    if hasattr(example_config, "n_particles"):
        dim = example_config.n_particles * example_config.dim
    else:
        dim = example_config.dim

    if network_type == "simple":
        return SimpleScoreNetwork(
            features=network_config.features,
            activation=network_config.activation,
            dim=dim
        )
    elif network_type == "resnet":
        return ResNetScoreNetwork(
            features=network_config.features,
            time_embedding_dim=network_config.time_embedding_dim,
            activation=network_config.activation,
            use_normalization=network_config.use_normalization,
            dropout_rate=network_config.dropout_rate,
            dim=dim
        )
    elif network_type == "unet":
        return UNetScoreNetwork(
            encoder_features=network_config.encoder_features,
            decoder_features=network_config.decoder_features,
            time_embedding_dim=network_config.time_embedding_dim,
            activation=network_config.activation,
            use_normalization=network_config.use_normalization,
            dim=dim
        )
    elif network_type == "egnn":
        return EGNNScoreNetwork(
            n_particles=example_config.n_particles,
            n_dimension=example_config.dim,
            hidden_nf=network_config.hidden_nf,
            n_layers=network_config.n_layers,
            time_embedding_dim=network_config.time_embedding_dim,
            attention=network_config.attention,
            tanh=network_config.tanh,
            coords_range=network_config.coords_range,
            norm_constant=network_config.norm_constant,
            atom_type_embedding_dim=network_config.atom_type_embedding_dim,
            edges_in_d=network_config.edges_in_d,
        )
    else:
        raise ValueError(f"Unknown network type: {network_type}")


def save_checkpoint(params, filepath):
    with open(filepath, "wb") as f:
        f.write(to_bytes(params))
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath):
    with open(filepath, "rb") as f:
        params = from_bytes(None, f.read())
    print(f"Checkpoint loaded from {filepath}")
    return params


def get_parameter_count(network, dummy_input_shape):

    key = jax.random.PRNGKey(0)
    dummy_s = jnp.array(1.0)
    dummy_x = jnp.zeros(dummy_input_shape)


    if hasattr(network, "dropout_rate") and network.dropout_rate > 0:

        params = network.init(
            {"params": key, "dropout": key}, dummy_s, dummy_x, training=True
        )
    else:

        params = network.init(key, dummy_s, dummy_x)

    return sum(x.size for x in jax.tree_util.tree_leaves(params))


__all__ = [

    'create_score_network_from_config',
    'save_checkpoint',
    'load_checkpoint',
    'get_parameter_count',


    'SimpleScoreNetwork',
    'ResNetScoreNetwork',
    'UNetScoreNetwork',
    'EGNNScoreNetwork',


    'EDMNetworkWrapper',
]
