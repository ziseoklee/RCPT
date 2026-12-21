"""
Configuration management for the diffusion sampler codebase.

This module provides centralized configuration handling for experiments,
training, and evaluation across all components of the system.
"""

import os
import json
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, Tuple, List
import jax.numpy as jnp
import numpy as np
from pathlib import Path

@dataclass
class GMMConfig:
    """Configuration for Gaussian Mixture Model."""

    example_type: str = 'gmm'

    n_components: int = 40
    dim: int = 30
    seed: int = 42

    cov: Optional[jnp.ndarray] = None
    cov_scale: float = 50.0
    means: Optional[jnp.ndarray] = None
    means_range: Tuple[float, float] = (-40, 40)

    weight_type: str = 'uniform'
    weights: Optional[jnp.ndarray] = None
    dirichlet_alpha: float = 1.0

    use_trained_score: bool = False
    enforce_zero_com: bool = False

    def __str__(self):
        return f"GMMConfig(n_components={self.n_components}, dim={self.dim})"

@dataclass
class LJConfig:
    """Configuration for Lennard-Jones system."""

    example_type: str = 'lj'

    n_particles: int = 13
    dim: int = 3
    seed: int = 42

    temperature: float = 2.0
    sigma: float = 1.0
    epsilon: float = 2.0
    lmbda: float = 1.0

    dt: float = 5e-4
    friction: float = 0.5
    n_burn_in: int = 100000
    n_sample_interval: int = 50000
    integrator: str = 'baoab'
    n_chains: int = 8192

    enforce_zero_com: bool = True

    def __str__(self):
        return f"LJConfig(n_particles={self.n_particles}, dim={self.dim}, temperature={self.temperature}, sigma={self.sigma}, epsilon={self.epsilon}, lmbda={self.lmbda})"


@dataclass
class DWConfig:
    """Configuration for Double-Well system."""

    example_type: str = 'dw'

    n_particles: int = 4
    dim: int = 2
    seed: int = 42

    temperature: float = 1.5
    a: float = 0.0
    b: float = -4.0
    c: float = 0.9
    d_0: float = 4.0
    lmbda: float = 0.05

    dt: float = 5e-4
    friction: float = 0.5
    n_burn_in: int = 100000
    n_sample_interval: int = 50000
    integrator: str = 'baoab'
    n_chains: int = 8192

    enforce_zero_com: bool = True

    def __str__(self):
        return f"DWConfig(n_particles={self.n_particles}, dim={self.dim}, temperature={self.temperature}, a={self.a}, b={self.b}, c={self.c}, d_0={self.d_0}, lmbda={self.lmbda})"


@dataclass
class ExperimentConfig:
    """Configuration for experiments (reward mode vs annealing mode)."""

    example_type: str = 'gmm'
    mode: Optional[str] = 'quadratic'

    reward_mean: Optional[jnp.ndarray] = None
    reward_cov: Optional[jnp.ndarray] = None
    reward_cov_scale: float = 200.0

    gamma: float = 1.0
    constraint_lmbda: float = 0.5
    sigma_mmd: float = 20.0
    n_projections_swd: int = 10

    mmd_method: str = 'rff'
    mmd_rff_num_features: int = 2048
    mmd_rff_batch_size: int = 1024

    def __post_init__(self):
        sigma_mmd_map = {
            'gmm': 20.0,
            'lj': 5.0,
            'dw': 5.0,
        }
        self.sigma_mmd = sigma_mmd_map.get(self.example_type, 20.0)


@dataclass
class SimulationConfig:
    """Configuration for simulation parameters."""

    example_type: str = 'gmm'
    n_samples: int = 2000
    n_steps: int = 200
    regularization: float = 1e-6
    ess_threshold: float = 0.9
    allow_early_stop: bool = False

    n_particles: int = 2000
    use_hutchinson: bool = False
    num_hutchinson_samples: int = 20
    use_potential: bool = True
    use_score_norm: bool = False
    use_score_dot_xi: bool = False
    num_xi: int = 1

    schedule_type: str = 'vp'

    beta_d: Optional[float] = None
    beta_min: Optional[float] = None
    eps_s: Optional[float] = None
    eps_t: Optional[float] = None
    M: Optional[float] = None
    N: Optional[int] = None

    sigma_min: Optional[float] = None
    sigma_max: Optional[float] = None

    rho: Optional[float] = None
    P_mean: Optional[float] = None
    P_std: Optional[float] = None
    sigma_data: Optional[float] = None

    def __post_init__(self):
        if self.schedule_type == 'vp':
            if self.beta_d is None: self.beta_d = 19.9
            if self.beta_min is None: self.beta_min = 0.1
            if self.eps_s is None: self.eps_s = 1e-3
            if self.eps_t is None: self.eps_t = 1e-5
            if self.M is None: self.M = 1000.0
            if self.N is None: self.N = 1000
        elif self.schedule_type == 've':
            if self.sigma_min is None: self.sigma_min = 0.02
            if self.sigma_max is None: self.sigma_max = 100.0
        elif self.schedule_type == 'edm':
            if self.sigma_min is None: self.sigma_min = 0.002
            if self.sigma_max is None: self.sigma_max = 80.0
            if self.rho is None: self.rho = 7.0
            if self.P_mean is None: self.P_mean = -1.2
            if self.P_std is None: self.P_std = 1.2
            if self.sigma_data is None:
                sigma_data_map = {
                    'gmm': 25.0,
                    'lj': 0.68,
                    'dw': 1.8,
                    'aldp': 0.168
                }
                self.sigma_data = sigma_data_map.get(self.example_type, 0.5)


@dataclass
class IterativeRefinementConfig:
    """Configuration for iterative refinement experiments."""

    K_outer: int = 5
    momentum: float = 0.5
    allow_early_stop: bool = False


@dataclass
class NetworkConfig:
    """Configuration for neural network training."""


    network_type: str = 'unet'
    time_embedding_dim: int = 64
    example_type: str = 'gmm'

    batch_size: int = 1024
    num_epochs: int = 100000
    learning_rate: float = 5e-4

    training_mode: str = 'online'

    checkpoint_dir: Optional[str] = None

    features: Optional[List[int]] = None
    activation: Optional[str] = None
    use_normalization: Optional[bool] = None
    dropout_rate: Optional[float] = None
    encoder_features: Optional[List[int]] = None
    decoder_features: Optional[List[int]] = None
    hidden_nf: Optional[int] = None
    n_layers: Optional[int] = None
    attention: Optional[bool] = None
    tanh: Optional[bool] = None
    coords_range: Optional[float] = None
    norm_constant: Optional[float] = None
    atom_type_embedding_dim: Optional[int] = None
    edges_in_d: Optional[int] = None


    batch_mode_sample_size: Optional[int] = None

    def __post_init__(self):
        if self.network_type == 'simple':
            if self.features is None: self.features = [256, 256, 256]
            if self.activation is None: self.activation = 'swish'
        elif self.network_type == 'resnet':
            if self.features is None: self.features = [256, 256, 256, 256, 256, 256]
            if self.activation is None: self.activation = 'swish'
            if self.use_normalization is None: self.use_normalization = True
            if self.dropout_rate is None: self.dropout_rate = 0.1
        elif self.network_type == 'unet':
            if self.encoder_features is None: self.encoder_features = [128, 256, 512]
            if self.decoder_features is None: self.decoder_features = [256, 128]
            if self.activation is None: self.activation = 'swish'
            if self.use_normalization is None: self.use_normalization = True
        elif self.network_type == 'egnn':
            if self.hidden_nf is None:
                hidden_nf_map = {
                    'lj': 64,
                    'dw': 64,
                    'aldp': 128
                }
                self.hidden_nf = hidden_nf_map.get(self.example_type, 64)
            if self.n_layers is None:
                n_layers_map = {
                    'lj': 5,
                    'dw': 5,
                    'aldp': 5
                }
                self.n_layers = n_layers_map.get(self.example_type, 5)
            if self.attention is None: self.attention = True
            if self.tanh is None: self.tanh = False
            if self.coords_range is None:
                coords_range_map = {
                    'lj': 8.0,
                    'dw': 8.0,
                    'aldp': 15.0
                }
                self.coords_range = coords_range_map.get(self.example_type, 15.0)
            if self.norm_constant is None: self.norm_constant = 1.0
            if self.atom_type_embedding_dim is None: self.atom_type_embedding_dim = 0
            if self.edges_in_d is None: self.edges_in_d = 0

        if self.example_type in ['lj', 'dw']:
            self.training_mode = 'batch'
            if self.batch_mode_sample_size is None: self.batch_mode_sample_size = 100000


@dataclass
class PathConfig:
    """Configuration for file paths and directories."""

    workspace_dir: str = field(default_factory=lambda: str(Path(__file__).resolve().parent))
    checkpoint_dir: Optional[str] = None

    def __post_init__(self):
        if self.checkpoint_dir is None:
            self.checkpoint_dir = os.path.join(self.workspace_dir, "checkpoints")


class ConfigManager:
    """Centralized configuration management for experiments (includes all configs)."""

    def __init__(self, example_type: str = 'gmm', network_type: str = 'unet', schedule_type: str = 'vp'):

        if example_type == 'gmm':
            self.example_config = GMMConfig()
        elif example_type == 'lj':
            self.example_config = LJConfig()
        elif example_type == 'dw':
            self.example_config = DWConfig()
        else:
            raise ValueError(f"Unknown example type: {example_type}. Must be 'gmm', 'lj', or 'dw'")

        self.experiment_config = ExperimentConfig(example_type=example_type)
        self.simulation_config = SimulationConfig(example_type=example_type, schedule_type=schedule_type)
        self.network_config = NetworkConfig(example_type=example_type, network_type=network_type)
        self.iterative_config = IterativeRefinementConfig()
        self.path_config = PathConfig()

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ConfigManager':
        """Create ConfigManager from dictionary.
        Accepts both current keys ('simulation', 'network') and legacy
        keys ('simulation_config', 'network_config').
        """
        example_type = config_dict.get('example_config', {}).get('example_type', 'gmm')

        network_section = config_dict.get('network') or config_dict.get('network_config', {})
        simulation_section = config_dict.get('simulation') or config_dict.get('simulation_config', {})
        network_type = network_section.get('network_type', 'unet')
        schedule_type = simulation_section.get('schedule_type', 'vp')
        manager = cls(example_type=example_type, network_type=network_type, schedule_type=schedule_type)


        if 'example_config' in config_dict:
            if example_type == 'gmm':
                manager.example_config = GMMConfig(**config_dict['example_config'])
            elif example_type == 'lj':
                manager.example_config = LJConfig(**config_dict['example_config'])
            elif example_type == 'dw':
                manager.example_config = DWConfig(**config_dict['example_config'])


        if 'experiment' in config_dict:
            manager.experiment_config = ExperimentConfig(**config_dict['experiment'])
        if simulation_section:
            manager.simulation_config = SimulationConfig(**simulation_section)
        if 'iterative' in config_dict:
            manager.iterative_config = IterativeRefinementConfig(**config_dict['iterative'])
        if network_section:
            manager.network_config = NetworkConfig(**network_section)
        if 'paths' in config_dict:
            manager.path_config = PathConfig(**config_dict['paths'])

        return manager

    def to_dict(self) -> Dict[str, Any]:
        """Convert ConfigManager to dictionary."""
        config_dict = {
            'example_config': asdict(self.example_config),
            'experiment': asdict(self.experiment_config),
            'simulation': asdict(self.simulation_config),
            'iterative': asdict(self.iterative_config),
            'network': asdict(self.network_config),
            'paths': asdict(self.path_config),
        }

        return config_dict

    def save(self, filepath: str):
        """Save configuration to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        config_dict = self.to_dict()

        json_compatible_dict = _convert_arrays_to_json(config_dict)

        with open(filepath, 'w') as f:
            json.dump(json_compatible_dict, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'ConfigManager':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)


        config_dict = _convert_arrays_from_json(config_dict)
        return cls.from_dict(config_dict)


def get_config(network_type: str = 'unet', example_type: str = 'gmm', schedule_type: str = 'vp') -> ConfigManager:
    return ConfigManager(example_type=example_type, network_type=network_type, schedule_type=schedule_type)

def load_config(filepath: str) -> ConfigManager:
    return ConfigManager.load(filepath)

def _convert_arrays_to_json(obj):
    """Convert numpy/JAX arrays to lists for JSON serialization."""
    if isinstance(obj, dict):
        return {key: _convert_arrays_to_json(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_convert_arrays_to_json(item) for item in obj]
    elif isinstance(obj, (np.ndarray, jnp.ndarray)):
        return obj.tolist()
    else:
        return obj

def _convert_arrays_from_json(obj):
    """Convert lists back to numpy/JAX arrays where appropriate.
    Handles both current and legacy config field names.
    """
    if isinstance(obj, dict):
        converted = {}
        for key, value in obj.items():

            array_like_keys = {

                "cov", "means", "weights",

                "reward_mean", "reward_cov",
            }
            if key in array_like_keys and isinstance(value, list):
                converted[key] = jnp.array(value)
            else:
                converted[key] = _convert_arrays_from_json(value)
        return converted
    elif isinstance(obj, list):
        return [_convert_arrays_from_json(item) for item in obj]
    else:
        return obj
