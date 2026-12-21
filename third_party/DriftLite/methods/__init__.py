from .base import BaseStrategy
from .guidance import GuidanceStrategy
from .energy_control_guidance import EnergyControlGuidanceStrategy
from .variance_control_guidance import VarianceControlGuidanceStrategy
from .rcpt import RCPTVarianceControlGuidanceStrategy
from .neural_control_guidance import NeuralControlGuidanceStrategy
from .scalar_basis import get_scalar_basis_functions
from .vector_basis import get_vector_basis_functions

def get_strategy(strategy_name, example, simulation_config, experiment_config, **kwargs):
    if strategy_name == "guidance":
        return GuidanceStrategy()
    elif strategy_name == "energy_control_guidance":
        return EnergyControlGuidanceStrategy(
            scalar_basis_functions=get_scalar_basis_functions(example, simulation_config, experiment_config),
            regularization=simulation_config.regularization
        )
    elif strategy_name == "variance_control_guidance":
        return VarianceControlGuidanceStrategy(
            vector_basis_functions=get_vector_basis_functions(example, simulation_config, experiment_config),
            regularization=simulation_config.regularization
        )
    elif strategy_name == "rcpt":
        return RCPTVarianceControlGuidanceStrategy(
            vector_basis_functions=get_vector_basis_functions(example, simulation_config, experiment_config),
            regularization=simulation_config.regularization,
            leverage_floor=kwargs.pop("leverage_floor", 1e-3),
            alpha_epsilon=kwargs.pop("alpha_epsilon", 1e-12),
            coefficient_clip=kwargs.pop("coefficient_clip", None),
        )
    elif strategy_name == "neural_control_guidance":
        return NeuralControlGuidanceStrategy(
            input_dim=example.dim,
            regularization=simulation_config.regularization,
            **kwargs
        )
    else:
        raise ValueError(
            f"Unknown strategy_name: {strategy_name}. "
            "Expected one of: guidance, energy_control_guidance, variance_control_guidance, neural_control_guidance."
        )
    
__all__ = [
    "BaseStrategy",
    "GuidanceStrategy",
    "EnergyControlGuidanceStrategy",
    "VarianceControlGuidanceStrategy",
    "RCPTVarianceControlGuidanceStrategy",
    "NeuralControlGuidanceStrategy",
    "get_strategy",
] 
