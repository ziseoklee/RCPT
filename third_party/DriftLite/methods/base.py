from abc import ABC, abstractmethod
from typing import Optional, Tuple
import jax.numpy as jnp

class BaseStrategy(ABC):

    def __init__(self, **kwargs):
        self.name = "Base"
        self.display_name = "Base"

        self.abbrev = "BASE"

    @abstractmethod
    def compute_control(
        self,
        loop_state: dict,
        previous_theta: Optional[jnp.ndarray] = None,
        eval_batch_size: Optional[int] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]]:
        """
        Compute the control drift and potential, optionally returning updated coefficients.
        Returns (control_drift, control_potential, new_coefficients).
        """
        raise NotImplementedError
