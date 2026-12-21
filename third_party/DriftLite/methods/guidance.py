from .base import BaseStrategy
import jax.numpy as jnp


class GuidanceStrategy(BaseStrategy):
    """Uncontrolled guidance (baseline): zero control drift/potential."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "guidance"
        self.abbrev = "G"
        self.display_name = "Guidance (G)"

    def compute_control(self, loop_state, previous_theta=None, eval_batch_size=None):
        particles = loop_state["particles"]

        control_potential = jnp.zeros(particles.shape[0])
        control_drift = jnp.zeros_like(particles)
        new_coefficients = None

        return control_drift, control_potential, new_coefficients

