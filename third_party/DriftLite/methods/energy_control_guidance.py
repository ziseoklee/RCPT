import jax
import jax.numpy as jnp

from .base import BaseStrategy


class EnergyControlGuidanceStrategy(BaseStrategy):
    """Energy control guidance (ECG): optimal control for energy minimization."""

    def __init__(self, scalar_basis_functions, regularization: float = 1e-6):
        super().__init__()
        self.name = "energy_control_guidance"
        self.abbrev = "ECG"
        self.display_name = "Energy Control Guidance (ECG)"
        self.num_basis = len(scalar_basis_functions)
        self.scalar_basis = scalar_basis_functions
        self.regularization = regularization

    def _vmap_in_chunks(self, func, s, particles, time_dependent: bool, eval_batch_size: int = None):
        n = particles.shape[0]


        if eval_batch_size is None or eval_batch_size >= n:
            if time_dependent:
                return jax.vmap(func, in_axes=(None, 0))(s, particles)
            else:
                return jax.vmap(func)(particles)


        batch_size = int(eval_batch_size)
        if batch_size <= 0:
            raise ValueError("eval_batch_size must be a positive integer when provided.")

        if time_dependent:
            vmapped = jax.vmap(func, in_axes=(None, 0))
        else:
            vmapped = jax.vmap(func)

        outputs = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = particles[start:end]
            outputs.append(vmapped(s, chunk) if time_dependent else vmapped(chunk))

        return jnp.concatenate(outputs, axis=0)

    def _evaluate_basis(self, s, particles, precomputed_values, eval_batch_size: int = None):
        scalar_vals, scalar_grads, scalar_laps = [], [], []
        for i in range(self.num_basis):
            basis = self.scalar_basis[i]
            if basis["time_dependent"]:
                vals = self._vmap_in_chunks(
                    basis["func"], s, particles, time_dependent=True, eval_batch_size=eval_batch_size
                )

                if basis["name"] == "potential":
                    grads = precomputed_values["score_vals"]
                else:
                    grads = self._vmap_in_chunks(
                        basis["grad"], s, particles, time_dependent=True, eval_batch_size=eval_batch_size
                    )
                laps = self._vmap_in_chunks(
                    basis["lap"], s, particles, time_dependent=True, eval_batch_size=eval_batch_size
                )
            else:
                if basis["name"] == "quadratic":
                    vals = precomputed_values["reward_vals"]
                    grads = precomputed_values["reward_grad_vals"]
                    laps = precomputed_values["reward_lap_vals"]
                else:
                    vals = self._vmap_in_chunks(
                        basis["func"], s, particles, time_dependent=False, eval_batch_size=eval_batch_size
                    )
                    grads = self._vmap_in_chunks(
                        basis["grad"], s, particles, time_dependent=False, eval_batch_size=eval_batch_size
                    )
                    laps = self._vmap_in_chunks(
                        basis["lap"], s, particles, time_dependent=False, eval_batch_size=eval_batch_size
                    )
            scalar_vals.append(vals)
            scalar_grads.append(grads)
            scalar_laps.append(laps)

        return (
            jnp.stack(scalar_vals, axis=1),
            jnp.stack(scalar_grads, axis=1),
            jnp.stack(scalar_laps, axis=1),
        )

    def compute_control(self, loop_state, previous_theta=None, eval_batch_size: int = None):
        t, particles, weights = loop_state["t"], loop_state["particles"], loop_state["weights"]
        log_q_gradient = loop_state["log_q_gradient"]
        g_t_vals = loop_state["g_t_vals"]

        scalar_vals, scalar_grads, scalar_laps = self._evaluate_basis(t, particles, loop_state, eval_batch_size)

        if previous_theta is not None:
            b_previous = jnp.einsum("k,ik...->i...", previous_theta, scalar_grads)
            div_b_previous = jnp.einsum("k,ik->i", previous_theta, scalar_laps)
            g_t_vals += jnp.einsum("i...,i...->i", log_q_gradient, b_previous) + div_b_previous

        g_t_centered = g_t_vals - jnp.sum(weights * g_t_vals)

        gram_matrix = jnp.einsum("i,ik...,ij...->kj", weights, scalar_grads, scalar_grads)
        rhs_vector = jnp.einsum("i,i,ik->k", weights, g_t_centered, scalar_vals)


        new_coefficients = jnp.linalg.solve(
            gram_matrix + self.regularization * jnp.eye(self.num_basis),
            rhs_vector,
        )

        total_coefficients = new_coefficients + (previous_theta if previous_theta is not None else 0)

        control_drift = jnp.einsum("k,ik...->i...", total_coefficients, scalar_grads)
        div_control_drift = jnp.einsum("k,ik->i", total_coefficients, scalar_laps)
        control_potential = jnp.einsum("i...,i...->i", log_q_gradient, control_drift) + div_control_drift

        return control_drift, control_potential, new_coefficients
