import jax
import jax.numpy as jnp

from .base import BaseStrategy


class VarianceControlGuidanceStrategy(BaseStrategy):
    """Variance control guidance (VCG): optimal control for variance minimization."""

    def __init__(self, vector_basis_functions, regularization: float = 1e-6):
        super().__init__()
        self.name = "variance_control_guidance"
        self.abbrev = "VCG"
        self.display_name = "Variance Control Guidance (VCG)"
        self.num_basis = len(vector_basis_functions)
        self.vector_basis = vector_basis_functions
        self.regularization = regularization
        self.last_control_diagnostics = None

    def _fit_coefficients(self, h_centered, g_t_centered, weights):
        """Fit the coefficient update; subclasses may calibrate this update."""
        solve_dtype = jnp.float64
        h64 = h_centered.astype(solve_dtype)
        g64 = g_t_centered.astype(solve_dtype)
        w64 = weights.astype(solve_dtype)
        covariance_matrix = jnp.einsum("i,ij,ik->jk", w64, h64, h64)
        cross_terms = -jnp.einsum("i,i,ij->j", w64, g64, h64)
        coefficients = jnp.linalg.solve(
            covariance_matrix + self.regularization * jnp.eye(self.num_basis, dtype=solve_dtype),
            cross_terms,
        )
        self.last_control_diagnostics = {
            "alpha": jnp.asarray(1.0), "H_hat": jnp.asarray(0.0), "P_hat": jnp.asarray(0.0),
            "loo_residual": jnp.sum(w64 * (g64 + h64 @ coefficients) ** 2),
            "effective_rank": jnp.linalg.matrix_rank(h64), "max_leverage": jnp.asarray(0.0),
            "fallback_event": jnp.asarray(0),
        }
        return coefficients.astype(h_centered.dtype)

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
        vector_funcs, vector_divs = [], []
        for i in range(self.num_basis):
            basis = self.vector_basis[i]
            if basis["time_dependent"]:
                if basis["name"] == "score":
                    funcs = precomputed_values["score_vals"]
                else:
                    funcs = self._vmap_in_chunks(
                        basis["func"], s, particles, time_dependent=True, eval_batch_size=eval_batch_size
                    )
                divs = self._vmap_in_chunks(
                    basis["div"], s, particles, time_dependent=True, eval_batch_size=eval_batch_size
                )
            else:
                if basis["name"] == "reward_gradient":
                    funcs = precomputed_values["reward_grad_vals"]
                    divs = precomputed_values["reward_lap_vals"]
                else:
                    funcs = self._vmap_in_chunks(
                        basis["func"], s, particles, time_dependent=False, eval_batch_size=eval_batch_size
                    )
                    divs = self._vmap_in_chunks(
                        basis["div"], s, particles, time_dependent=False, eval_batch_size=eval_batch_size
                    )
            vector_funcs.append(funcs)
            vector_divs.append(divs)

        return jnp.stack(vector_funcs, axis=1), jnp.stack(vector_divs, axis=1)

    def compute_control(self, loop_state, previous_theta=None, eval_batch_size: int = None):
        t, particles, weights = loop_state["t"], loop_state["particles"], loop_state["weights"]
        log_q_gradient = loop_state["log_q_gradient"]
        g_t_vals = loop_state["g_t_vals"]

        vector_funcs, vector_divs = self._evaluate_basis(t, particles, loop_state, eval_batch_size)

        h_values_per_basis = jnp.einsum("i...,ik...->ik", log_q_gradient, vector_funcs) + vector_divs

        if previous_theta is not None:
            h_prev = jnp.einsum("ik,k->i", h_values_per_basis, previous_theta)
            g_t_vals += h_prev

        g_t_centered = g_t_vals - jnp.sum(weights * g_t_vals)

        h_centered = h_values_per_basis - jnp.sum(weights[:, None] * h_values_per_basis, axis=0)[None, :]

        new_coefficients = self._fit_coefficients(h_centered, g_t_centered, weights)

        total_coefficients = new_coefficients + (previous_theta if previous_theta is not None else 0)
        control_drift = jnp.einsum("k,ik...->i...", total_coefficients, vector_funcs)
        control_potential = jnp.einsum("ik,k->i", h_values_per_basis, total_coefficients)

        return control_drift, control_potential, new_coefficients
