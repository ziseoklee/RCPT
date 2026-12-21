import jax
import jax.numpy as jnp
from jax import grad
from jax import random
from .utils import hutchinson_trace_estimator_varying, divergence_via_jvp_exact


def generate_random_unit_vector(dim, seed=42):
    """Generates a random unit vector from the unit sphere."""
    key = jax.random.PRNGKey(seed)
    vec = jax.random.normal(key, (dim,))
    return vec / jnp.linalg.norm(vec)

def get_scalar_basis_functions(
    example,
    simulation_config,
    experiment_config,
    random_seed=42
):
    dim = example.get_total_dimension()
    score = example.score

    @jax.jit
    def quadratic(x):
        x_flat = jnp.ravel(x)
        return 0.5 * jnp.sum(x_flat**2)

    @jax.jit
    def quadratic_grad(x):
        return x

    @jax.jit
    def quadratic_lap(_):
        """Laplacian of quadratic: ΔA(x) = d."""
        return dim

    SCALAR_BASIS_FUNCTIONS = []

    if experiment_config.mode == "quadratic":
        SCALAR_BASIS_FUNCTIONS.append({
            "name": "reward",
            "func": example.reward_fn,
            "grad": example.reward_grad,
            "lap": example.reward_lap,
            "time_dependent": False,
        })

    SCALAR_BASIS_FUNCTIONS.append({
        "name": "quadratic",
        "func": quadratic,
        "grad": quadratic_grad,
        "lap": quadratic_lap,
        "time_dependent": False,
    })

    if simulation_config.use_potential:
        if simulation_config.use_hutchinson:
            base_key = random.PRNGKey(random_seed)
            def score_div_hutchinson(s, x):
                return hutchinson_trace_estimator_varying(score, s, x, base_key, simulation_config.num_hutchinson_samples)
            score_div = jax.jit(score_div_hutchinson)
        else:

            score_div = jax.jit(lambda s, x: divergence_via_jvp_exact(score, s, x))

        SCALAR_BASIS_FUNCTIONS.append({
            "name": "potential",
            "func": example.log_pt_density,
            "grad": score,
            "lap": score_div,
            "time_dependent": True,
        })

    if simulation_config.use_score_norm:
        @jax.jit
        def score_norm(s, x):
            """Score norm pot: ||∇log pₛ(x)||."""
            return jnp.linalg.norm(score(s, x))

        score_norm_grad = jax.jit(grad(score_norm, argnums=1))

        if simulation_config.use_hutchinson:
            base_key = random.PRNGKey(random_seed)

            def score_norm_lap_hutchinson(s, x):
                return hutchinson_trace_estimator_varying(score_norm_grad, s, x, base_key, simulation_config.num_hutchinson_samples)

            score_norm_lap = jax.jit(score_norm_lap_hutchinson)
        else:

            score_norm_lap = jax.jit(lambda s, x: divergence_via_jvp_exact(score_norm_grad, s, x))

        SCALAR_BASIS_FUNCTIONS.append({
            "name": "score_norm",
            "func": score_norm,
            "grad": score_norm_grad,
            "lap": score_norm_lap,
            "time_dependent": True,
        })

    if simulation_config.use_score_dot_xi:
        key = jax.random.PRNGKey(random_seed)
        keys = jax.random.split(key, simulation_config.num_xi)

        xis = []
        for i in range(simulation_config.num_xi):
            xi = jax.random.rademacher(keys[i], (dim,))
            xis.append(xi)

        if simulation_config.use_hutchinson:
            base_key = random.PRNGKey(random_seed + 1000)

        for i, xi in enumerate(xis):
            def make_score_dot_xi_functions(xi_fixed, idx):
                @jax.jit
                def score_dot_xi(s, x):
                    return jnp.dot(score(s, x), xi_fixed)

                score_dot_xi_grad = jax.jit(grad(score_dot_xi, argnums=1))

                if simulation_config.use_hutchinson:
                    xi_base_key = random.fold_in(base_key, idx)

                    def score_dot_xi_lap_hutchinson(s, x):
                        return hutchinson_trace_estimator_varying(score_dot_xi_grad, s, x, xi_base_key, simulation_config.num_hutchinson_samples)

                    score_dot_xi_lap = jax.jit(score_dot_xi_lap_hutchinson)
                else:

                    score_dot_xi_lap = jax.jit(lambda s, x: divergence_via_jvp_exact(score_dot_xi_grad, s, x))

                return score_dot_xi, score_dot_xi_grad, score_dot_xi_lap

            temp, temp_grad, temp_lap = make_score_dot_xi_functions(xi, i)

            SCALAR_BASIS_FUNCTIONS.append({
                "name": f"score_dot_xi_{i}",
                "func": temp,
                "grad": temp_grad,
                "lap": temp_lap,
                "time_dependent": True,
            })

    return SCALAR_BASIS_FUNCTIONS
