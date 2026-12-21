import jax
from jax import random
from .utils import hutchinson_trace_estimator_varying, divergence_via_jvp_exact

def get_vector_basis_functions(
    example,
    simulation_config,
    experiment_config,
    random_seed=42
):
    dim = example.get_total_dimension()
    score = example.score

    @jax.jit
    def quadratic_grad(x):
        return x

    @jax.jit
    def quadratic_lap(x):
        return dim

    if simulation_config.use_hutchinson:
        base_key = random.PRNGKey(random_seed)
        def score_div_hutchinson(s, x):
            return hutchinson_trace_estimator_varying(score, s, x, base_key, simulation_config.num_hutchinson_samples)
        score_div = jax.jit(score_div_hutchinson)
    else:

        score_div = jax.jit(lambda s, x: divergence_via_jvp_exact(score, s, x))

    VECTOR_BASIS_FUNCTIONS = []

    if experiment_config.mode == "quadratic":
        VECTOR_BASIS_FUNCTIONS.append({
            "name": "reward_gradient",
            "func": example.reward_grad,
            "div": example.reward_lap,
            "time_dependent": False,
        })

    VECTOR_BASIS_FUNCTIONS.extend([
        {
            "name": "identity",
            "func": quadratic_grad,
            "div": quadratic_lap,
            "time_dependent": False,
        },
        {
            "name": "score",
            "func": score,
            "div": score_div,
            "time_dependent": True,
        }
    ])

    return VECTOR_BASIS_FUNCTIONS
