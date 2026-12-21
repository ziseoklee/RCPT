import jax
import jax.numpy as jnp
from jax import random

def hutchinson_trace_estimator_varying(score_fn, s, x, base_key, num_samples=1):
    """
    Hutchinson trace estimator with varying random vectors based on input.
    Uses the identity: tr(∇f) ≈ E[z^T ∇(f^T z)] where z varies per evaluation.
    Args:
        score_fn: The score function f(s, x)
        s: Time parameter
        x: Input vector
        base_key: Base random key for generating reproducible but varying vectors
        num_samples: Number of random samples for estimation
    Returns:
        Approximate trace of the Jacobian (divergence of score function)
    """
    s_arr = jnp.atleast_1d(s).astype(jnp.float32)
    x_flat = x.flatten().astype(jnp.float32)


    s_pseudo_hash = jnp.sum(s_arr * jnp.arange(1, len(s_arr) + 1) * 1234567)
    x_pseudo_hash = jnp.sum(x_flat * jnp.arange(1, len(x_flat) + 1) * 7654321)


    combined_hash = (s_pseudo_hash + x_pseudo_hash * 12345) % (2**31)
    input_seed = jnp.array(combined_hash, dtype=jnp.uint32)


    eval_key = random.fold_in(base_key, input_seed)

    def single_sample(subkey):

        z = random.rademacher(subkey, x.shape, dtype=x.dtype)


        _, jvp_val = jax.jvp(lambda x_inner: score_fn(s, x_inner), (x,), (z,))
        return jnp.vdot(z, jvp_val)


    subkeys = random.split(eval_key, num_samples)


    estimates = jax.vmap(single_sample)(subkeys)
    return jnp.mean(estimates)


def divergence_via_jvp_exact(score_fn, s, x):
    """
    Exact divergence computation using forward-mode Jacobian.

    Computes trace(J_f(x)) via jax.jacfwd on a flattened version of the score.
    This forms the full Jacobian for the (typically moderate) GMM dimensions,
    which XLA can parallelize efficiently across coordinates.
    """
    x = jnp.asarray(x)
    x_shape = x.shape
    x_flat = x.reshape(-1)

    def score_flat(x_flat_inner):
        x_inner = x_flat_inner.reshape(x_shape)
        return score_fn(s, x_inner).reshape(-1)

    jac = jax.jacfwd(score_flat)(x_flat)
    return jnp.trace(jac)
