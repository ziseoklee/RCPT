"""
Evaluation utilities for the diffusion sampler codebase.

This module provides standardized evaluation metrics for comparing
particle distributions against reference distributions.
"""

import jax
import jax.numpy as jnp
from typing import Dict, Any, Callable, Optional, Tuple


def compute_nll(particles: jnp.ndarray, weights: jnp.ndarray,
                log_density_fn: Callable[[jnp.ndarray], float]) -> float:
    log_densities = jax.vmap(log_density_fn)(particles)
    weighted_log_densities = weights * log_densities
    return -jnp.sum(weighted_log_densities)


@jax.jit
def _rbf_kernel(x: jnp.ndarray, y: jnp.ndarray, sigma: float) -> float:
    return jnp.exp(-jnp.sum((x - y) ** 2) / (2 * sigma ** 2))


def compute_mmd(particles1: jnp.ndarray, weights1: jnp.ndarray,
                particles2: jnp.ndarray, weights2: jnp.ndarray,
                sigma: float = 20.0) -> float:
    K11 = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y, sigma))(particles1))(particles1)
    K22 = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y, sigma))(particles2))(particles2)
    K12 = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y, sigma))(particles2))(particles1)

    term1 = jnp.sum(weights1[:, None] * weights1[None, :] * K11)
    term2 = jnp.sum(weights2[:, None] * weights2[None, :] * K22)
    term3 = 2 * jnp.sum(weights1[:, None] * weights2[None, :] * K12)

    mmd_squared = term1 + term2 - term3
    return jnp.sqrt(jnp.maximum(0.0, mmd_squared))


def compute_mmd_rff(
    particles1: jnp.ndarray,
    weights1: jnp.ndarray,
    particles2: jnp.ndarray,
    weights2: jnp.ndarray,
    sigma: float = 20.0,
    num_features: int = 2048,
    feature_batch_size: int = 1024,
    seed: int = 42,
) -> float:
    """Memory-efficient MMD approximation using Random Fourier Features for RBF kernel.

    Approximates k(x, y) = exp(-||x - y||^2 / (2 sigma^2)) via
    z_w,b(x) = sqrt(2/M) * cos(w^T x + b), with w ~ N(0, I/sigma^2), b ~ U(0, 2pi).

    The squared MMD is approximated by ||E[z(X)] - E[z(Y)]||^2.
    """

    try:
        n1 = int(particles1.shape[0])
    except Exception:
        n1 = 0
    try:
        n2 = int(particles2.shape[0])
    except Exception:
        n2 = 0
    if n1 == 0 or n2 == 0:
        return jnp.nan


    flat1 = particles1.reshape(n1, -1)
    flat2 = particles2.reshape(n2, -1)
    dim = flat1.shape[1]


    weights1 = weights1 / jnp.maximum(jnp.sum(weights1), 1e-12)
    weights2 = weights2 / jnp.maximum(jnp.sum(weights2), 1e-12)


    total_features = int(num_features)
    batch_size = int(min(feature_batch_size, total_features))
    num_batches = (total_features + batch_size - 1) // batch_size

    key = jax.random.PRNGKey(seed)
    accumulated_sum = 0.0

    two_pi = jnp.array(2.0 * jnp.pi)

    for i in range(num_batches):
        k_this = batch_size if (i + 1) * batch_size <= total_features else (total_features - i * batch_size)
        key, sub_w, sub_b = jax.random.split(key, 3)

        w = jax.random.normal(sub_w, (dim, k_this)) / sigma
        b = jax.random.uniform(sub_b, (k_this,), minval=0.0, maxval=two_pi)


        z1 = jnp.cos(flat1 @ w + b)
        z2 = jnp.cos(flat2 @ w + b)


        mu1 = jnp.sum(z1 * weights1[:, None], axis=0)
        mu2 = jnp.sum(z2 * weights2[:, None], axis=0)

        diff = mu1 - mu2
        accumulated_sum = accumulated_sum + jnp.sum(diff * diff)


    mmd_squared_est = (2.0 / float(total_features)) * accumulated_sum
    return jnp.sqrt(jnp.maximum(0.0, mmd_squared_est))


def compute_sliced_wasserstein_distance(particles1: jnp.ndarray, weights1: jnp.ndarray,
                                       particles2: jnp.ndarray, weights2: jnp.ndarray,
                                       n_projections: int = 100, seed: int = 42) -> float:
    key = jax.random.PRNGKey(seed)


    flat_particles1 = particles1.reshape(particles1.shape[0], -1)
    flat_particles2 = particles2.reshape(particles2.shape[0], -1)
    dim = flat_particles1.shape[1]


    key, subkey = jax.random.split(key)
    projections = jax.random.normal(subkey, (n_projections, dim))
    projections = projections / jnp.linalg.norm(projections, axis=1, keepdims=True)

    distances = []

    for i in range(n_projections):
        projection = projections[i]


        proj1 = jnp.dot(flat_particles1, projection)
        proj2 = jnp.dot(flat_particles2, projection)


        w1_dist = wasserstein_1d(proj1, weights1, proj2, weights2)
        distances.append(w1_dist)

    return jnp.mean(jnp.array(distances))


@jax.jit
def wasserstein_1d(samples1: jnp.ndarray, weights1: jnp.ndarray,
                  samples2: jnp.ndarray, weights2: jnp.ndarray) -> float:

    sorted_indices1 = jnp.argsort(samples1)
    sorted_samples1 = samples1[sorted_indices1]
    sorted_weights1 = weights1[sorted_indices1]

    sorted_indices2 = jnp.argsort(samples2)
    sorted_samples2 = samples2[sorted_indices2]
    sorted_weights2 = weights2[sorted_indices2]


    cdf1 = jnp.cumsum(sorted_weights1)
    cdf2 = jnp.cumsum(sorted_weights2)


    all_samples = jnp.concatenate([sorted_samples1, sorted_samples2])
    all_samples = jnp.sort(all_samples)


    def evaluate_cdf(sorted_samples, cdf_values, eval_points):

        indices = jnp.searchsorted(sorted_samples, eval_points, side='right')
        indices = jnp.clip(indices, 0, len(cdf_values) - 1)

        cdf_at_points = jnp.where(indices == 0,
                                 jnp.where(eval_points < sorted_samples[0], 0.0, cdf_values[0]),
                                 cdf_values[indices])
        return cdf_at_points

    cdf1_eval = evaluate_cdf(sorted_samples1, cdf1, all_samples)
    cdf2_eval = evaluate_cdf(sorted_samples2, cdf2, all_samples)


    cdf_diff = jnp.abs(cdf1_eval - cdf2_eval)


    if len(all_samples) > 1:
        dx = all_samples[1:] - all_samples[:-1]
        y_avg = (cdf_diff[1:] + cdf_diff[:-1]) / 2.0
        return jnp.sum(dx * y_avg)
    else:
        return 0.0


def compute_moment_differences(particles1: jnp.ndarray, weights1: jnp.ndarray,
                             particles2: jnp.ndarray, weights2: jnp.ndarray) -> Dict[str, float]:

    flat_particles1 = particles1.reshape(particles1.shape[0], -1)
    flat_particles2 = particles2.reshape(particles2.shape[0], -1)


    mean1 = jnp.average(flat_particles1, weights=weights1, axis=0)
    mean2 = jnp.average(flat_particles2, weights=weights2, axis=0)


    cov1 = jnp.cov(flat_particles1.T, aweights=weights1)
    cov2 = jnp.cov(flat_particles2.T, aweights=weights2)

    cov1 = jnp.atleast_2d(cov1)
    cov2 = jnp.atleast_2d(cov2)


    mean_l2 = jnp.linalg.norm(mean1 - mean2)
    cov_frobenius = jnp.linalg.norm(cov1 - cov2, ord='fro')

    return {
        'mean_l2': float(mean_l2),
        'cov_frobenius': float(cov_frobenius),
        'mean1': mean1,
        'mean2': mean2,
        'cov1': cov1,
        'cov2': cov2
    }


def compute_all_metrics(
    particles: jnp.ndarray,
    weights: jnp.ndarray,
    reference_particles: jnp.ndarray,
    reference_weights: jnp.ndarray,
    target_log_density_fn: Callable[[jnp.ndarray], float],
    sigma_mmd: float = 20.0,
    n_projections: int = 100,
    seed: int = 42,
    mmd_method: str = 'legacy',
    rff_num_features: int = 2048,
    rff_batch_size: int = 1024,
) -> Dict[str, Any]:

    nll = compute_nll(particles, weights, target_log_density_fn)
    if mmd_method == 'legacy':
        mmd = compute_mmd(particles, weights, reference_particles, reference_weights, sigma_mmd)
    elif mmd_method == 'rff':
        mmd = compute_mmd_rff(
            particles, weights, reference_particles, reference_weights,
            sigma=sigma_mmd, num_features=rff_num_features,
            feature_batch_size=rff_batch_size, seed=seed,
        )
    else:
        raise ValueError(f"Unknown mmd_method: {mmd_method}")
    swd = compute_sliced_wasserstein_distance(
        particles, weights, reference_particles, reference_weights, n_projections, seed
    )


    moment_diffs = compute_moment_differences(particles, weights, reference_particles, reference_weights)


    metrics = {
        'nll': float(nll),
        'mmd': float(mmd),
        'swd': float(swd),
        'num_particles': len(particles),
        **moment_diffs
    }

    return metrics


class EvaluationManager:
    """Manager class for comprehensive evaluation of particle methods."""

    def __init__(self, example, experiment_config, seed: int = 42,
                 mmd_method: Optional[str] = None,
                 mmd_rff_num_features: Optional[int] = None,
                 mmd_rff_batch_size: Optional[int] = None):
        self.target_log_density_fn = example.log_q0_density
        self.sigma_mmd = experiment_config.sigma_mmd
        self.n_projections = experiment_config.n_projections_swd
        self.seed = seed


        self.mmd_method = (
            mmd_method if mmd_method is not None else getattr(experiment_config, 'mmd_method', 'legacy')
        )
        self.rff_num_features = (
            int(mmd_rff_num_features) if mmd_rff_num_features is not None else int(getattr(experiment_config, 'mmd_rff_num_features', 2048))
        )
        self.rff_batch_size = (
            int(mmd_rff_batch_size) if mmd_rff_batch_size is not None else int(getattr(experiment_config, 'mmd_rff_batch_size', 1024))
        )

    def evaluate_all_methods(self, results: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, float]], float]:
        if 'Analytical Reference' not in results:
            raise ValueError("Results must contain 'Analytical Reference' for comparison")

        reference_data = results['Analytical Reference']
        if isinstance(reference_data[0], tuple):

            reference_particles = reference_data[0][0]
            reference_weights = reference_data[1]
        else:
            reference_particles, reference_weights = reference_data

        reference_nll = float(compute_nll(reference_particles, reference_weights, self.target_log_density_fn))
        all_metrics = {}
        for method_name, (particles, weights) in results.items():
            if method_name == 'Analytical Reference':
                continue

            try:
                num_particles = int(particles.shape[0])
            except Exception:
                num_particles = len(particles) if particles is not None else 0
            if num_particles == 0:
                print(f"Skipping evaluation for '{method_name}': no valid particles.")
                continue
            metrics = compute_all_metrics(
                particles, weights, reference_particles, reference_weights,
                self.target_log_density_fn, self.sigma_mmd, self.n_projections, self.seed,
                mmd_method=self.mmd_method,
                rff_num_features=self.rff_num_features,
                rff_batch_size=self.rff_batch_size,
            )
            metrics['nll_diff'] = float(metrics['nll']) - reference_nll
            all_metrics[method_name] = metrics
        return all_metrics, reference_nll

    def evaluate_iterative_results(self, iterative_results: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
        all_iteration_metrics = {}
        all_reference_nlls = {}
        for strategy_name, results in iterative_results.items():
            reference_samples = results['analytical_samples']
            reference_weights = jnp.ones(len(reference_samples)) / len(reference_samples)
            reference_nll = float(compute_nll(reference_samples, reference_weights, self.target_log_density_fn))
            iteration_metrics = {}
            for iter_name, particles in results['particle_histories'].items():
                weights = results['weight_histories'][iter_name]
                metrics = compute_all_metrics(
                    particles, weights, reference_samples, reference_weights,
                    self.target_log_density_fn, self.sigma_mmd, self.n_projections, self.seed,
                    mmd_method=self.mmd_method,
                    rff_num_features=self.rff_num_features,
                    rff_batch_size=self.rff_batch_size,
                )
                metrics['nll_diff'] = float(metrics['nll']) - reference_nll
                iteration_metrics[iter_name] = metrics
            all_iteration_metrics[strategy_name] = iteration_metrics
            all_reference_nlls[strategy_name] = reference_nll
        return all_iteration_metrics, all_reference_nlls
