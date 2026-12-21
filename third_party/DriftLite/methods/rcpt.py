"""RCPT finite-particle calibration for DriftLite quadratic proposal systems."""

from __future__ import annotations

import jax.numpy as jnp

from .variance_control_guidance import VarianceControlGuidanceStrategy


class RCPTVarianceControlGuidanceStrategy(VarianceControlGuidanceStrategy):
    """Apply weighted ridge LOO risk calibration to each VCG update."""

    def __init__(self, vector_basis_functions, regularization: float = 1e-6, leverage_floor: float = 1e-3, alpha_epsilon: float = 1e-12, coefficient_clip=None):
        super().__init__(vector_basis_functions, regularization=regularization)
        self.name = "rcpt"
        self.abbrev = "RCPT"
        self.display_name = "RCPT"
        self.leverage_floor = leverage_floor
        self.alpha_epsilon = alpha_epsilon
        self.coefficient_clip = coefficient_clip

    def _fit_coefficients(self, h_centered, g_t_centered, weights):
        dtype = jnp.float64
        a = h_centered.astype(dtype)
        g = g_t_centered.astype(dtype)
        w = (weights / jnp.sum(weights)).astype(dtype)
        covariance = jnp.einsum("i,ij,ik->jk", w, a, a)
        regularized = covariance + self.regularization * jnp.eye(a.shape[1], dtype=dtype)
        cross = jnp.einsum("i,i,ij->j", w, g, a)
        uncalibrated = -jnp.linalg.solve(regularized, cross)
        x = jnp.sqrt(w)[:, None] * a
        inverse = jnp.linalg.pinv(regularized)
        leverage = jnp.clip(jnp.sum((x @ inverse) * x, axis=1), 0.0, 1.0)
        residual = g + a @ uncalibrated
        loo = residual / jnp.maximum(1.0 - leverage, self.leverage_floor)
        sigma2 = jnp.sum(w * loo**2)
        effective_rank = jnp.trace(covariance @ inverse)
        n_eff = 1.0 / jnp.sum(w**2)
        penalty = sigma2 * effective_rank / n_eff
        headroom = jnp.maximum(uncalibrated @ covariance @ uncalibrated - penalty, 0.0)
        alpha = jnp.clip(headroom / (headroom + penalty + self.alpha_epsilon), 0.0, 1.0)
        coefficients = alpha * uncalibrated
        clipped = jnp.asarray(0)
        if self.coefficient_clip is not None:
            clipped_coefficients = jnp.clip(coefficients, -self.coefficient_clip, self.coefficient_clip)
            clipped = jnp.any(clipped_coefficients != coefficients).astype(jnp.int32)
            coefficients = clipped_coefficients
        selected = g + a @ coefficients
        selected -= jnp.sum(w * selected)
        selected_variance = jnp.sum(w * selected**2)
        anchor_variance = jnp.sum(w * g**2)
        invalid = jnp.any(~jnp.isfinite(coefficients)) | (~jnp.isfinite(selected_variance)) | (selected_variance > anchor_variance + 1e-8 * jnp.maximum(anchor_variance, 1.0))
        coefficients = jnp.where(invalid, jnp.zeros_like(coefficients), coefficients)
        self.last_control_diagnostics = {
            "anchor_residual": anchor_variance, "selected_training_residual": jnp.where(invalid, anchor_variance, selected_variance),
            "loo_residual": sigma2, "H_hat": headroom, "P_hat": penalty, "alpha": alpha,
            "effective_rank": effective_rank, "regression_effective_count": n_eff,
            "max_leverage": jnp.max(leverage), "coefficient_norm": jnp.linalg.norm(coefficients),
            "clip_event": clipped, "fallback_event": invalid.astype(jnp.int32),
        }
        return coefficients.astype(h_centered.dtype)
