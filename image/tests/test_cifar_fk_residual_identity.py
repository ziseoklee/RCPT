"""Independent analytic regression tests for the CIFAR FK response."""

from __future__ import annotations

import math

import torch

from image.dlsm_rcpt.geometry import (
    VESchedule,
    classifier_residual_geometry,
    classifier_residual_geometry_legacy,
)


DTYPE = torch.float64


class ExactBinaryGaussianClassifier(torch.nn.Module):
    """Two exact Gaussian-class logits embedded in the ten-class interface."""

    def __init__(self, *, mu: float, base_variance: float):
        super().__init__()
        self.mu = float(mu)
        self.base_variance = float(base_variance)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)[:, 0]
        variance = self.base_variance + sigma.square()
        plus = -(flat - self.mu).square() / (2.0 * variance)
        minus = -(flat + self.mu).square() / (2.0 * variance)
        logits = torch.full(
            (x.shape[0], 10),
            -torch.inf,
            dtype=x.dtype,
            device=x.device,
        )
        logits[:, 0] = plus
        logits[:, 1] = minus
        return logits


def binary_terms(
    x: torch.Tensor,
    *,
    mu: float,
    variance: torch.Tensor,
    diffusion_squared: torch.Tensor,
) -> dict[str, torch.Tensor]:
    probability = torch.sigmoid(2.0 * mu * x / variance)
    base_score = (
        -x + mu * torch.tanh(mu * x / variance)
    ) / variance
    classifier_score = 2.0 * mu * (1.0 - probability) / variance
    classifier_laplacian = (
        -4.0
        * mu**2
        * probability
        * (1.0 - probability)
        / variance.square()
    )
    classifier_dt = (
        -2.0
        * mu
        * x
        * diffusion_squared
        * (1.0 - probability)
        / variance.square()
    )
    printed = (
        -classifier_dt
        + 0.5
        * diffusion_squared
        * (classifier_laplacian + classifier_score.square())
    )
    cross = diffusion_squared * base_score * classifier_score
    return {
        "probability": probability,
        "base_score": base_score,
        "classifier_score": classifier_score,
        "classifier_laplacian": classifier_laplacian,
        "classifier_dt": classifier_dt,
        "printed": printed,
        "cross": cross,
        "corrected": printed + cross,
    }


def direct_fk_rate(
    x_value: float,
    t_value: float,
    *,
    mu: float,
    base_variance: float,
    diffusion_squared: float,
    guidance_scale: float,
    generator: str,
) -> torch.Tensor:
    """Differentiate the explicit target density and generator independently."""
    x = torch.tensor(x_value, dtype=DTYPE, requires_grad=True)
    t = torch.tensor(t_value, dtype=DTYPE, requires_grad=True)
    variance = base_variance + diffusion_squared * t

    plus = torch.exp(-(x - mu) ** 2 / (2.0 * variance))
    minus = torch.exp(-(x + mu) ** 2 / (2.0 * variance))
    log_q = torch.log(plus + minus) - 0.5 * torch.log(
        2.0 * math.pi * variance
    ) - math.log(2.0)
    log_h = torch.log(plus) - torch.log(plus + minus)
    log_target = log_q + log_h

    base_score = torch.autograd.grad(
        log_q, x, create_graph=True, retain_graph=True
    )[0]
    classifier_score = torch.autograd.grad(
        log_h, x, create_graph=True, retain_graph=True
    )[0]
    target_score = torch.autograd.grad(
        log_target, x, create_graph=True, retain_graph=True
    )[0]
    d_tau_log_target = -torch.autograd.grad(
        log_target, t, create_graph=True, retain_graph=True
    )[0]

    if generator == "pf":
        drift = (
            0.5
            * diffusion_squared
            * (base_score + guidance_scale * classifier_score)
        )
        covariance = 0.0
    elif generator == "sde":
        drift = (
            diffusion_squared
            * (base_score + guidance_scale * classifier_score)
        )
        covariance = diffusion_squared
    else:
        raise ValueError(generator)

    divergence = torch.autograd.grad(
        drift, x, create_graph=True, retain_graph=True
    )[0]
    target_laplacian = torch.autograd.grad(
        target_score, x, create_graph=True, retain_graph=True
    )[0]
    return (
        d_tau_log_target
        + divergence
        + drift * target_score
        - 0.5 * covariance * target_laplacian
        - 0.5 * covariance * target_score.square()
    )


def test_review_reference_values_and_centering_failure() -> None:
    x = torch.tensor([-1.0, 1.0, 2.0], dtype=DTYPE)
    values = binary_terms(
        x,
        mu=1.0,
        variance=torch.full_like(x, 2.0),
        diffusion_squared=torch.ones_like(x),
    )
    expected = torch.tensor(
        [-0.19661193324148185, 0.07232948812851325, 0.07381079762966991],
        dtype=DTYPE,
    )
    torch.testing.assert_close(values["printed"], expected, rtol=0, atol=2e-15)
    torch.testing.assert_close(
        values["corrected"], torch.zeros_like(x), rtol=0, atol=2e-15
    )
    centered = values["printed"] - values["printed"].mean()
    assert float(centered.square().mean()) > 1e-3


def test_direct_generators_and_guidance_scale_formulas() -> None:
    mu = 1.0
    base_variance = 1.0
    diffusion_squared = 1.0
    t_value = 1.0
    variance = torch.tensor(2.0, dtype=DTYPE)
    for x_value in (-2.0, -1.0, 0.25, 1.0, 2.0):
        x = torch.tensor(x_value, dtype=DTYPE)
        terms = binary_terms(
            x,
            mu=mu,
            variance=variance,
            diffusion_squared=torch.tensor(diffusion_squared, dtype=DTYPE),
        )
        ac = 0.5 * diffusion_squared * (
            terms["classifier_laplacian"]
            + (terms["base_score"] + terms["classifier_score"])
            * terms["classifier_score"]
        )
        for generator in ("pf", "sde"):
            unit = direct_fk_rate(
                x_value,
                t_value,
                mu=mu,
                base_variance=base_variance,
                diffusion_squared=diffusion_squared,
                guidance_scale=1.0,
                generator=generator,
            )
            torch.testing.assert_close(
                unit, torch.zeros_like(unit), rtol=0, atol=2e-14
            )
        gamma = 1.5
        pf = direct_fk_rate(
            x_value,
            t_value,
            mu=mu,
            base_variance=base_variance,
            diffusion_squared=diffusion_squared,
            guidance_scale=gamma,
            generator="pf",
        )
        sde = direct_fk_rate(
            x_value,
            t_value,
            mu=mu,
            base_variance=base_variance,
            diffusion_squared=diffusion_squared,
            guidance_scale=gamma,
            generator="sde",
        )
        torch.testing.assert_close(
            pf, (gamma - 1.0) * ac, rtol=0, atol=2e-14
        )
        torch.testing.assert_close(
            sde, 2.0 * (gamma - 1.0) * ac, rtol=0, atol=2e-14
        )


def test_production_helper_with_exact_injected_model() -> None:
    schedule = VESchedule(sigma_min=0.5, sigma_max=2.0)
    classifier = ExactBinaryGaussianClassifier(mu=1.0, base_variance=0.75)
    x_values = torch.tensor(
        [-2.0, -1.0, -0.25, 0.5, 1.0, 2.0], dtype=DTYPE
    )
    t = torch.tensor(
        [0.1, 0.25, 0.4, 0.55, 0.7, 0.85], dtype=DTYPE
    )
    x = x_values[:, None, None, None]
    sigma = schedule.sigma(t)
    variance = 0.75 + sigma.square()
    diffusion_squared = schedule.diffusion_squared(t)
    terms = binary_terms(
        x_values,
        mu=1.0,
        variance=variance,
        diffusion_squared=diffusion_squared,
    )
    base_score = terms["base_score"][:, None, None, None]

    corrected = classifier_residual_geometry(
        classifier=classifier,
        base_score=base_score,
        x=x,
        t=t,
        target_class=0,
        schedule=schedule,
        hutchinson_seed=7,
    )
    legacy = classifier_residual_geometry_legacy(
        classifier=classifier,
        base_score=base_score,
        x=x,
        t=t,
        target_class=0,
        schedule=schedule,
        hutchinson_seed=7,
    )
    torch.testing.assert_close(
        corrected.anchor_response,
        torch.zeros_like(corrected.anchor_response),
        rtol=2e-12,
        atol=2e-12,
    )
    torch.testing.assert_close(
        legacy.anchor_response, terms["printed"], rtol=2e-12, atol=2e-12
    )
    torch.testing.assert_close(
        corrected.anchor_response - legacy.anchor_response,
        terms["cross"],
        rtol=2e-12,
        atol=2e-12,
    )

    epsilon = 1e-6
    with torch.no_grad():
        plus = torch.log_softmax(
            classifier(x, schedule.sigma(t + epsilon)), dim=-1
        )[:, 0]
        minus = torch.log_softmax(
            classifier(x, schedule.sigma(t - epsilon)), dim=-1
        )[:, 0]
    fixed_x_difference = (plus - minus) / (2.0 * epsilon)
    torch.testing.assert_close(
        corrected.time_derivative,
        fixed_x_difference,
        rtol=2e-8,
        atol=2e-9,
    )


def test_general_smooth_classifier_matches_direct_definition() -> None:
    # q_t=N(0,w_t), h(x,t)=0.2 sin(x)+0.1 t x.  No exact cancellation is used.
    a = 0.7
    w0 = 0.9
    for x_value, t_value in ((-1.2, 0.2), (0.3, 0.6), (1.7, 0.8)):
        x = torch.tensor(x_value, dtype=DTYPE, requires_grad=True)
        t = torch.tensor(t_value, dtype=DTYPE, requires_grad=True)
        w = w0 + a * t
        log_q = -0.5 * (torch.log(2.0 * math.pi * w) + x.square() / w)
        h = 0.2 * torch.sin(x) + 0.1 * t * x
        ell = log_q + h
        b = torch.autograd.grad(
            log_q, x, create_graph=True, retain_graph=True
        )[0]
        u = torch.autograd.grad(h, x, create_graph=True, retain_graph=True)[0]
        h_t = torch.autograd.grad(h, t, create_graph=True, retain_graph=True)[0]
        h_xx = torch.autograd.grad(
            u, x, create_graph=True, retain_graph=True
        )[0]
        closed = -h_t + a * b * u + 0.5 * a * (h_xx + u.square())

        ell_x = torch.autograd.grad(
            ell, x, create_graph=True, retain_graph=True
        )[0]
        ell_xx = torch.autograd.grad(
            ell_x, x, create_graph=True, retain_graph=True
        )[0]
        d_tau_ell = -torch.autograd.grad(
            ell, t, create_graph=True, retain_graph=True
        )[0]
        for generator in ("pf", "sde"):
            if generator == "pf":
                drift = 0.5 * a * (b + u)
                covariance = 0.0
            else:
                drift = a * (b + u)
                covariance = a
            divergence = torch.autograd.grad(
                drift, x, create_graph=True, retain_graph=True
            )[0]
            direct = (
                d_tau_ell
                + divergence
                + drift * ell_x
                - 0.5 * covariance * ell_xx
                - 0.5 * covariance * ell_x.square()
            )
            torch.testing.assert_close(
                direct, closed, rtol=2e-13, atol=2e-13
            )
