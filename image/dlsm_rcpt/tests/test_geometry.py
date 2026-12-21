from __future__ import annotations

from types import SimpleNamespace

import torch

from image.dlsm_rcpt.geometry import (
    VESchedule,
    classifier_residual_geometry,
    residual_at_alpha,
)
from image.dlsm_rcpt.weakened_anchor_pc import controlled_score, scaled_geometry


class TinyClassifier(torch.nn.Module):
    """Ten-class smooth classifier on a one-dimensional image."""

    def __init__(self):
        super().__init__()
        self.register_buffer("quadratic", torch.linspace(-0.3, 0.4, 10))
        self.register_buffer("linear", torch.linspace(0.2, -0.1, 10))
        self.register_buffer("time", torch.linspace(-0.2, 0.2, 10))

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        value = x.reshape(x.shape[0], -1)[:, 0]
        return (
            value[:, None].square() * self.quadratic
            + value[:, None] * self.linear
            + torch.log(sigma)[:, None] * self.time
        )


def exact_one_dimensional_geometry(
    classifier: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    target_class: int,
    schedule: VESchedule,
) -> tuple[torch.Tensor, torch.Tensor]:
    responses = []
    features = []
    for sample in range(x.shape[0]):
        xi = x[sample : sample + 1].detach().requires_grad_(True)
        ti = t[sample : sample + 1].detach().requires_grad_(True)
        sigma = schedule.sigma(ti)
        log_probs = torch.log_softmax(classifier(xi, sigma), dim=-1)[0]
        gradients = []
        laplacians = []
        for class_index in range(10):
            gradient = torch.autograd.grad(
                log_probs[class_index],
                xi,
                create_graph=True,
                retain_graph=True,
            )[0]
            laplacian = torch.autograd.grad(
                gradient.reshape(-1)[0],
                xi,
                retain_graph=True,
            )[0].reshape(-1)[0]
            gradients.append(gradient.reshape(-1)[0])
            laplacians.append(laplacian)
        gradients = torch.stack(gradients)
        laplacians = torch.stack(laplacians)
        dt = torch.autograd.grad(log_probs[target_class], ti)[0][0]
        scale = schedule.probability_flow_scale(ti)[0]
        target_gradient = gradients[target_class]
        responses.append(
            -dt + scale * (laplacians[target_class] + target_gradient.square())
        )
        target_score = target_gradient
        features.append(scale * (laplacians + gradients * target_score))
    return torch.stack(responses), torch.stack(features)


def test_ve_schedule_derivative() -> None:
    schedule = VESchedule()
    t = torch.tensor([0.13, 0.72], dtype=torch.float64)
    step = 1e-6
    derivative = (
        schedule.sigma(t + step).square()
        - schedule.sigma(t - step).square()
    ) / (2 * step)
    torch.testing.assert_close(
        derivative, schedule.diffusion_squared(t), rtol=2e-5, atol=1e-8
    )


def test_residual_and_stein_geometry_match_exact_one_dimensional_trace() -> None:
    schedule = VESchedule(sigma_min=0.1, sigma_max=2.0)
    classifier = TinyClassifier().eval()
    x = torch.tensor([[[[0.2]]], [[[0.7]]]], dtype=torch.float64)
    t = torch.tensor([0.25, 0.65], dtype=torch.float64)
    geometry = classifier_residual_geometry(
        classifier=classifier,
        base_score=torch.zeros_like(x),
        x=x,
        t=t,
        target_class=3,
        schedule=schedule,
        hutchinson_seed=11,
    )
    response, features = exact_one_dimensional_geometry(
        classifier, x, t, 3, schedule
    )
    torch.testing.assert_close(
        geometry.anchor_response, response, rtol=1e-8, atol=1e-9
    )
    torch.testing.assert_close(
        geometry.stein_features, features, rtol=1e-8, atol=1e-9
    )


def test_alpha_endpoints_and_affine_relation() -> None:
    schedule = VESchedule(sigma_min=0.1, sigma_max=2.0)
    classifier = TinyClassifier().eval()
    x = torch.tensor([[[[-0.1]]], [[[0.5]]]], dtype=torch.float64)
    t = torch.tensor([0.35, 0.55], dtype=torch.float64)
    geometry = classifier_residual_geometry(
        classifier=classifier,
        base_score=torch.zeros_like(x),
        x=x,
        t=t,
        target_class=6,
        schedule=schedule,
        hutchinson_seed=5,
    )
    coefficients = torch.linspace(-0.2, 0.3, 10, dtype=torch.float64)
    torch.testing.assert_close(
        residual_at_alpha(geometry, coefficients, 0.0),
        geometry.anchor_response,
    )
    full = geometry.anchor_response + geometry.stein_features @ coefficients
    torch.testing.assert_close(
        residual_at_alpha(geometry, coefficients, 1.0), full
    )
    midpoint = residual_at_alpha(geometry, coefficients, 0.4)
    torch.testing.assert_close(
        midpoint, 0.6 * geometry.anchor_response + 0.4 * full
    )


def test_deployment_uses_same_log_softmax_field_as_fitting() -> None:
    class ExtremeClassifier(torch.nn.Module):
        def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            del sigma
            value = x.reshape(x.shape[0], -1)[:, 0]
            bias = torch.linspace(-35.0, 5.0, 10, dtype=x.dtype, device=x.device)
            slope = torch.linspace(2.0, -1.0, 10, dtype=x.dtype, device=x.device)
            return bias + value[:, None] * slope

    class ZeroScore(torch.nn.Module):
        def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            del sigma
            return torch.zeros_like(x)

    models = SimpleNamespace(classifier=ExtremeClassifier(), score=ZeroScore())
    schedule = VESchedule(sigma_min=0.1, sigma_max=2.0)
    x = torch.tensor([[[[0.3]]]], dtype=torch.float64)
    t = torch.tensor([0.4], dtype=torch.float64)
    coefficients = torch.zeros(10, dtype=torch.float64)
    coefficients[0] = 1.0

    actual = controlled_score(
        models=models,
        x=x,
        t=t,
        target_class=9,
        coefficients=coefficients,
        anchor_scale=0.0,
        schedule=schedule,
    )
    x_var = x.detach().requires_grad_(True)
    sigma = schedule.sigma(t)
    expected_potential = torch.log_softmax(
        models.classifier(x_var, sigma), dim=-1
    )[:, 0]
    expected = torch.autograd.grad(expected_potential.sum(), x_var)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    x_floor = x.detach().requires_grad_(True)
    probabilities = torch.softmax(models.classifier(x_floor, sigma), dim=-1)
    floored = torch.log(probabilities[:, 0] + 1e-8)
    floored_gradient = torch.autograd.grad(floored.sum(), x_floor)[0]
    assert not torch.allclose(actual, floored_gradient, rtol=1e-3, atol=1e-3)

def test_scaled_geometry_separates_target_power_and_anchor_scale(monkeypatch) -> None:
    import image.dlsm_rcpt.weakened_anchor_pc as weakened

    schedule = VESchedule(sigma_min=0.1, sigma_max=2.0)
    classifier = TinyClassifier().eval()
    models = SimpleNamespace(classifier=classifier)
    states = torch.tensor([[[[0.2]]], [[[0.7]]]], dtype=torch.float64)
    monkeypatch.setattr(weakened, "score_fn", lambda models, x, t: torch.zeros_like(x))
    expected = classifier_residual_geometry(
        classifier=classifier,
        base_score=torch.zeros_like(states),
        x=states,
        t=torch.full((2,), 0.4, dtype=torch.float64),
        target_class=3,
        schedule=schedule,
        class_power=2.5,
        hutchinson_seed=19,
    )
    matched, features = scaled_geometry(
        models=models, states=states, time_value=0.4, target_class=3,
        schedule=schedule, anchor_scale=2.5, target_power=2.5, probe_seed=19,
    )
    torch.testing.assert_close(matched, expected.anchor_response)
    torch.testing.assert_close(features, expected.stein_features)
    anchor, _ = scaled_geometry(
        models=models, states=states, time_value=0.4, target_class=3,
        schedule=schedule, anchor_scale=1.5, target_power=2.5, probe_seed=19,
    )
    torch.testing.assert_close(
        anchor, expected.anchor_response - expected.stein_features[:, 3]
    )
