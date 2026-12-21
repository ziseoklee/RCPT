"""Small independent-risk example. CPU only; no model or data downloads."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from rcpt.controller import (
    DirectCVCalibration, NoCalibration, RCPTRiskCalibration,
    fit_weighted_vcg, weighted_residual_variance,
)


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(0)
    n_fit, n_eval, fields, ridge = 16, 10000, 12, 1e-4
    truth = torch.zeros(fields, dtype=torch.float64)
    truth[:2] = torch.tensor([0.3, -0.2])

    def sample(n):
        features = torch.randn(n, fields, generator=generator, dtype=torch.float64)
        noise = torch.randn(n, generator=generator, dtype=torch.float64)
        return features, -(features @ truth) + noise

    a, g = sample(n_fit)
    fit = fit_weighted_vcg(a, g, torch.ones(n_fit)/n_fit, ridge=ridge)
    test_a, test_g = sample(n_eval)
    w = torch.ones(n_eval)/n_eval
    zero = torch.zeros(fields, dtype=torch.float64)
    decisions = [
        ('Anchor', None),
        ('VCG', NoCalibration().apply(fit)),
        ('Direct LOO (ablation)', DirectCVCalibration(ridge=ridge).apply(fit)),
        ('Structured RCPT', RCPTRiskCalibration(ridge=ridge).apply(fit)),
    ]
    print(f'Fixed seed 0; fit={n_fit}, independent evaluation={n_eval}, fields={fields}')
    print(f'{"Method":25s} {"alpha":>8s} {"fit variance":>14s} {"test variance":>14s}')
    for name, decision in decisions:
        coefficient = zero if decision is None else decision.coefficients
        train = weighted_residual_variance(g, a, coefficient, fit.normalized_weights)
        test = weighted_residual_variance(test_g, test_a, coefficient, w)
        alpha = 0.0 if decision is None else float(decision.alpha)
        assert torch.isfinite(train) and torch.isfinite(test)
        print(f'{name:25s} {alpha:8.3f} {float(train):14.6f} {float(test):14.6f}')
    print('This API example is not a benchmark or a guarantee of endpoint improvement.')


if __name__ == '__main__':
    main()
