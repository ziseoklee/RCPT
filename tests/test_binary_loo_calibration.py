import pytest
import torch
from rcpt.controller import fit_weighted_vcg, DirectCVCalibration
from rcpt.binary_calibration import BinaryLOOCalibration


@pytest.mark.parametrize('seed', range(8))
def test_explicit_deletion_endpoints(seed):
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(9, 4, generator=rng, dtype=torch.float64)
    g = a[:, 0] + torch.randn(9, generator=rng, dtype=torch.float64)
    w = torch.rand(9, generator=rng, dtype=torch.float64); w /= w.sum()
    fit = fit_weighted_vcg(a,g,w,ridge=1e-4)
    losses = torch.zeros(2,dtype=torch.float64)
    for i in range(9):
        keep = torch.arange(9) != i
        wf = w[keep] / w[keep].sum()
        fold = fit_weighted_vcg(a[keep],g[keep],wf,ridge=1e-4)
        r = g[i] - wf @ g[keep]
        z = (a[i] - wf @ a[keep]) @ fold.coefficients
        losses += w[i] * torch.stack((r*r,(r+z)**2))
    gate = BinaryLOOCalibration(ridge=1e-4)
    decision = gate.apply(fit)
    assert float(decision.alpha) == float(losses[1] < losses[0])
    assert torch.allclose(gate.last_quadratic['loss_alpha_0'],losses[0])
    assert torch.allclose(gate.last_quadratic['loss_alpha_1'],losses[1])
    assert decision.loo_residual <= losses.min() + 1e-10
    continuous = DirectCVCalibration(ridge=1e-4).apply(fit)
    assert continuous.loo_residual <= decision.loo_residual + 1e-10
    if not decision.fallback_event:
        assert torch.equal(decision.coefficients,decision.alpha * fit.coefficients)


def test_constant_tie_rejects():
    a=torch.zeros(5,2,dtype=torch.float64)
    fit=fit_weighted_vcg(a,torch.ones(5,dtype=torch.float64),torch.ones(5,dtype=torch.float64)/5,ridge=1e-4)
    result=BinaryLOOCalibration().apply(fit)
    assert result.alpha == 0
    assert torch.count_nonzero(result.coefficients) == 0
