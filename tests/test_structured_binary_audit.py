from dataclasses import replace
import pytest
import torch
from rcpt.controller import fit_weighted_vcg,RCPTRiskCalibration,weighted_residual_variance
from rcpt.structured_binary_audit import StructuredBinaryCalibration


@pytest.mark.parametrize('seed',range(8))
@pytest.mark.parametrize('cap',[None,.001,2.])
def test_exact_objective_endpoints_and_matched_guards(seed,cap):
    gen=torch.Generator().manual_seed(seed)
    a=torch.randn(18,12,generator=gen,dtype=torch.float64)
    g=a[:,0]+torch.randn(18,generator=gen,dtype=torch.float64)
    w=torch.rand(18,generator=gen,dtype=torch.float64);w/=w.sum()
    fit=fit_weighted_vcg(a,g,w,ridge=1e-8)
    continuous=RCPTRiskCalibration(ridge=1e-8).apply(fit)
    selector=StructuredBinaryCalibration(ridge=1e-8)
    d=selector.apply(fit,coefficient_clip=cap)
    objective_one=float(continuous.empirical_gain+selector.alpha_epsilon-2*(continuous.empirical_gain-continuous.P_hat))
    assert float(d.alpha)==float(objective_one<0.)
    requested=d.alpha*fit.coefficients
    expected=requested if cap is None else requested.clamp(-cap,cap)
    value=weighted_residual_variance(fit.centered_response,fit.centered_features,expected,fit.normalized_weights)
    fallback=value>fit.anchor_residual+1e-8*fit.anchor_residual.clamp_min(1.)
    assert bool(d.fallback_event)==bool(fallback)
    if fallback:expected=torch.zeros_like(expected)
    torch.testing.assert_close(d.coefficients,expected,rtol=0,atol=0)


def test_constant_tie_abstains():
    f=fit_weighted_vcg(torch.zeros(5,3,dtype=torch.float64),torch.ones(5,dtype=torch.float64),torch.ones(5,dtype=torch.float64)/5,ridge=1e-8)
    d=StructuredBinaryCalibration(ridge=1e-8).apply(f)
    assert float(d.alpha)==0 and torch.count_nonzero(d.coefficients)==0
