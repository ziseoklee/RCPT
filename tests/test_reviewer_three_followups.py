"""Independent checks for reference-coordinate conversion and dependence design."""
import torch
from rcpt.controller import fit_weighted_vcg, weighted_residual_variance


def test_reference_coordinate_conversion():
    generator=torch.Generator().manual_seed(261111)
    raw=torch.randn(64,12,generator=generator,dtype=torch.float64)
    g=torch.randn(64,generator=generator,dtype=torch.float64)
    w=torch.rand(64,generator=generator,dtype=torch.float64);w=w/w.sum()
    scales=torch.linspace(.01,5,12,dtype=torch.float64)
    coef=torch.randn(12,generator=generator,dtype=torch.float64)
    direct=weighted_residual_variance(g,raw/scales,coef,w)
    transformed=weighted_residual_variance(g,raw,coef/scales,w)
    torch.testing.assert_close(direct,transformed,rtol=1e-12,atol=1e-12)


def test_replication_preserves_fit_and_nominal_ess():
    generator=torch.Generator().manual_seed(261112)
    a=torch.randn(8,12,generator=generator,dtype=torch.float64)
    g=torch.randn(8,generator=generator,dtype=torch.float64)
    compressed=fit_weighted_vcg(a,g,torch.ones(8)/8,ridge=1e-4)
    duplicated=fit_weighted_vcg(a.repeat_interleave(8,0),g.repeat_interleave(8),torch.ones(64)/64,ridge=1e-4)
    torch.testing.assert_close(compressed.coefficients,duplicated.coefficients,rtol=1e-8,atol=1e-8)
    assert float(1/duplicated.normalized_weights.square().sum())==64


def test_reference_ray_identity_and_boundary_optimum():
    generator=torch.Generator().manual_seed(261113)
    a=torch.randn(100,3,generator=generator,dtype=torch.float64)
    g=torch.randn(100,generator=generator,dtype=torch.float64)
    l=torch.randn(3,generator=generator,dtype=torch.float64)
    w=torch.ones(100,dtype=torch.float64)/100
    f=a@l;fc=f-w@f;gc=g-w@g
    q=w@fc.square();cross=w@(gc*fc);v0=w@gc.square()
    oracle=(-cross/q).clamp(0,1)
    for alpha in [0.,.25,.5,.75,1.]:
        direct=weighted_residual_variance(g,a,alpha*l,w)
        torch.testing.assert_close(direct,v0+2*alpha*cross+alpha*alpha*q,rtol=1e-12,atol=1e-12)
        regret=q*(alpha-oracle)**2+2*(q*oracle+cross)*(alpha-oracle)
        torch.testing.assert_close(regret,direct-weighted_residual_variance(g,a,oracle*l,w),rtol=1e-12,atol=1e-12)
