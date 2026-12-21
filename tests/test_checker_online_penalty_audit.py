import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'2d_synthetic'))
import run_checker_online_penalty_audit as audit


def test_moments_pooling_and_ray_against_direct_variance():
    gen=torch.Generator().manual_seed(920)
    a=torch.randn(50,12,generator=gen,dtype=torch.float64)
    g=torch.randn(50,generator=gen,dtype=torch.float64)
    w=torch.rand(50,generator=gen,dtype=torch.float64)
    w[:25]/=2*w[:25].sum(); w[25:]/=2*w[25:].sum()
    m=audit.moments(a,g,w)
    pooled=audit.combine([audit.moments(a[:25],g[:25],w[:25]),audit.moments(a[25:],g[25:],w[25:])])
    for key in m: torch.testing.assert_close(m[key],pooled[key])
    l=torch.randn(12,generator=gen,dtype=torch.float64)
    q,k,oracle,_=audit.ray(m,l)
    for alpha in (0,.25,.5,oracle,1):
        y=g+alpha*(a@l)
        direct=float(w@(y-w@y).square())
        np.testing.assert_allclose(audit.risk(m,alpha*l),direct,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(direct-float(m['V0']),q*alpha**2-2*(q-k)*alpha,rtol=1e-11,atol=1e-12)
    assert audit.risk(m,oracle*l)<=min(audit.risk(m,0*l),audit.risk(m,l))+1e-12


def test_zero_ray_and_coefficient_error_identity():
    gen=torch.Generator().manual_seed(930)
    a=torch.randn(50,12,generator=gen,dtype=torch.float64)
    g=torch.randn(50,generator=gen,dtype=torch.float64)
    m=audit.moments(a,g,torch.ones(50))
    assert audit.ray(m,torch.zeros(12,dtype=torch.float64))[:3]==(0.,0.,0.)
    optimum=-torch.linalg.pinv(m['C'],hermitian=True,rtol=audit.PINV_RTOL)@m['d']
    l=torch.randn(12,generator=gen,dtype=torch.float64)
    np.testing.assert_allclose(audit.risk(m,l)-audit.risk(m,optimum),float((l-optimum)@m['C']@(l-optimum)),rtol=1e-11)
