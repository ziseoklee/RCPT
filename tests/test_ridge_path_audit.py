import pytest
import torch
from rcpt.ridge_path_audit import ridge_path,ETA_GRID
from rcpt.controller import fit_weighted_vcg

@pytest.mark.parametrize('rescale',[False,True])
@pytest.mark.parametrize('n',[8,18,144])
def test_matches_literal_deletion(n,rescale):
    torch.manual_seed(261110)
    a=torch.randn(n,6,dtype=torch.float64);g=torch.randn(n,dtype=torch.float64)
    w=torch.rand(n,dtype=torch.float64);w/=w.sum()
    ratios=torch.exp(.3*torch.randn(n,6,dtype=torch.float64)) if rescale else None
    fits,best,diag=ridge_path(a,g,w,base_ridge=1e-4,fold_ratios=ratios)
    losses=[]
    for eta in ETA_GRID:
        total=0.
        for i in range(n):
            keep=torch.arange(n)!=i;wk=w[keep]/w[keep].sum()
            af=a if ratios is None else a*ratios[i]
            ac=af[keep]-wk@af[keep]
            ridge=1e-4+eta*float((wk[:,None]*ac.square()).sum()/a.shape[1])
            fit=fit_weighted_vcg(af[keep],g[keep],wk,ridge=ridge)
            intercept=wk@(g[keep]+af[keep]@fit.coefficients)
            total+=float(w[i]*(g[i]+af[i]@fit.coefficients-intercept)**2)
        losses.append(total)
    torch.testing.assert_close(torch.tensor(diag['losses']),torch.tensor(losses),rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(fits[0].coefficients,fit_weighted_vcg(a,g,w,ridge=1e-4).coefficients,rtol=0,atol=0)
    assert best==min(range(len(losses)),key=lambda j:losses[j])

def test_zero_covariance():
    fits,best,d=ridge_path(torch.ones(5,3),torch.arange(5.),torch.ones(5),base_ridge=1e-4)
    assert best==0 and not fits[best].coefficients.count_nonzero()
