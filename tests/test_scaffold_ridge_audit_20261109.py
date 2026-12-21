import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'molecule/src')]
import torch
from rcpt.controller import fit_weighted_vcg
from rcpt.scaffold_ridge_audit import gated_features, select_ridge, ETA_GRID
from sampling.ace_plus import build_molecule_basis, log_weight_rate_features


def test_gate_reconstruction_and_fold_context():
    torch.manual_seed(261109)
    n,e,d=16,4,11
    x=torch.randn(n,d,dtype=torch.float64)
    v=torch.randn(n,e,d,dtype=torch.float64)
    div=torch.randn(n,e,1,dtype=torch.float64)
    scores=torch.randn(n,e,d,dtype=torch.float64)
    logs=torch.randn(n,e,dtype=torch.float64)
    target=torch.randn(n,d,dtype=torch.float64)
    primitive=dict(relative_logq=logs-logs.mean(1,keepdim=True),
        base_stein=div.squeeze(-1)+(v*target[:,None]).sum(-1),
        score_velocity=((scores-scores.mean(1,keepdim=True))*v).sum(-1))
    for keep in [torch.arange(n),torch.arange(n)[1:]]:
        rel=primitive['relative_logq'][keep]
        context=dict(relative_logq_center=rel.mean(0).tolist(),
                     relative_logq_scale=rel.std(0,correction=0).tolist())
        basis=build_molecule_basis(x=x,expert_velocities=v,expert_velocity_divergences=div,
            expert_scores=scores,expert_log_densities=logs,
            anchor_velocity=x*0,anchor_divergence=x[:,:1]*0,
            expert_score_divergences=div*0,
            basis_spec='component_relative_logq_legendre3',basis_context=context)
        torch.testing.assert_close(gated_features(primitive,train=keep),
                                   log_weight_rate_features(basis,target),rtol=1e-12,atol=1e-12)


def test_ridge_deletion_matches_independent_centered_solve():
    torch.manual_seed(531)
    a=torch.randn(9,4,dtype=torch.float64); g=torch.randn(9,dtype=torch.float64)
    w=torch.rand(9,dtype=torch.float64);w/=w.sum()
    fit,diag=select_ridge(a,g,w)
    losses=[]
    for eta in ETA_GRID:
        total=0.
        for n in range(len(w)):
            mask=torch.arange(len(w))!=n
            wk=w[mask]/w[mask].sum()
            abar=wk@a[mask];gbar=wk@g[mask]
            ac=a[mask]-abar;gc=g[mask]-gbar
            c=ac.T@(wk[:,None]*ac)
            lam=-torch.linalg.solve(c+(1e-4+eta*torch.trace(c)/4)*torch.eye(4),ac.T@(wk*gc))
            total+=w[n]*(g[n]-gbar+(a[n]-abar)@lam)**2
        losses.append(float(total))
    torch.testing.assert_close(torch.tensor(diag['losses']),torch.tensor(losses))
    assert diag['eta']==ETA_GRID[min(range(len(losses)),key=lambda j:losses[j])]
    original=fit_weighted_vcg(a,g,w,ridge=diag['physical_ridge'])
    torch.testing.assert_close(fit.coefficients,original.coefficients)


def test_zero_covariance_deterministic_anchor():
    fit,diag=select_ridge(torch.ones(5,3),torch.arange(5.),torch.ones(5))
    assert diag['eta']==0.
    assert diag['physical_ridge']==1e-4
    assert torch.count_nonzero(fit.coefficients)==0


if __name__=='__main__':
    test_gate_reconstruction_and_fold_context()
    test_ridge_deletion_matches_independent_centered_solve()
    test_zero_covariance_deterministic_anchor()
    print('PASS: gate reconstruction, fold-local gates, independent deletion solve, zero covariance')
