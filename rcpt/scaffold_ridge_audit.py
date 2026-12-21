"""Frozen-grid deletion ridge audit, with optional fold-local gate normalization."""
import torch
from .controller import fit_weighted_vcg

ETA_GRID = (0., 1e-6, 1e-4, 1e-2, .1, 1., 10., 100.)


def gated_features(primitive, train=None, context=None):
    rel = primitive['relative_logq']
    if context is None:
        training = rel if train is None else rel[train]
        center = training.mean(0)
        scale = (training-center).square().mean(0).sqrt().clamp_min(1e-6)
    else:
        center = rel.new_tensor(context['relative_logq_center'])
        scale = rel.new_tensor(context['relative_logq_scale'])
    z = torch.tanh((rel-center)/scale)
    dz = (1-z.square())/scale
    base = primitive['base_stein']
    cross = primitive['score_velocity']
    return torch.cat([base, z*base+dz*cross,
                      .5*(3*z.square()-1)*base+3*z*dz*cross],dim=1)


def select_ridge(features,response,weights,*,base_ridge=1e-4,primitive=None):
    """No holdout use. Ties use earlier eta. eta=0 retains original ridge.

    When primitive is supplied, reconstruct gates from each training fold,
    including deleted-point evaluation under the fold's gate parameters.
    Otherwise the criterion is conditional on the existing fixed design matrix.
    Both recompute regression means and covariance scale within each fold.
    """
    a=features.to(torch.float64); g=response.reshape(-1).to(torch.float64)
    w=weights.reshape(-1).to(torch.float64); w=w/w.sum()
    folds=[]
    for n in range(len(w)):
        keep=torch.arange(len(w))!=n
        af=a if primitive is None else gated_features(primitive,train=keep).to(torch.float64)
        wk=w[keep]/w[keep].sum()
        ac=af[keep]-(wk[:,None]*af[keep]).sum(0)
        scale=float((wk[:,None]*ac.square()).sum()/a.shape[1])
        folds.append((n,keep,wk,af,max(scale,0.)))
    losses=[]
    for eta in ETA_GRID:
        loss=0.
        for n,keep,wk,af,scale in folds:
            fit=fit_weighted_vcg(af[keep],g[keep],wk,ridge=base_ridge+eta*scale)
            intercept=(wk*(g[keep]+af[keep]@fit.coefficients)).sum()
            residual=g[n]+af[n]@fit.coefficients-intercept
            loss += float(w[n]*residual.square())
        losses.append(loss)
    index=min(range(len(losses)),key=lambda j:(losses[j],j))
    ac=a-(w[:,None]*a).sum(0)
    scale=float((w[:,None]*ac.square()).sum()/a.shape[1])
    ridge=base_ridge+ETA_GRID[index]*max(scale,0.)
    fit=fit_weighted_vcg(a,g,w,ridge=ridge)
    return fit,dict(eta=ETA_GRID[index],physical_ridge=ridge,losses=losses,
                    fold_local_gate_normalization=primitive is not None)
