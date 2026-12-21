"""Prespecified, fold-local ridge path for matched rebuttal experiments.

No model calls or held-out inputs. Existing controller implementation is unchanged.
"""
import torch
from .controller import fit_weighted_vcg

ETA_GRID = (0., 1e-6, 1e-4, 1e-2, .1, 1., 10., 100.)


def ridge_path(features, response, weights, *, base_ridge, fold_ratios=None):
    """Exact deletion prediction loss, batched across folds and ridge levels.

    fold_ratios[n,j] rescales field j for the training-minus-n normalization.
    The deleted point uses that same normalization. Full-data fits retain the
    original full-data normalization. eta=0 is the original stabilized VCG.
    """
    a=features.detach().to(device='cpu',dtype=torch.float64)
    g=response.detach().reshape(-1).to(device='cpu',dtype=torch.float64)
    w=weights.detach().reshape(-1).to(device='cpu',dtype=torch.float64)
    w=w/w.sum(); n,d=a.shape
    if n<2 or not torch.isfinite(a).all() or not torch.isfinite(g).all():
        raise ValueError('Invalid deletion data')
    train=w.expand(n,n).clone(); train.fill_diagonal_(0.)
    mass=train.sum(1)
    if (mass<=0).any(): raise ValueError('Deletion leaves zero fitting weight')
    train/=mass[:,None]
    abar=train@a; gbar=train@g
    ac=a[None]-abar[:,None]; gc=g[None]-gbar[:,None]
    ratios=torch.ones(n,d,dtype=a.dtype) if fold_ratios is None else fold_ratios.detach().cpu().double()
    if ratios.shape!=(n,d) or not torch.isfinite(ratios).all():
        raise ValueError('Invalid fold field scales')
    ac=ac*ratios[:,None]
    cov=torch.einsum('ni,nij,nik->njk',train,ac,ac)
    cross=torch.einsum('ni,nij,ni->nj',train,ac,gc)
    scale=cov.diagonal(dim1=-2,dim2=-1).sum(-1).clamp_min(0)/d
    eta=torch.tensor(ETA_GRID,dtype=a.dtype)
    ridge=base_ridge+eta[:,None]*scale[None]
    systems=cov[None]+ridge[:,:,None,None]*torch.eye(d,dtype=a.dtype)
    rhs=-cross[None].expand(len(eta),-1,-1)
    coeff,info=torch.linalg.solve_ex(systems,rhs)
    bad=info!=0
    if bad.any(): coeff[bad]=(torch.linalg.pinv(systems[bad])@rhs[bad,:,None]).squeeze(-1)
    deleted=(a-abar)*ratios
    residual=g[None]-gbar[None]+torch.einsum('nd,end->en',deleted,coeff)
    losses=(residual.square()*w[None]).sum(1)
    if not torch.isfinite(losses).all(): raise FloatingPointError('Nonfinite deletion loss')
    best=int(losses.argmin()) # first minimum: smaller eta wins ties
    fullac=a-(w[:,None]*a).sum(0)
    fullscale=float((w[:,None]*fullac.square()).sum()/d)
    physical=[base_ridge+e*max(fullscale,0.) for e in ETA_GRID]
    fits=[fit_weighted_vcg(a,g,w,ridge=r) for r in physical]
    return fits,best,dict(eta=ETA_GRID[best],physical_ridge=physical[best],
        eta_grid=list(ETA_GRID),physical_ridges=physical,losses=losses.tolist(),
        covariance_scale=fullscale,fold_rescaled=fold_ratios is not None,
        failed_linear_solves=int(bad.sum()))
