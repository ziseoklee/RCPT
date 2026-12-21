"""Online QM9 adaptive ridge; isolated adapter, unchanged historical sampler."""
import argparse
import hashlib
import json
import time
from dataclasses import replace,fields
from pathlib import Path
import torch
import run_reward_tilted_rcpt_pilot as pilot
import run_reward_tilted_rcpt_multi as multi
from rcpt.controller import NoCalibration
from rcpt.ridge_path_audit import ridge_path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke-steps',type=int)
    opts=p.parse_args();torch.set_num_threads(2)
    source=json.loads(opts.source.read_text());args=multi.build_parser().parse_args([])
    for k,v in source['config'].items():
        if not hasattr(args,k): raise ValueError(k)
        setattr(args,k,v)
    assert args.online_fit_output and args.weight_mode=='smc' and args.normalize_basis_rms
    args.methods=['directloo_proposal'];args.output_dir=str(opts.output.resolve())
    if opts.smoke_steps:args.diffusion_steps=opts.smoke_steps
    if (opts.output/'summary.json').exists():raise FileExistsError(opts.output)
    opts.output.mkdir(parents=True,exist_ok=True)
    payload={};records=[];original=multi.sample_multi_reward_arm
    def capture(**kw):
        payload.clear();payload.update(kw)
    def sampler(**kw):
        assert kw.get('diagnostic_callback') is None
        kw['diagnostic_callback']=capture
        return original(**kw)
    class Selector:
        def __init__(self,*,ridge,residual_tolerance,**unused):
            self.ridge=ridge;self.guard=NoCalibration(residual_tolerance=residual_tolerance)
        def apply(self,fit,*,coefficient_clip=None):
            started=time.monotonic()
            energy=payload['basis_energy'].detach().cpu().double()
            counts=payload['active_scalars'].detach().cpu().double()
            # Production normalization is unweighted RMS over active state scalars.
            full=(energy.sum(0)/counts.sum()).sqrt().clamp_min(1e-6)
            fold=((energy.sum(0)[None]-energy)/(counts.sum()-counts)[:,None]).clamp_min(0).sqrt().clamp_min(1e-6)
            raw=payload['raw_features'].detach().cpu().double()
            a=raw/full
            # Check primitive reconstruction against the exact dispatched design.
            w=fit.normalized_weights.cpu();ac=a-(w[:,None]*a).sum(0)
            rel=float((ac-fit.centered_features.cpu()).norm()/fit.centered_features.cpu().norm().clamp_min(1e-20))
            if rel>5e-5:raise RuntimeError(f'RMS design mismatch {rel}')
            # Use production float-rounding design; per-fold ratios refit its RMS.
            fits,best,diag=ridge_path(fit.centered_features,fit.centered_response,w,
                base_ridge=self.ridge,fold_ratios=full[None]/fold)
            decision=self.guard.apply(fits[best],coefficient_clip=coefficient_clip)
            records.append(dict(step=payload['step_index'],time=payload['diffusion_t'],
                **diag,primitive_error=rel,clip=decision.clip_event,fallback=decision.fallback_event,
                coefficients=decision.coefficients.tolist(),seconds=time.monotonic()-started,
                path_training_variances=[float(f.selected_training_residual) for f in fits],
                scope='active adaptive population; not independent target risk'))
            if len(records)%25==0:
                (opts.output/'ridge_selection.json').write_text(json.dumps(records))
            return replace(decision,**{f.name:getattr(decision,f.name).to(fit.coefficients.device)
                for f in fields(decision) if isinstance(getattr(decision,f.name),torch.Tensor)})
    multi.sample_multi_reward_arm=sampler;pilot.DirectCVCalibration=Selector
    result=multi.run(args)
    name='loo_ridge_proposal';old='directloo_proposal'
    result['methods'][name]=result['methods'].pop(old)
    result['methods'][name]['display_name']='Fold-local LOO-selected ridge'
    result['config']['methods']=[name]
    for path in opts.output.glob(old+'_*'):path.rename(path.with_name(path.name.replace(old,name,1)))
    result['selector_adapter']=dict(method=name,internal_dispatch=old,source=str(opts.source.resolve()),
        source_sha256=hashlib.sha256(opts.source.read_bytes()).hexdigest(),
        normalization='RMS recomputed in every deletion fold; unweighted active scalar convention',
        guards='same componentwise cap and residual rejection as VCG/RCPT',smoke=bool(opts.smoke_steps))
    (opts.output/'ridge_selection.json').write_text(json.dumps(records))
    (opts.output/'summary.json').write_text(json.dumps(result,indent=2))
    (opts.output/'complete').touch()

if __name__=='__main__':main()
