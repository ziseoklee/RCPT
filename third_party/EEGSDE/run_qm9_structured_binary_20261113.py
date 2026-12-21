"""Isolated structured-binary online arm with passive fitting-feature capture."""
import argparse
import hashlib
import json
import logging
import os
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import run_reward_tilted_rcpt_pilot as pilot
import run_reward_tilted_rcpt_multi as multi
from rcpt.structured_binary_audit import StructuredBinaryCalibration


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,default=str));temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    opts=parser.parse_args();torch.set_num_threads(2)
    opts.output.mkdir(parents=True,exist_ok=True)
    if (opts.output/'complete').exists():return
    if (opts.output/'summary.json').exists():raise FileExistsError('Partial output requires inspection')
    source=json.loads(opts.source.read_text());args=multi.build_parser().parse_args([])
    for k,v in source['config'].items():
        if not hasattr(args,k):raise ValueError(k)
        setattr(args,k,v)
    assert args.online_fit_output and args.deploy_particles==36 and args.weight_mode=='smc' and args.deploy_batches==1
    args.methods=['rcpt_proposal'];args.output_dir=str(opts.output.resolve())
    if opts.smoke:
        args.diffusion_steps=8
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    start=time.monotonic();cells=[];capturing=False
    original_fit=pilot.fit_weighted_vcg;original_sample=multi.sample_multi_reward_arm
    original_target=multi.select_feasible_target

    class RecordingBinary(StructuredBinaryCalibration):
        def apply(self,fit,*,coefficient_clip=None):
            decision=super().apply(fit,coefficient_clip=coefficient_clip)
            if capturing:
                c=self.last_continuous
                cells[-1].update(raw_coefficient=fit.coefficients.detach().cpu().clone(),
                    selected_coefficient=decision.coefficients.detach().cpu().clone(),
                    pre_guard_coefficient=(decision.alpha*fit.coefficients).detach().cpu().clone(),
                    alpha=float(decision.alpha),continuous_alpha=float(c.alpha),
                    S=float(c.empirical_gain),P_hat=float(c.P_hat),H_hat=float(c.H_hat),
                    clip=bool(decision.clip_event),fallback=bool(decision.fallback_event),
                    coefficient_clip=coefficient_clip)
            return decision

    pilot.RCPTRiskCalibration=RecordingBinary

    def target(*a,**kw):
        t=original_target(*a,**kw)
        for k in ('qm9_index','n_nodes','alpha','gap','mu'):
            assert abs(t[k]-source['target'][k])<1e-6,(k,t[k],source['target'][k])
        return t
    multi.select_feasible_target=target

    def callback(**kw):
        cells.append({k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v for k,v in kw.items()})
        if len(cells)%25==0 or len(cells)==args.diffusion_steps:
            save(opts.output/'progress.json',dict(step=len(cells),total=args.diffusion_steps,seconds=time.monotonic()-start))

    def fit(a,g,w,**kw):
        if capturing:
            cells[-1]['features']=a.detach().cpu().clone()
            cells[-1]['fit_weights']=w.detach().cpu().clone()
        return original_fit(a,g,w,**kw)
    pilot.fit_weighted_vcg=fit

    def sample(**kw):
        nonlocal capturing
        assert kw.get('diagnostic_callback') is None
        baseline=None
        if opts.smoke:
            # Only the engineering identity test uses deterministic reductions.
            torch.use_deterministic_algorithms(True,warn_only=True)
            state=(torch.get_rng_state(),torch.cuda.get_rng_state_all(),np.random.get_state(),random.getstate())
            baseline=original_sample(**kw)
            torch.set_rng_state(state[0]);torch.cuda.set_rng_state_all(state[1]);np.random.set_state(state[2]);random.setstate(state[3])
        capturing=True;kw['diagnostic_callback']=callback
        result=original_sample(**kw);capturing=False
        if baseline is not None:
            torch.testing.assert_close(result[2],baseline[2],rtol=0,atol=0)
            torch.testing.assert_close(result[4],baseline[4],rtol=0,atol=0)
            assert result[-2]==baseline[-2] and result[-1]==baseline[-1]
            save(opts.output/'SMOKE_CAPTURE_IDENTITY.json',dict(passed=True,deterministic_smoke_only=True))
        assert len(cells)==args.diffusion_steps
        for c in cells:
            assert c['alpha'] in (0.,1.)
            assert torch.isfinite(c['features']).all() and torch.isfinite(c['response']).all()
        torch.save(dict(cells=cells,diagnostics=result[-2],smc=result[-1]),opts.output/'features.pt')
        return result
    multi.sample_multi_reward_arm=sample
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    try:
        result=multi.run(args)
        original='rcpt_proposal';deployed='structured_binary_proposal'
        result['methods'][deployed]=result['methods'].pop(original)
        result['methods'][deployed]['display_name']='Structured binary (Eq.11 endpoints)'
        result['config']['methods']=[deployed]
        for p in opts.output.glob(original+'_*'):
            p.rename(p.with_name(p.name.replace(original,deployed,1)))
        result['selector_adapter']=dict(arm=deployed,internal_sampler_dispatch=original,
            rule='S > 2*P_hat + alpha_epsilon; ties Anchor; same component clipping and residual fallback',
            alpha_epsilon=1e-12,source_summary=str(opts.source),
            source_sha256=hashlib.sha256(opts.source.read_bytes()).hexdigest(),smoke_only=opts.smoke,
            passive_capture=True,weights='Pre-transition cumulative weights; no current increment included')
        save(opts.output/'summary.json',result)
        save(opts.output/'runtime.json',dict(seconds=time.monotonic()-start,torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),peak_memory_mb=torch.cuda.max_memory_allocated()/2**20))
        (opts.output/'complete').touch()
    except Exception:
        torch.save(cells,opts.output/f'partial_features_{time.time_ns()}.pt')
        save(opts.output/f'failure_{time.time_ns()}.json',dict(error=traceback.format_exc(),captured=len(cells)))
        raise


if __name__=='__main__':main()
