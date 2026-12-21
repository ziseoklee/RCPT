"""Exact abQu binary-LOO follow-up on the archived common-fit Checker cohort."""
import argparse
import json
import time
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import run_checker_realized_ray_regularization_audit as base
from rcpt.binary_calibration import BinaryLOOCalibration
from rcpt.controller import FixedShrinkage, fit_weighted_vcg

NEW = ('binary_loo', 'fixed_half')


def fit_one(args, n, seed, reference):
    started = time.perf_counter()
    device = torch.device(args.device)
    problem, gamma, schedules = base.setup_problem(device)
    v,s,p,e,sigma,anchor,dgamma = problem
    old = torch.load(args.source/'schedules'/f'fit_n{n}_seed{seed}.pt',weights_only=False,map_location='cpu')
    coefs = {m: [None]*200 for m in NEW}
    cells=[]; diag=[]
    selector=BinaryLOOCalibration(ridge=1e-4)
    def callback(step,t,a,g,w):
        a,g,w = (x.detach().cpu() for x in (a,g,w))
        fit=fit_weighted_vcg(a,g,w,ridge=1e-4)
        # Archive reuse is allowed only when the regenerated full direction matches.
        torch.testing.assert_close(fit.coefficients,old['coefficients']['vcg'][step],rtol=1e-6,atol=1e-8)
        dec=selector.apply(fit)
        decisions={'binary_loo':dec,'fixed_half':FixedShrinkage(.5).apply(fit)}
        q=selector.last_quadratic
        if q is None:
            raise RuntimeError('Deletion fit failed; no silent seed exclusion')
        diag.append(dict(fit_n=n,seed=seed,step=step,time=float(t),
            alpha=float(dec.alpha),fallback=int(dec.fallback_event),
            loss0=float(q['loss_alpha_0']),loss1=float(q['loss_alpha_1']),
            selected_loss=float(q['binary_loss_selected']),
            maximum_archive_coefficient_error=float((fit.coefficients-old['coefficients']['vcg'][step]).abs().max())))
        for m,d in decisions.items():
            coefs[m][step]=d.coefficients
            if step in reference:
                ref=reference[step]
                v0,curv,kappa,oracle,_,_=base.ray_stats(ref,fit.coefficients)
                risk=base.risk_on_reference(ref,d.coefficients)
                cells.append(dict(fit_n=n,seed=seed,step=step,time=float(t),time_weight=base.audit_weights(200)[step],
                    method=m,alpha=float(d.alpha),fallback=int(d.fallback_event),V0=v0,risk=risk,
                    ray_regret=risk-base.risk_on_reference(ref,oracle*fit.coefficients),
                    negative_transfer=int(risk>v0),reference_type='two-shard corrected Anchor-SMC reference law'))
    base.set_seed(1_000_000+1000*n+seed)
    base.simulate_ace_plus(x0=torch.randn(n,2,device=device),v_fn_list=v,s_fn_list=s,
        gamma_list=gamma,proj_list=p,emb_list=e,sigma_fn=sigma,v_anchor=anchor,d_gamma_list=dgamma,
        n_steps=200,device=device,resample=True,ess_threshold=.7,use_ace_plus=True,
        basis_degree=2,ridge=1e-4,collect_diagnostics=True,progress=False,fit_fraction=1.,
        correction_mode='resample',risk_controller='none',diagnostic_callback=callback)
    torch.save(dict(coefficients={m:torch.stack(c) for m,c in coefs.items()},fit_n=n,seed=seed,
                    runtime_seconds=time.perf_counter()-started,source=str(args.source)),
               args.output/'schedules'/f'fit_n{n}_seed{seed}.pt')
    pd.DataFrame(cells).to_csv(args.output/'per_time'/f'n{n}_seed{seed}.csv',index=False)
    pd.DataFrame(diag).to_csv(args.output/'diagnostics'/f'n{n}_seed{seed}.csv',index=False)


def aggregate(args):
    cells=pd.concat([pd.read_csv(p) for p in (args.output/'per_time').glob('*.csv')])
    old=pd.read_csv(args.source/'per_fit_results.csv')
    rows=[]
    for (n,seed,m),f in cells.groupby(['fit_n','seed','method']):
        risk=float((f.time_weight*f.risk).sum()); anchor=float((f.time_weight*f.V0).sum())
        rows.append(dict(fit_n=n,seed=seed,method=m,risk_over_anchor=risk/anchor,
                         integrated_risk=risk,integrated_regret=float((f.time_weight*f.ray_regret).sum())))
    combined=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
    combined.to_csv(args.output/'per_fit_results.csv',index=False)
    combined.groupby(['fit_n','method']).risk_over_anchor.agg(['mean','median','max']).to_csv(args.output/'risk_summary.csv')
    endpoints=[pd.read_csv(args.source/'endpoint_results.csv')]
    endpoints += [pd.read_csv(p) for p in (args.output/'endpoint').glob('*.csv')]
    endpoint=pd.concat(endpoints,ignore_index=True)
    endpoint.to_csv(args.output/'endpoint_results.csv',index=False)
    endpoint.groupby(['deployment','fit_n','method'])[['W1','W2','MMD','TV']].mean().to_csv(args.output/'endpoint_summary.csv')
    endpoint.groupby(['deployment','fit_n','method','status']).size().to_csv(args.output/'completion_counts.csv')
    paired=[]
    for n,f in combined.groupby('fit_n'):
        pivot=f.pivot(index='seed',columns='method',values='risk_over_anchor')
        for m in ('anchor','vcg','direct_loo','loo_ridge','binary_loo','fixed_half'):
            delta=(pivot.structured_rcpt-pivot[m]).dropna().to_numpy()
            lo,hi=base.bootstrap_ci(delta)
            paired.append(dict(fit_n=n,comparison='structured_rcpt minus '+m,pairs=len(delta),mean=float(delta.mean()),ci_low=lo,ci_high=hi))
    pd.DataFrame(paired).to_csv(args.output/'paired_risk.csv',index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('results/rcpt_realized_ray_regularization_audit_20260926'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    for d in ('schedules','per_time','diagnostics','endpoint'): (args.output/d).mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path('rcpt/binary_calibration.py'),Path('rcpt/controller.py'),Path(base.__file__)]
    manifest=dict(command=sys.argv,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  torch=torch.__version__,python=sys.version,device=args.device,smoke=args.smoke,
                  source=str(args.source),start_unix=time.time(),
                  source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (args.output/'RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    _,reference=base.load_reference(args.source)
    base.DEPLOY_METHODS=NEW
    base.DISPLAY.update(binary_loo='Binary deletion-LOO',fixed_half='Fixed alpha=0.5')
    cells=[(8,0)] if args.smoke else [(n,s) for n in (8,16,32) for s in range(10)]
    for n,seed in cells:
        print(f'FIT n={n} seed={seed}',flush=True)
        schedule=args.output/'schedules'/f'fit_n{n}_seed{seed}.pt'
        if not schedule.exists(): fit_one(args,n,seed,reference)
    for n,seed in cells:
        for mode in ('proposal','smc'):
            if (args.output/'endpoint'/f'{mode}_n{n}_seed{seed}.csv').exists(): continue
            print(f'DEPLOY n={n} seed={seed} mode={mode}',flush=True)
            base.run_deploy(SimpleNamespace(fit_n=n,seed=seed,deployment=mode,torch_threads=4,
                device=args.device,output_dir=args.output,steps=200,ridge=1e-4,ess_threshold=.7,
                deploy_particles=1000 if args.smoke else 10000,metric_particles=200 if args.smoke else 2000))
    if not args.smoke: aggregate(args)
    (args.output/'COMPLETE.json').write_text(json.dumps(dict(cells=cells,smoke=args.smoke)))


if __name__=='__main__': main()
