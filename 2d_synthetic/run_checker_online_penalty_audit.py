"""Online Checker penalty audit; observational callbacks, no sampler changes.

Reference risks refer to the implemented corrected Anchor-SMC reference law.
They are not exact target risks. The reference coefficient distance includes
ridge bias and online/reference distribution mismatch, not just iid variance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_checker_realized_ray_regularization_audit as base
from rcpt.controller import NoCalibration, RCPTRiskCalibration, fit_weighted_vcg

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/rcpt_realized_ray_regularization_audit_20260926'
DEFAULT = ROOT / 'results/checker_online_penalty_audit_20261110'
SIZES = (8, 16, 32)
SEEDS = tuple(range(26111000, 26111010))
DRIVERS = ('vcg', 'structured_rcpt')
RIDGE = 1e-4
PINV_RTOL = 1e-10


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moments(a, g, w):
    a, g = a.double(), g.reshape(-1).double()
    w = w.reshape(-1).double(); w = w / w.sum()
    ma, mg = w @ a, w @ g
    ac, gc = a-ma, g-mg
    return dict(C=ac.T @ (w[:, None]*ac), d=ac.T @ (w*gc), V0=w @ gc.square(), ma=ma, mg=mg)


def combine(ms):
    ma = sum(m['ma'] for m in ms)/len(ms)
    mg = sum(m['mg'] for m in ms)/len(ms)
    return dict(ma=ma, mg=mg,
        C=sum(m['C']+torch.outer(m['ma']-ma, m['ma']-ma) for m in ms)/len(ms),
        d=sum(m['d']+(m['ma']-ma)*(m['mg']-mg) for m in ms)/len(ms),
        V0=sum(m['V0']+(m['mg']-mg)**2 for m in ms)/len(ms))


def risk(m, l):
    return float(m['V0'] + 2*m['d'] @ l + l @ m['C'] @ l)


def ray(m, l):
    q = max(0., float(l @ m['C'] @ l))
    cross = float(m['d'] @ l)
    kappa = q + cross
    tol = 1e-12*max(float(m['V0']), q, abs(cross), 1e-30)
    alpha = float(np.clip(-cross/q, 0, 1)) if q > tol else float(q+2*cross < -tol)
    return q, kappa, alpha, tol


def simulate(problem, gamma, n, seed, driver, device, callback=None):
    base.set_seed(seed)
    v, s, p, e, sigma, anchor, dg = problem
    return base.simulate_ace_plus(x0=torch.randn(n, 2, device=device),
        v_fn_list=v, s_fn_list=s, gamma_list=gamma, proj_list=p, emb_list=e,
        sigma_fn=sigma, v_anchor=anchor, d_gamma_list=dg, n_steps=200,
        device=device, resample=True, ess_threshold=.7, use_ace_plus=driver != 'anchor',
        basis_degree=2, ridge=RIDGE, lambda_clip=None, collect_diagnostics=True,
        progress=False, fit_fraction=1., correction_mode='resample',
        risk_controller='rcpt' if driver == 'structured_rcpt' else 'none',
        rcpt_loo_method='deletion', diagnostic_callback=callback)


def prepare(out):
    config = dict(sizes=SIZES, seeds=SEEDS, drivers=DRIVERS, steps=200,
        reference_seeds=[910001, 910002], reference_particles=16384,
        target='Checker A=B=1', schedules=['cos_t','ddpm_linear','default_linear'],
        gamma='[1+30*t*(1-t)+2*t,1,-1]', sigma=.5,
        dictionary='12 coordinate monomial fields, total degree<=2', ridge=RIDGE,
        coefficient_clip=None, residual_tolerance=1e-8, pinv_rtol=PINV_RTOL,
        ess_threshold=.7, resampling_window='0<t<0.85 (existing sampler default)',
        bootstrap_seed=261110, bootstrap_draws=10000,
        checkpoint='all 200 pre-transition fits; flag event k and next fit k+1',
        primary_replication_unit='whole independent SMC run',
        reference='equal mixture of two corrected Anchor-SMC empirical laws',
        smoke_seed=26111999, source=str(SOURCE))
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == json.loads(json.dumps(config))
    else:
        dump(out/'config.json',config)
    files=[Path(__file__),Path(base.__file__),ROOT/'2d_synthetic/ace_lib/ace_plus.py',
           ROOT/'2d_synthetic/ace_plus_eval_script.py',ROOT/'rcpt/controller.py']
    files += sorted((ROOT/'2d_synthetic/PretrainedToyModels').glob('*.pth'))
    if not (out/'RUN_MANIFEST.json').exists():
        dump(out/'RUN_MANIFEST.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            command=sys.argv,python=sys.version,torch=torch.__version__,numpy=np.__version__,
            hostname=platform.node(),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in files},
            reference_hashes={f.name:sha(f) for f in SOURCE.glob('reference_shard_*.pt')},
            dirty_worktree=True,started_unix=time.time()))
    return config


def reference(args, problem, gamma):
    """Verify archive metadata AND numerical native replay before using it."""
    checks=[]; all_m=[]
    for sid in (0,1):
        old=torch.load(SOURCE/f'reference_shard_{sid}.pt',map_location='cpu',weights_only=False)
        meta=old['metadata']
        assert meta['schedule_combination']==['cos_t','ddpm_linear','default_linear']
        assert meta['steps']==200 and meta['basis_degree']==2 and meta['ridge']==RIDGE
        assert meta['ess_threshold']==.7 and old['particles']==16384 and old['seed']==910001+sid
        assert set(old['nodes'])==set(base.AUDIT_INDICES)
        ms={}; comparisons=[]; start=time.perf_counter()
        def cb(k,t,a,g,w):
            # Archive compatibility checks on full arrays, not just aggregate risk.
            if k in old['nodes']:
                ref=old['nodes'][k]
                assert abs(t-ref['time']) < 1e-8
                for key,value in [('features',a),('response',g.reshape(-1)),('weights',w.reshape(-1).double()/w.double().sum())]:
                    actual=value.detach().cpu().to(ref[key].dtype)
                    expected=ref[key]
                    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
                    comparisons.append(dict(step=k,quantity=key,max_abs=float((actual-expected).abs().max())))
                # Reuse archived observations only after the check passes.
                m=moments(ref['features'],ref['response'],ref['weights'])
            else:
                m={key:value.cpu() for key,value in moments(a,g,w).items()}
            ms[k]=m
        result=simulate(problem,gamma,16384,old['seed'],'anchor',args.device,cb)
        all_m.append(ms)
        checks.append(dict(shard=sid,passed=True,comparisons=comparisons,
            runtime_seconds=time.perf_counter()-start,resamples=len(result[4]),
            min_ess=min(d['ess_after_increment'] for d in result[5])))
        pd.DataFrame(result[5]).to_csv(args.output/f'reference_diagnostics_{sid}.csv',index=False)
        del result
    pooled={k:combine([m[k] for m in all_m]) for k in range(200)}
    torch.save(dict(pooled=pooled,shards=all_m),args.output/'reference_moments.pt')
    dump(args.output/'REFERENCE_COMPATIBILITY.json',dict(passed=True,checks=checks,
        limitations='Numerical replay verifies current target/schedule/dictionary/response compatibility; does not certify exact learned target density or all historical source identity.'))
    rows=[]
    for k in range(200):
        a,b=[m[k] for m in all_m]; pool=pooled[k]
        la=-torch.linalg.pinv(a['C'],hermitian=True,rtol=PINV_RTOL)@a['d']
        lb=-torch.linalg.pinv(b['C'],hermitian=True,rtol=PINV_RTOL)@b['d']
        rows.append(dict(step=k,time=k/200,V0_shard0=float(a['V0']),V0_shard1=float(b['V0']),
            V0_relative_gap=float(abs(a['V0']-b['V0'])/pool['V0'].clamp_min(1e-30)),
            optimum_C_distance=float((la-lb)@pool['C']@(la-lb)),
            covariance_relative_gap=float(torch.linalg.norm(a['C']-b['C'])/torch.linalg.norm(pool['C']).clamp_min(1e-30))))
    pd.DataFrame(rows).to_csv(args.output/'reference_shard_disagreement.csv',index=False)


def run_one(args, problem, gamma, refs, n, seed, driver, smoke=False):
    directory=args.output/('smoke' if smoke else 'runs')/f'n{n}_{driver}_seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'status.json').exists(): return
    rows=[]; fit_cache=[]; start=time.perf_counter()
    selector=RCPTRiskCalibration(ridge=RIDGE)
    def cb(k,t,a,g,w):
        fit=fit_weighted_vcg(a,g,w,ridge=RIDGE)
        vcg=NoCalibration().apply(fit,coefficient_clip=None)
        rcpt=selector.apply(fit,coefficient_clip=None)
        l=fit.coefficients.detach().cpu(); lr=rcpt.coefficients.detach().cpu(); lv=vcg.coefficients.detach().cpu()
        m=refs['pooled'][k]; C=m['C']; d=m['d']
        optimum=-torch.linalg.pinv(C,hermitian=True,rtol=PINV_RTOL)@d
        ridgeopt=-torch.linalg.solve(C+RIDGE*torch.eye(12,dtype=C.dtype),d)
        error=float((l-optimum)@C@(l-optimum)); ridgeerror=float((l-ridgeopt)@C@(l-ridgeopt))
        q,kappa,alpha,tol=ray(m,l)
        oracle=risk(m,alpha*l); v0=float(m['V0']); vr=risk(m,lr); vv=risk(m,lv)
        gain=float(rcpt.empirical_gain); penalty=float(rcpt.P_hat)
        expected_penalty=float(rcpt.loo_residual*rcpt.effective_rank/rcpt.regression_effective_count)
        assert abs(penalty-expected_penalty) <= 1e-8*max(1,penalty)
        eig=torch.linalg.eigvalsh(C)
        row=dict(n=n,seed=seed,driver=driver,step=k,time=t,dt=.005,V0=v0,
            q=q,kappa=kappa,kappa_negative=int(kappa<0),S=gain,P_hat=penalty,
            reference_coefficient_error=error,ridge_reference_error=ridgeerror,
            reference_ridge_bias=float((ridgeopt-optimum)@C@(ridgeopt-optimum)),
            reference_optimal_risk=risk(m,optimum),reference_rank=int((eig>eig.max()*PINV_RTOL).sum()),
            alpha=float(rcpt.alpha),alpha_oracle=alpha,ray_tolerance=tol,
            selected_pre_guard_risk=risk(m,float(rcpt.alpha)*l),selected_actual_risk=vr,
            vcg_raw_risk=risk(m,l),vcg_guarded_risk=vv,oracle_risk=oracle,
            ray_regret=risk(m,float(rcpt.alpha)*l)-oracle,actual_regret=vr-oracle,
            harmful_vcg_raw=int(risk(m,l)>v0+tol),harmful_vcg_guarded=int(vv>v0+tol),
            harmful_rcpt=int(vr>v0+tol),false_activation=int(float(rcpt.alpha)>0 and vr>v0+tol),
            activation=int(float(rcpt.alpha)>0),N_eff=float(rcpt.regression_effective_count),
            r_eff=float(rcpt.effective_rank),loo_residual=float(rcpt.loo_residual),
            P_minus_kappa=penalty-kappa,S_minus_q=gain-q,
            vcg_fallback=int(vcg.fallback_event),rcpt_fallback=int(rcpt.fallback_event),
            vcg_clip=int(vcg.clip_event),rcpt_clip=int(rcpt.clip_event),
            rcpt_off_ray_norm=float(torch.linalg.norm(lr-float(rcpt.alpha)*l)))
        for sid,shard in enumerate(refs['shards']):
            sm=shard[k]; sl=-torch.linalg.pinv(sm['C'],hermitian=True,rtol=PINV_RTOL)@sm['d']
            row[f'coefficient_error_shard{sid}']=float((l-sl)@sm['C']@(l-sl))
            row[f'rcpt_risk_shard{sid}']=risk(sm,lr)
        rows.append(row)
        fit_cache.append(dict(step=k,features=a.detach().cpu(),response=g.detach().cpu(),weights=w.detach().cpu(),
            raw=l,vcg_guarded=lv,structured=lr))
    try:
        result=simulate(problem,gamma,n,seed,driver,args.device,cb)
        diagnostics=pd.DataFrame(result[5]); events=set(result[4])
        assert len(rows)==200
        for row,d in zip(rows,result[5]):
            assert row['step']==d['step']
            for key in ('ess_before','ess_after_increment','resampled','unique_ancestors'):
                row[key]=d[key]
            row['ancestors_before']=n if row['step']==0 else result[5][row['step']-1]['unique_ancestors']
            row['post_resample_fit']=int(row['step']-1 in events)
            row['before_resample_transition']=int(row['step'] in events)
            row['near_event']=int(any(row['step']+offset in events for offset in (-1,0,1)))
            # Actual simulator fit and observational diagnostic must agree.
            observed=fit_cache[row['step']]['structured' if driver=='structured_rcpt' else 'vcg_guarded']
            assert np.isclose(float(torch.linalg.norm(observed)),d['coefficient_norm'],rtol=1e-6,atol=1e-8)
            if driver=='structured_rcpt': assert np.isclose(row['alpha'],d['alpha'],rtol=1e-6,atol=1e-8)
        torch.save(dict(fits=fit_cache,samples=result[0].cpu(),logweights=result[1].cpu(),
            sample_history=result[3],resampling_steps=result[4]),directory/'artifacts.pt')
        diagnostics.to_csv(directory/'sampler_diagnostics.csv',index=False)
        status=dict(status='complete',n=n,seed=seed,driver=driver,seconds=time.perf_counter()-start,
            resamples=len(events),terminal_ancestors=result[5][-1]['unique_ancestors'])
    except Exception:
        status=dict(status='failed',n=n,seed=seed,driver=driver,seconds=time.perf_counter()-start,
            error=traceback.format_exc(),completed_callbacks=len(rows))
        torch.save(dict(fits=fit_cache),directory/'partial_artifacts.pt')
    pd.DataFrame(rows).to_csv(directory/'per_time.csv',index=False)
    dump(directory/'status.json',status)
    print(json.dumps(status),flush=True)
    if smoke and status['status']!='complete': raise RuntimeError(status['error'])
    return status


def aggregate(out):
    statuses=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*/status.json'))]
    dump(out/'failures.json',[s for s in statuses if s['status']!='complete'])
    pd.DataFrame(statuses).to_csv(out/'runtime_and_status.csv',index=False)
    frames=[pd.read_csv(p.parent/'per_time.csv') for p in sorted((out/'runs').glob('*/status.json'))
            if json.loads(p.read_text())['status']=='complete']
    if not frames: return
    data=pd.concat(frames,ignore_index=True); data.to_csv(out/'per_time_results.csv',index=False)
    means=('P_hat','reference_coefficient_error','ridge_reference_error','reference_ridge_bias',
        'q','kappa','S','alpha','alpha_oracle','ray_regret','actual_regret',
        'harmful_vcg_raw','harmful_vcg_guarded','harmful_rcpt','activation','false_activation','N_eff')
    runs=[]
    for (n,driver,seed),f in data.groupby(['n','driver','seed']):
        row=dict(n=n,driver=driver,seed=seed,**{m:float((f[m]*f.dt).sum()) for m in means})
        anchor=float((f.V0*f.dt).sum())
        for label,key in [('vcg','vcg_guarded_risk'),('rcpt','selected_actual_risk'),('ray_oracle','oracle_risk')]:
            row[label+'_risk_ratio']=float((f[key]*f.dt).sum()/anchor)
        row['P_over_error']=row['P_hat']/max(row['reference_coefficient_error'],1e-30)
        row['normalized_regret']=row['actual_regret']/anchor
        row['resamples']=int(f.resampled.sum()); row['terminal_ancestors']=int(f.unique_ancestors.iloc[-1])
        runs.append(row)
    runs=pd.DataFrame(runs); runs.to_csv(out/'per_run_results.csv',index=False)
    # Every bootstrap draw resamples complete independent runs, never time cells.
    rng=np.random.default_rng(261110); summaries=[]
    metrics=list(means)+['P_over_error','normalized_regret','vcg_risk_ratio','rcpt_risk_ratio','ray_oracle_risk_ratio','resamples','terminal_ancestors']
    for (n,driver),f in runs.groupby(['n','driver']):
        idx=rng.integers(0,len(f),(10000,len(f)))
        for metric in metrics:
            values=f[metric].to_numpy(); lo,hi=np.quantile(values[idx].mean(1),[.025,.975])
            summaries.append(dict(n=n,driver=driver,metric=metric,runs=len(f),mean=values.mean(),ci_low=lo,ci_high=hi))
        pv=f.P_hat.to_numpy(); ev=f.reference_coefficient_error.to_numpy()
        ratio=pv[idx].mean(1)/np.maximum(ev[idx].mean(1),1e-30)
        lo,hi=np.quantile(ratio,[.025,.975])
        summaries.append(dict(n=n,driver=driver,metric='ratio_mean_P_to_mean_error',runs=len(f),
            mean=pv.mean()/max(ev.mean(),1e-30),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(summaries); summary.to_csv(out/'aggregate_ci.csv',index=False)
    # Fixed-time expectations: P estimates expected error, not one realized error.
    data.groupby(['n','driver','step','time'])[list(means)].mean().reset_index().to_csv(out/'fixed_time_expectations.csv',index=False)
    # Event-aligned analysis first averages within each run; overlapping windows stay descriptive.
    erows=[]
    for (n,driver,seed),f in data.groupby(['n','driver','seed']):
        lookup=f.set_index('step'); events=f.loc[f.resampled==1,'step'].astype(int)
        for offset in (-1,0,1,2):
            at=[k+offset for k in events if k+offset in lookup.index]
            if not at: continue
            sub=lookup.loc[at]
            erows.append(dict(n=n,driver=driver,seed=seed,offset=offset,events=len(at),
                **{k:float(sub[k].mean()) for k in ('P_hat','reference_coefficient_error','N_eff','ancestors_before','alpha','actual_regret')}))
    event=pd.DataFrame(erows); event.to_csv(out/'event_aligned_per_run.csv',index=False)
    if len(event):
        es=[]
        for (n,driver,offset),f in event.groupby(['n','driver','offset']):
            idx=rng.integers(0,len(f),(10000,len(f)))
            for m in ('P_hat','reference_coefficient_error','N_eff','ancestors_before','alpha','actual_regret'):
                v=f[m].to_numpy(); lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
                es.append(dict(n=n,driver=driver,offset=offset,metric=m,runs=len(f),mean=v.mean(),ci_low=lo,ci_high=hi))
        pd.DataFrame(es).to_csv(out/'event_aligned_ci.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (out/'figures').mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for n,f in data.groupby('n'):
        axes[0].scatter(f.reference_coefficient_error,f.P_hat,s=3,alpha=.12,label=f'N={n}')
        axes[1].scatter(f.kappa,f.P_hat,s=3,alpha=.12)
        axes[2].scatter(f.alpha_oracle,f.alpha,s=3,alpha=.12)
    for ax in axes: ax.axline((0,0),(1,1),color='black',lw=.8)
    for ax in axes[:2]: ax.set_xscale('symlog',linthresh=1e-4); ax.set_yscale('symlog',linthresh=1e-4)
    axes[0].set(xlabel='Reference coefficient error',ylabel='Estimated P'); axes[0].legend()
    axes[1].set(xlabel='Realized kappa (signed)',ylabel='Estimated P')
    axes[2].set(xlabel='Diagnostic ray oracle alpha',ylabel='Structured alpha')
    fig.tight_layout(); fig.savefig(out/'figures/calibration.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(2,len(SIZES),figsize=(4*len(SIZES),6),sharex=True,squeeze=False)
    for i,driver in enumerate(DRIVERS):
        for j,n in enumerate(SIZES):
            f=data[(data.n==n)&(data.driver==driver)].groupby('time')[['P_hat','reference_coefficient_error']].mean()
            ax=axes[i,j]
            ax.plot(f.index,f.P_hat,label='mean estimated P')
            ax.plot(f.index,f.reference_coefficient_error,label='mean coefficient error')
            ax.set_yscale('symlog',linthresh=1e-4); ax.set_title(f'{driver}, N={n}')
            ax.set_xlabel('Generation time'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/'figures/fixed_time_penalty.png',dpi=180); plt.close(fig)
    planned=len(SIZES)*len(SEEDS)*len(DRIVERS)
    lines=['# Online Checker penalty audit','',f'Completed {len(runs)}/{planned} planned runs; failed {sum(s["status"]!="complete" for s in statuses)}. Pending {planned-len(statuses)}.','',
        'Reference = two 16,384-particle corrected Anchor-SMC shards, replay-verified at all21 archived nodes and extended to all200 native times. Not exact target-law risk. All uncertainty below resamples whole SMC runs; fixed reference uncertainty is separate.','',
        '| N | Online driver | Runs | mean P | mean coefficient error | mean P/error per run | VCG risk/Anchor | RCPT risk/Anchor | normalized RCPT ray regret |',
        '|---|---|---|---|---|---|---|---|---|']
    for (n,driver),f in runs.groupby(['n','driver']):
        m=f.mean(numeric_only=True)
        lines.append(f'|{n}|{driver}|{len(f)}|{m.P_hat:.5g}|{m.reference_coefficient_error:.5g}|{m.P_over_error:.4g}|{m.vcg_risk_ratio:.4g}|{m.rcpt_risk_ratio:.4g}|{m.normalized_regret:.4g}|')
    lines += ['', '## Expected-penalty calibration and harmful updates', '',
        'Ratio below is mean integrated P divided by mean integrated coefficient error, with a whole-run bootstrap interval. Harm is the mean fraction of native steps harmful under the independent reference, not the fraction of failed trajectories.', '',
        '|N|Driver|Ratio of means [95% CI]|VCG harmful steps|RCPT harmful steps|Mean resamples|Mean terminal ancestors|',
        '|---|---|---|---|---|---|---|']
    for (n,driver),f in runs.groupby(['n','driver']):
        s=summary[(summary.n==n)&(summary.driver==driver)&(summary.metric=='ratio_mean_P_to_mean_error')].iloc[0]
        lines.append(f'|{n}|{driver}|{s["mean"]:.4g} [{s.ci_low:.4g},{s.ci_high:.4g}]|{f.harmful_vcg_guarded.mean():.3f}|{f.harmful_rcpt.mean():.3f}|{f.resamples.mean():.2f}|{f.terminal_ancestors.mean():.2f}|')
    lines += ['', '## Interpretation boundaries', '',
        '- P is an expected-estimation-risk proxy. Realized kappa is different; neither is validated by agreement with the other. Compare fixed-time averages across runs as well as integrated per-run values.',
        '- Coefficient error is (lambda_hat-lambda_reference)^T C_reference (lambda_hat-lambda_reference), with unregularized reference pseudoinverse rtol1e-10. It includes ridge bias, finite reference error and online/reference law mismatch. Distance to the ridge reference optimum is separately saved; this is not a causal isolation of resampling dependence.',
        '- VCG and RCPT risks in a driver row evaluate counterfactual decisions on the SAME online fit, under independent reference moments. They are not endpoint outcomes or a pooled comparison between different active paths.',
        '- Both drivers retain the existing no-cap convention and the SAME training-residual fallback tolerance1e-8. Raw and guarded VCG risks and pre-/post-guard RCPT risks are separate. No new clipping is introduced.',
        '- Event offset0 is the pre-transition fit before the transition triggering resampling. Offset+1 is the next fit after propagation/resampling, at a different time. This is not a same-state causal intervention. Event analysis is conditional on runs with events; offsets are averaged within runs before bootstrap.',
        '- Nominal percentile95% intervals use10,000 whole-run bootstrap draws, unadjusted for multiple comparisons. Ten independent seeds, not200 time cells, are replication units. Reference shard disagreement does not bound model, PDE, finite-step FK or normalization bias.',
        '- Archived features are reused only after full-array replay agreement; non-archived nodes use the same replay. Learned experts and path-integrated log densities prevent claiming normalized quadrature or exact target marginals.',
        '- Failed runs remain in runtime_and_status.csv and failures.json; completed-run summaries do not assign zero risk to failures. No downstream outcomes or reference moments tune any controller.',
        '', 'Full results: per_time_results.csv, per_run_results.csv, aggregate_ci.csv, fixed_time_expectations.csv, event_aligned_per_run.csv, event_aligned_ci.csv, reference_shard_disagreement.csv. Per-run artifacts retain fitting features, weights, coefficients, trajectories and diagnostics.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def smoke(args,problem,gamma,refs):
    status=run_one(args,problem,gamma,refs,8,26111999,'structured_rcpt',smoke=True)
    folder=args.output/'smoke/n8_structured_rcpt_seed26111999'
    saved=torch.load(folder/'artifacts.pt',weights_only=False)
    # Independent direct feature-variance check, not the moments helper twice.
    old=torch.load(SOURCE/'reference_shard_0.pt',weights_only=False,map_location='cpu')
    maxerr=0.
    for k in (0,100,199):
        r=old['nodes'][k]; m=refs['shards'][0][k]; l=saved['fits'][k]['raw']
        for alpha in (0,.25,.5,1):
            direct=float(base.weighted_var(r['response'].double()+r['features'].double()@(alpha*l),r['weights']))
            predicted=risk(m,alpha*l)
            np.testing.assert_allclose(direct,predicted,rtol=1e-8,atol=1e-8)
            maxerr=max(maxerr,abs(direct-predicted))
    # Passive diagnostics cannot alter states or the RNG stream.
    plain=simulate(problem,gamma,8,26111999,'structured_rcpt',args.device)
    torch.testing.assert_close(plain[0].cpu(),saved['samples'],atol=0,rtol=0)
    torch.testing.assert_close(plain[1].cpu(),saved['logweights'],atol=0,rtol=0)
    dump(args.output/'SMOKE_PASS.json',dict(passed=True,quadratic_max_abs_error=maxerr,
        passive_endpoint_bitwise_equal=True,runtime_seconds=status['seconds'] if status else None))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['reference','smoke','run','aggregate'])
    parser.add_argument('--output',type=Path,default=DEFAULT); parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--partition',type=int,default=0); parser.add_argument('--partitions',type=int,default=1)
    args=parser.parse_args(); torch.set_num_threads(2); prepare(args.output)
    if args.stage=='aggregate': aggregate(args.output); return
    problem,gamma,_=base.setup_problem(torch.device(args.device))
    if args.stage=='reference': reference(args,problem,gamma); return
    refs=torch.load(args.output/'reference_moments.pt',weights_only=False,map_location='cpu')
    if args.stage=='smoke': smoke(args,problem,gamma,refs); return
    assert json.loads((args.output/'SMOKE_PASS.json').read_text())['passed']
    jobs=[(n,s,d) for n in SIZES for s in SEEDS for d in DRIVERS]
    for i,(n,s,d) in enumerate(jobs):
        if i % args.partitions != args.partition: continue
        run_one(args,problem,gamma,refs,n,s,d)
    dump(args.output/f'PARTITION_{args.partition}_DONE.json',dict(finished_unix=time.time()))
    if args.partitions==1: aggregate(args.output)


if __name__=='__main__': main()
