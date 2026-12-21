"""Add only adaptive-ridge generation to the corrected matched PF cohort.

The historical runner is imported, not edited. Internal fixed-ridge dispatch
is replaced only within this process and explicitly renamed in new artifacts.
"""
import argparse
import json
import sys
from pathlib import Path
import torch
from rcpt.ridge_path_audit import ridge_path,ETA_GRID
from rcpt.controller import weighted_residual_variance,RCPTRiskCalibration
from . import matched_pflow_scale as runner


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    opts=p.parse_args();torch.set_num_threads(2)
    old=json.loads((opts.source/'manifest.json').read_text())
    originalfit=runner.fit_weighted_vcg;originalgeo=runner.scaled_geometry
    originalgenerate=runner.generate
    selections=[];fits_by_cell={};curves=[];geometry_calls=0;cached={}
    classes=old['classes'][:1] if opts.smoke else old['classes']
    num_times=2 if opts.smoke else old['num_times'];n_eval=4 if opts.smoke else old['n_eval']
    fitcells=len(classes)*num_times
    def geometry(**kw):
        nonlocal geometry_calls
        g,a=originalgeo(**kw);idx=geometry_calls;geometry_calls+=1
        c=kw['target_class'];ti=idx%num_times
        key=(c,ti);aux=[j for j in range(a.shape[1]) if j!=c]
        ref=g+(old['target_power']-old['anchor_scale'])*a[:,c]
        if idx<fitcells:
            cached['key']=key
            torch.save(dict(features=a.cpu(),response=g.cpu(),reference_response=ref.cpu(),
                            time=kw['time_value'],probe_seed=kw['probe_seed']),
                       opts.output/f'geometry_fit_c{c}_t{ti}.pt')
        else:
            w=torch.ones(len(g))/len(g)
            v0=float(weighted_residual_variance(ref,a[:,aux],torch.zeros(len(aux)),w))
            for eta,fit in zip(ETA_GRID,fits_by_cell[key]):
                coef,guard=runner.l2_guard(fit.coefficients,old['coefficient_l2_cap'])
                risk=float(weighted_residual_variance(ref,a[:,aux],coef,w))
                decision=RCPTRiskCalibration(ridge=selections[(classes.index(c)*num_times)+ti]['physical_ridges'][list(ETA_GRID).index(eta)]).apply(fit)
                rc,rg=runner.l2_guard(decision.coefficients,old['coefficient_l2_cap'])
                curves.append(dict(class_id=c,time=kw['time_value'],eta=eta,
                    anchor_variance=v0,ridge_variance=risk,guard_scale=guard,
                    structured_at_same_ridge_variance=float(weighted_residual_variance(ref,a[:,aux],rc,w)),
                    structured_alpha=float(decision.alpha),structured_guard_scale=rg,
                    scope='common class-conditional noised test images; not exact beta-tilted target'))
            torch.save(dict(features=a.cpu(),response=g.cpu(),time=kw['time_value']),
                       opts.output/f'geometry_eval_c{c}_t{ti}.pt')
            runner.write_csv(opts.output/'ridge_path_common_state.csv',curves)
        return g,a
    def fitting(a,g,w,**kw):
        if kw.get('ridge')==1e-3 and a.shape[1]==9:
            fits,best,diag=ridge_path(a,g,w,base_ridge=old['ridge'])
            key=cached['key'];fits_by_cell[key]=fits
            selections.append(dict(class_id=key[0],time_index=key[1],**diag))
            (opts.output/'ridge_selection.json').write_text(json.dumps(selections))
            return fits[best]
        return originalfit(a,g,w,**kw)
    checked=False
    def generate(**kw):
        nonlocal checked
        if not checked and not opts.smoke:
            new=torch.load(opts.output/'schedules.pt',weights_only=False)
            historical=torch.load(opts.source/'schedules.pt',weights_only=False)
            errors={}
            for c in classes:
                for method in ['aligned_vcg_guarded','aligned_rcpt_guarded','ideal_target']:
                    x=new[c][method];y=historical[c][method]
                    errors[f'{c}_{method}']=float((x-y).norm()/y.norm().clamp_min(1e-12))
            (opts.output/'historical_replay.json').write_text(json.dumps(errors,indent=2))
            if max(errors.values())>1e-4:raise RuntimeError('Historical schedule replay >1e-4; stop before deployment')
            checked=True
        return originalgenerate(**kw)
    runner.scaled_geometry=geometry;runner.fit_weighted_vcg=fitting;runner.generate=generate
    sys.argv=['matched-pflow','--output',str(opts.output),'--seed',str(old['seed']),
        '--n-fit',str(old['n_fit']),'--n-eval',str(n_eval),'--num-times',str(num_times),
        '--count',str(2 if opts.smoke else old['count']),'--target-count','256',
        '--steps',str(4 if opts.smoke else old['steps']),'--batch-size','16',
        '--anchor-scale',str(old['anchor_scale']),'--target-power',str(old['target_power']),
        '--ridge',str(old['ridge']),'--coefficient-l2-cap',str(old['coefficient_l2_cap']),
        '--classes',*[str(c) for c in classes],'--deploy-methods','aligned_ridge1e3_guarded','--device','cuda:0']
    runner.main()
    # Replace the private dispatch name everywhere in the new output only.
    alias='aligned_ridge1e3_guarded';name='aligned_loo_ridge_guarded'
    for path in list(opts.output.glob('*.json'))+list(opts.output.glob('*.csv')):
        path.write_text(path.read_text().replace(alias,name))
    schedules=torch.load(opts.output/'schedules.pt',weights_only=False)
    for values in schedules.values():values[name]=values.pop(alias)
    torch.save(schedules,opts.output/'schedules.pt')
    for path in opts.output.glob('samples/*/'+alias+'.*'):path.rename(path.with_name(path.name.replace(alias,name)))
    (opts.output/'adapter.json').write_text(json.dumps(dict(source=str(opts.source),
        eta_grid=ETA_GRID,base_ridge=old['ridge'],internal_dispatch=alias,actual_method=name,
        selection='weighted centered deletion prediction only',smoke=opts.smoke),indent=2))
    (opts.output/'complete').touch()

if __name__=='__main__':main()
