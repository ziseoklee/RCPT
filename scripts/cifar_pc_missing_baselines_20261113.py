"""Matched missing arms for the original beta=1, gamma=1.5 PC cohort.

Historical PC deployment is preserved intentionally. This does not establish
generator equality between PF fitting and predictor-corrector deployment.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DLSM=ROOT/'image/dlsm_rcpt/vendor/dlsm_official'
sys.path.insert(0,str(DLSM))
pkg=types.ModuleType('configs');pkg.__path__=[str(DLSM/'configs')];pkg.__package__='configs'
sys.modules['configs']=pkg
import numpy as np
import pandas as pd
import torch
from image.dlsm_rcpt import weakened_anchor_pc as base
from image.dlsm_rcpt.weakened_anchor_matched_pc import generate_pc
from image.dlsm_rcpt.deployment import evaluator_outputs,independent_evaluator,polynomial_kid
from image.dlsm_rcpt.experiment import ParquetCIFAR10,class_images,marginal_states,stable_seed,terminal_accuracy
from image.dlsm_rcpt.geometry import VESchedule
from image.dlsm_rcpt.models import load_dlsm_models
from rcpt.controller import fit_weighted_vcg,RCPTRiskCalibration,NoCalibration,weighted_residual_variance
from rcpt.binary_calibration import BinaryLOOCalibration
from rcpt.ridge_path_audit import ridge_path,ETA_GRID

METHODS=('binary_loo','loo_ridge')
TIMES=((np.arange(16)+.5)/16).tolist()

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda v:float(v) if torch.is_tensor(v) else str(v)))

def restore_historical():
    from image.dlsm_rcpt import historical_pc
    path=Path(historical_pc.__file__)
    base.controlled_score=historical_pc.controlled_score
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--classes',type=int,nargs='+',default=list(range(10)))
    p.add_argument('--geometry-only',action='store_true',help='Verify and cache geometry/schedules, without any terminal generation')
    p.add_argument('--wait-cached',action='store_true',help='Consume verified class caches as they arrive; never recompute geometry')
    p.add_argument('--smoke',action='store_true',help='Class zero; full fitting protocol, four PC steps; not scientific endpoints')
    args=p.parse_args();torch.set_num_threads(2)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE').exists():return
    start=time.monotonic();h=restore_historical()
    classes=[0] if args.smoke else args.classes
    dump(out/'MANIFEST.json',dict(seed=args.seed,classes=classes,methods=METHODS,
        target_power=1,anchor_scale=1.5,n_fit=16,n_eval=128,count=32,num_times=16,
        steps=4 if args.smoke else 1000,snr=.16,ridge=1e-4,eta_grid=ETA_GRID,
        command=sys.argv,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        source=str(args.source),historical_potential_sha256=h,smoke=args.smoke,geometry_only=args.geometry_only,
        guard='No extra cap; Binary uses existing scalar training-risk fallback; selected ridge uses same fallback. eta0 raw fit equals VCG.',
        convention='Corrected PF residual at beta1/gamma1.5, all ten physical fields; frozen predictor-only transfer at factor1/2; historical log(softmax+1e-8) deployment; PF-to-PC mismatch retained.',
        ridge_selection='Weighted deletion loss; fold-local centering and trace(C)/10; ridge=1e-4+eta*scale. No learned feature normalization in this dictionary.',
        inference='Same ten prior paired seeds; outcomes do not change allocation, stopping or selection. Common-state PF-surrogate risk, not exact target-law or PC active-path risk.'))
    assets=Path(os.environ.get('RCPT_DLSM_ASSETS',str(ROOT/'image/dlsm_rcpt')))
    models=load_dlsm_models(dlsm_root=DLSM,score_checkpoint=assets/'checkpoints/cifar10_score_checkpoint.pth',
        classifier_checkpoint=assets/'checkpoints/cifar10_classifier_checkpoint.pth',device=torch.device('cuda:0'))
    schedule=VESchedule.from_config(models.config)
    train=ParquetCIFAR10(assets/'data/cifar10_train.parquet')
    test=ParquetCIFAR10(assets/'data/cifar10_test.parquet')
    evaluator=independent_evaluator(torch.device('cuda:0'))
    for c in classes:
        folder=out/f'class_{c}';folder.mkdir(exist_ok=True)
        if (folder/'COMPLETE').exists():continue
        if args.geometry_only and (folder/'GEOMETRY_COMPLETE').exists():continue
        if args.wait_cached:
            while not (folder/'GEOMETRY_COMPLETE').exists():
                print(json.dumps(dict(stage='waiting_for_verified_class_cache',seed=args.seed,class_id=c)),flush=True)
                if list(out.glob('FAILURE_*')):raise RuntimeError('Cache producer failed; preserve partial outcome')
                time.sleep(10)
        shard='classes0_4' if c<5 else 'classes5_9'
        source=args.source/shard
        if not source.is_dir():
            source=args.source  # Portable unsplit output from revision_pc.
        expected=pd.read_csv(source/'alpha.csv');expected=expected[expected['class']==c].sort_values('time_index')
        assert len(expected)==16
        coefs={m:[] for m in METHODS};paths=[];diagnostics=[]
        for kind,n,dataset in [('fit',16,train),('eval',128,test)]:
            clean=class_images(dataset,c,n,stable_seed(f'scale-{kind}',args.seed,c))
            risks=[];curves=[]
            for ti,t in enumerate(TIMES):
                existing=source/'cached_geometry'/f'class_{c}'/f'call_{ti+(16 if kind=="eval" else 0):02d}.pt'
                cache=folder/f'{kind}_{ti:02d}.pt'
                if cache.exists():data=torch.load(cache,map_location='cpu',weights_only=False)
                elif existing.exists():
                    data=torch.load(existing,map_location='cpu',weights_only=False)
                    assert abs(data['time']-t)<1e-9
                    assert data['probe_seed']==stable_seed(f'scale-{kind}-probe',args.seed,c,ti)
                    torch.save(data,cache)
                else:
                    if args.wait_cached:raise FileNotFoundError(f'Committed class cache is incomplete: {cache}')
                    states=marginal_states(clean,t=t,schedule=schedule,seed=stable_seed(f'scale-{kind}-noise',args.seed,c,ti),device=torch.device('cuda:0'))
                    g,a=base.scaled_geometry(models=models,states=states,time_value=t,target_class=c,schedule=schedule,
                        anchor_scale=1.5,probe_seed=stable_seed(f'scale-{kind}-probe',args.seed,c,ti))
                    data=dict(response=g,features=a,time=t,probe_seed=stable_seed(f'scale-{kind}-probe',args.seed,c,ti))
                    torch.save(data,cache);del states;torch.cuda.empty_cache()
                a,g=data['features'],data['response'];w=torch.ones(n,dtype=torch.float64)/n
                assert a.shape==(n,10) and torch.isfinite(a).all() and torch.isfinite(g).all()
                if kind=='fit':
                    fit=fit_weighted_vcg(a,g,w,ridge=1e-4);rc=RCPTRiskCalibration(ridge=1e-4).apply(fit)
                    checks={key:float(getattr(rc,attr)) for key,attr in [('alpha_rcpt','alpha'),('P_hat','P_hat'),('H_hat','H_hat'),('r_eff','effective_rank')]}
                    errors={key:abs(value-float(expected.iloc[ti][key])) for key,value in checks.items()}
                    passed=all(np.isclose(value,float(expected.iloc[ti][key]),rtol=1e-3,atol=1e-5) for key,value in checks.items())
                    gate=BinaryLOOCalibration(ridge=1e-4);bd=gate.apply(fit)
                    fits,best,diag=ridge_path(a,g,w,base_ridge=1e-4)
                    torch.testing.assert_close(fits[0].coefficients,fit.coefficients,rtol=0,atol=0)
                    rd=NoCalibration().apply(fits[best])
                    paths.append(fits);coefs['binary_loo'].append(bd.coefficients);coefs['loo_ridge'].append(rd.coefficients)
                    diagnostics.append(dict(class_id=c,time=t,**checks,**diag,binary_alpha=float(bd.alpha),
                        binary_fallback=bd.fallback_event,ridge_fallback=rd.fallback_event,replay_errors=errors,replay_pass=passed,
                        binary_quadratic=gate.last_quadratic))
                    dump(folder/'selection.json',diagnostics)
                    if not passed:raise RuntimeError(f'Historical fitting replay mismatch seed{args.seed} class{c} node{ti}; stop before generation')
                else:
                    v0=float(weighted_residual_variance(g,a,torch.zeros(10),w))
                    risks.append(dict(class_id=c,time=t,method='anchor',risk=v0))
                    for m in METHODS:risks.append(dict(class_id=c,time=t,method=m,risk=float(weighted_residual_variance(g,a,coefs[m][ti],w))))
                    for eta,fit in zip(ETA_GRID,paths[ti]):
                        d=NoCalibration().apply(fit)
                        curves.append(dict(class_id=c,time=t,eta=eta,risk=float(weighted_residual_variance(g,a,d.coefficients,w)),anchor=v0))
            if kind=='eval':
                pd.DataFrame(risks).to_csv(folder/'risk_per_time.csv',index=False)
                pd.DataFrame(curves).to_csv(folder/'fixed_ridge_curve.csv',index=False)
                actual=np.mean([r['risk'] for r in risks if r['method']=='anchor'])
                oldrisk=pd.read_csv(source/'risk.csv'); oldvalue=float(oldrisk[(oldrisk['class']==c)&(oldrisk.method=='anchor')].integrated_risk.iloc[0])
                dump(folder/'reference_replay.json',dict(original=oldvalue,replayed=actual,relative_error=abs(actual-oldvalue)/max(abs(oldvalue),1e-12)))
                if not np.isclose(actual,oldvalue,rtol=1e-3,atol=1e-5):raise RuntimeError('Historical Anchor reference risk mismatch')
        coefs={m:torch.stack(values) for m,values in coefs.items()}
        torch.save(dict(coefficients=coefs,node_times=TIMES,seed=args.seed),folder/'schedules.pt')
        (folder/'GEOMETRY_COMPLETE').touch()
        if args.geometry_only:
            print(json.dumps(dict(stage='verified_geometry',seed=args.seed,class_id=c,seconds=time.monotonic()-start)),flush=True)
            continue
        real=class_images(test,c,256,stable_seed('scale-target',args.seed,c))
        _,rf=evaluator_outputs(evaluator,real,device=torch.device('cuda:0'))
        rows=[]
        for m in METHODS:
            path=out/shard/'samples'/f'class_{c}';path.mkdir(parents=True,exist_ok=True)
            if (folder/f'{m}_metrics.json').exists():
                rows.append(json.loads((folder/f'{m}_metrics.json').read_text()));continue
            images,seconds,peak,finite=generate_pc(models=models,target_class=c,coefficients=coefs[m],node_times=TIMES,
                anchor_scale=1.5,count=32,seed=stable_seed('scale-deploy',args.seed,c),steps=4 if args.smoke else 1000,snr=.16)
            torch.save(images,path/f'{m}.pt')
            if not finite or not torch.isfinite(images).all():raise FloatingPointError(f'Nonfinite {m} generation')
            logits,features=evaluator_outputs(evaluator,images,device=torch.device('cuda:0'))
            row=dict(seed=args.seed,**{'class':c},method=m,count=32,finite=finite,seconds=seconds,peak_memory_mb=peak,
                independent_accuracy=float((logits.argmax(-1)==c).float().mean()),dlsm_classifier_accuracy=terminal_accuracy(models,images,c),
                evaluator_kid=polynomial_kid(features,rf))
            dump(folder/f'{m}_metrics.json',row);rows.append(row)
            print(json.dumps(row),flush=True)
        pd.DataFrame(rows).to_csv(folder/'deployment.csv',index=False)
        (folder/'COMPLETE').touch()
        dump(out/'progress.json',dict(last_class=c,elapsed_seconds=time.monotonic()-start))
    dump(out/('GEOMETRY_FINISHED.json' if args.geometry_only else 'FINISHED.json'),dict(seconds=time.monotonic()-start,smoke=args.smoke))
    (out/('GEOMETRY_COMPLETE' if args.geometry_only else 'COMPLETE')).touch()

if __name__=='__main__':
    try:main()
    except Exception:
        if '--output' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--output')+1]);path.mkdir(parents=True,exist_ok=True)
            (path/f'FAILURE_{time.time_ns()}.txt').write_text(traceback.format_exc())
        raise
