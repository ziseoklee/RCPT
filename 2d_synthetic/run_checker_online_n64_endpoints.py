"""Prespecified N64 extension plus small-population online endpoint audit.

Old runs are reused, not regenerated. Primary endpoints retain terminal weights;
the secondary equal-N readout reuses the historical metric helper unchanged.
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import ot
import pandas as pd
import torch

import run_checker_online_penalty_audit as audit
from ace_lib.metrics.export import compute_sample_based_metrics
from ace_lib.sample_data import ground_truth_hcg

SOURCE=audit.DEFAULT
OUT=SOURCE/'n64_terminal_extension'
SIZES=(8,16,32,64)
METHODS=('anchor','vcg','iid_target_floor','structured_rcpt')


def kernel(x,y):
    d=torch.cdist(x.double(),y.double()).square()
    k=torch.zeros_like(d)
    for sigma in 10**np.linspace(-2,0,10): k+=torch.exp(-d/(2*sigma*sigma))
    return k


def weighted_metrics(x,w,y,yy=None):
    x=x.double(); y=y.double(); w=w.reshape(-1).double(); w=w/w.sum()
    v=np.full(len(y),1/len(y)); d=torch.cdist(x,y).numpy()
    W1=ot.emd2(w.numpy(),v,d,numItermax=10000000)
    W2=np.sqrt(ot.emd2(w.numpy(),v,d*d,numItermax=10000000))
    if yy is None: yy=float(kernel(y,y).mean())
    mmd=float(w@kernel(x,x)@w-2*(w@kernel(x,y).mean(1))+yy)
    return dict(W1=float(W1),W2=float(W2),MMD2=mmd)


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(source=str(SOURCE),sizes=SIZES,seeds=audit.SEEDS,new_penalty_sizes=[64],
        new_anchor_sizes=SIZES,target_reference_count=2000,target_seed_offset=30000000,
        floor_seed_offset='40000000 + 1000*N + seed',readout_seed_offset=50000000,
        metrics='exact weighted W1/W2 and biased weighted sum-of-ten-RBF MMD2',
        secondary='paper helper after systematic N-particle weighted readout, N-target samples',
        histogram_TV='diagnostic only: 200x200 bins severely undersampled at N<=64',
        interpretation='online SMC endpoints, not frozen fit/deploy or proposal-only',
        bootstrap='10000 whole-seed draws, seed261110; no independent-particle CI')
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==json.loads(json.dumps(cfg))
    else: audit.dump(out/'config.json',cfg)
    if not (out/'RUN_MANIFEST.json').exists():
        files=[Path(__file__),Path(audit.__file__),Path(audit.base.__file__),audit.ROOT/'2d_synthetic/ace_lib/metrics/export.py',audit.ROOT/'2d_synthetic/ace_lib/sample_data.py']
        audit.dump(out/'RUN_MANIFEST.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            command=sys.argv,python=sys.version,torch=torch.__version__,start_unix=time.time(),
            source_hashes={str(p):audit.sha(p) for p in files},reference_hash=audit.sha(SOURCE/'reference_moments.pt')))


def anchors(args,problem,gamma,n,seed):
    folder=args.output/'anchor_runs'/f'n{n}_seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'status.json').exists(): return
    start=time.perf_counter()
    try:
        result=audit.simulate(problem,gamma,n,seed,'anchor',args.device)
        torch.save(dict(samples=result[0].cpu(),logweights=result[1].cpu(),resampling_steps=result[4]),folder/'artifacts.pt')
        pd.DataFrame(result[5]).to_csv(folder/'sampler_diagnostics.csv',index=False)
        status=dict(status='complete',n=n,seed=seed,driver='anchor',seconds=time.perf_counter()-start)
    except Exception:
        status=dict(status='failed',n=n,seed=seed,driver='anchor',error=traceback.format_exc(),seconds=time.perf_counter()-start)
    audit.dump(folder/'status.json',status); print(json.dumps(status),flush=True)


def get_folder(out,n,seed,method):
    if method=='anchor': return out/'anchor_runs'/f'n{n}_seed{seed}'
    root=out if n==64 else SOURCE
    return root/'runs'/f'n{n}_{method}_seed{seed}'


def evaluate(out):
    rows=[]; failures=[]
    for seed in audit.SEEDS:
        audit.base.set_seed(30000000+seed)
        target=ground_truth_hcg(2000,cond_A=1,cond_B=1).double()
        yy=float(kernel(target,target).mean())
        for n in SIZES:
            for method in METHODS:
                try:
                    if method=='iid_target_floor':
                        audit.base.set_seed(40000000+1000*n+seed)
                        samples=ground_truth_hcg(n,cond_A=1,cond_B=1).double()
                        logw=torch.zeros(n,dtype=torch.float64); events=0; ancestors=n
                    else:
                        folder=get_folder(out,n,seed,method)
                        status=json.loads((folder/'status.json').read_text())
                        if status['status']!='complete': raise RuntimeError(status)
                        saved=torch.load(folder/'artifacts.pt',map_location='cpu',weights_only=False)
                        samples=saved['samples'].double(); logw=saved['logweights'].reshape(-1).double()
                        events=len(saved['resampling_steps'])
                        diag=pd.read_csv(folder/'sampler_diagnostics.csv'); ancestors=int(diag.unique_ancestors.iloc[-1])
                    assert torch.isfinite(samples).all() and torch.isfinite(logw).all()
                    w=torch.softmax(logw,dim=0)
                    metrics=weighted_metrics(samples,w,target,yy)
                    readout=audit.base.systematic_readout(samples,logw,50000000+seed)
                    W1,W2,MMD,TV=compute_sample_based_metrics(target[:n],readout)
                    rows.append(dict(n=n,seed=seed,method=method,**metrics,
                        readout_W1=float(W1),readout_W2=float(W2),readout_MMD2=float(MMD),
                        readout_TV_diagnostic_only=float(TV),terminal_ess=float(1/w.square().sum()),
                        resamples=events,terminal_ancestors=ancestors,status='complete'))
                except Exception:
                    failures.append(dict(n=n,seed=seed,method=method,error=traceback.format_exc()))
    data=pd.DataFrame(rows); data.to_csv(out/'terminal_per_seed.csv',index=False)
    audit.dump(out/'terminal_failures.json',failures)
    rng=np.random.default_rng(261110); summaries=[]; paired=[]
    for (n,m),f in data.groupby(['n','method']):
        idx=rng.integers(len(f),size=(10000,len(f)))
        for metric in ['W1','W2','MMD2','readout_W1','readout_W2','readout_MMD2','terminal_ess','terminal_ancestors','resamples']:
            v=f[metric].to_numpy(); lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
            summaries.append(dict(n=n,method=m,metric=metric,seeds=len(f),mean=v.mean(),ci_low=lo,ci_high=hi))
    for n,f in data.groupby('n'):
        for metric in ['W1','W2','MMD2']:
            p=f.pivot(index='seed',columns='method',values=metric)
            for comparator in ['anchor','vcg']:
                if not {'structured_rcpt',comparator}<=set(p): continue
                delta=(p.structured_rcpt-p[comparator]).dropna().to_numpy()
                idx=rng.integers(len(delta),size=(10000,len(delta)))
                lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
                paired.append(dict(n=n,comparison='structured_rcpt minus '+comparator,metric=metric,
                    pairs=len(delta),mean=delta.mean(),ci_low=lo,ci_high=hi,wins=int((delta<0).sum())))
    pd.DataFrame(summaries).to_csv(out/'terminal_summary_ci.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'terminal_paired_ci.csv',index=False)
    lines=['# Online Checker N64 extension and terminal metrics','',
        f'Terminal records: {len(rows)}/160 complete; {len(failures)} missing/failed. All ten seeds retained. No endpoint-based selection.', '',
        'Primary metrics evaluate the terminal WEIGHTED empirical SMC measure against2000 ideal Checker A=B=1 target samples, shared across methods and N for each seed. W1/W2 use exact OT; MMD2 is the biased weighted sum-of-ten-RBF kernel squared discrepancy (same bandwidth convention as existing paper helper).', '',
        'N is both online fitting population and endpoint population. This is NOT frozen deployment with10000 outputs. Low-N sampling error can dominate. IID-target-floor uses N fresh ideal target draws, not a controller; it is descriptive, not a lower bound and not subtracted. Compare methods within N, not raw metrics across N as pure controller quality.', '',
        '|N|Method|Seeds|W1 ↓|W2 ↓|MMD² ↓|Terminal ESS|Lineages|',
        '|---|---|---|---|---|---|---|---|']
    for n in SIZES:
        for m in METHODS:
            f=data[(data.n==n)&(data.method==m)]
            if len(f):
                v=f.mean(numeric_only=True)
                lines.append(f'|{n}|{m}|{len(f)}|{v.W1:.4f}|{v.W2:.4f}|{v.MMD2:.4f}|{v.terminal_ess:.2f}|{v.terminal_ancestors:.2f}|')
    lines+=['','## Paired structured-RCPT minus comparator (negative favors RCPT)','',
        '|N|Comparator|Metric|Mean difference|95% seed-bootstrap CI|','|---|---|---|---|---|']
    for r in paired: lines.append(f'|{r["n"]}|{r["comparison"]}|{r["metric"]}|{r["mean"]:.5f}|[{r["ci_low"]:.5f},{r["ci_high"]:.5f}]|')
    lines+=['', 'Nominal pointwise percentile intervals use10000 bootstrap draws over whole independent seed runs, not particles; no multiplicity correction. Shared initial seeds do not imply identical later random streams after adaptive resampling. Secondary paper-helper readout metrics are saved separately; its200×200-bin histogram TV is not informative with8–64 points, so not used for conclusions.',
        '', 'Penalty results and their reference-law caveats are in combined_penalty/REPORT.md. Ideal terminal target samples and the learned-model intermediate reference law are different evaluation objects. No endpoint metric tunes the controllers.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def aggregate(out):
    combined=out/'combined_penalty'; (combined/'runs').mkdir(parents=True,exist_ok=True)
    for root in [SOURCE,out]:
        for p in (root/'runs').glob('*'):
            dest=combined/'runs'/p.name
            if not dest.exists(): dest.symlink_to(p.resolve(),target_is_directory=True)
    audit.SIZES=SIZES
    audit.aggregate(combined)
    evaluate(out)


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['run','aggregate'])
    p.add_argument('--output',type=Path,default=OUT); p.add_argument('--device',default='cuda:1')
    p.add_argument('--partition',type=int,default=0); p.add_argument('--partitions',type=int,default=1)
    args=p.parse_args(); torch.set_num_threads(2); prepare(args.output)
    if args.stage=='aggregate': aggregate(args.output); return
    assert json.loads((SOURCE/'SMOKE_PASS.json').read_text())['passed']
    refs=torch.load(SOURCE/'reference_moments.pt',weights_only=False,map_location='cpu')
    problem,gamma,_=audit.base.setup_problem(torch.device(args.device))
    jobs=[(64,s,d) for s in audit.SEEDS for d in audit.DRIVERS]+[(n,s,'anchor') for n in SIZES for s in audit.SEEDS]
    for i,(n,s,d) in enumerate(jobs):
        if i%args.partitions!=args.partition: continue
        if d=='anchor': anchors(args,problem,gamma,n,s)
        else: audit.run_one(args,problem,gamma,refs,n,s,d)
    audit.dump(args.output/f'PARTITION_{args.partition}_DONE.json',dict(finished=time.time()))


if __name__=='__main__': main()
