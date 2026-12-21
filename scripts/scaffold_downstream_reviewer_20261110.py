"""Paper-protocol downstream evaluation of the completed common-state audit.

Candidate selection is already frozen in the input cache. This driver only
serializes those coefficients, deploys them, and calls the existing evaluator.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'molecule/src'), str(ROOT / 'scripts')]
TASKS = (9, 20, 30, 34, 41, 66, 69, 75)
SEEDS = (424242, 424243, 424244, 424245)
METHODS = ('anchor', 'vcg12_raw', 'vcg12_guarded', 'binary_loo',
           'direct_loo', 'ridge_foldlocal_guarded', 'structured_rcpt')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    import torch
    from omegaconf import OmegaConf
    from evaluation.crossdocked import load_reference_affinities
    reference = load_reference_affinities(args.assets / 'molecule/data/crossdocked')
    assert all(str(t) in reference for t in TASKS), 'Missing paper reference affinities'
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        raise RuntimeError('Manifest already exists; do not overwrite a launched protocol')
    base = OmegaConf.load(args.template)
    assert base.sampler.batch_size == 16
    assert base.sampler.num_sampling_steps == 500
    assert not base.sampler.apply_feynman_kac_correction
    assert base.sampler.divergence_method == 'hutchinson'
    jobs = []
    for task in TASKS:
        for seed in SEEDS:
            unit = args.cache / f'task_{task}/fit_seed_{seed}'
            coeff_path = unit / 'candidate_coefficients.pt'
            candidates = torch.load(coeff_path, weights_only=False)
            template = json.loads((unit / 'common_anchor.json').read_text())
            assert len(candidates) == len(template['steps']) == 490
            for method in METHODS:
                if method == 'anchor' and seed != SEEDS[0]:
                    continue
                dest = args.output / f'task_{task}/fit_seed_{seed}/{method}'
                schedule = copy.deepcopy(template)
                schedule['controller_name'] = method
                schedule['source_cache_sha256'] = digest(coeff_path)
                for k, node in enumerate(schedule['steps']):
                    coefficients = candidates[k][method]
                    assert torch.isfinite(coefficients).all()
                    node['coefficients'] = coefficients.tolist()
                save(dest / 'schedule.json', schedule)
                cfg = copy.deepcopy(base)
                cfg.benchmark.task_ids = [task]
                cfg.benchmark.seed = 660000 + task
                cfg.benchmark.data_root = str(args.assets / 'molecule/data/crossdocked')
                cfg.benchmark.save_dir = str(dest / 'runs')
                cfg.sampler.device = 'cuda:0'
                cfg.sampler.ace_plus_controller_schedule_path = str(dest / 'schedule.json')
                cfg.sampler.ace_plus_shadow_schedule_paths = []
                assert cfg.sampler.risk_controller == 'none'
                assert cfg.sampler.decode_molecules
                OmegaConf.save(cfg, dest / 'config.yaml')
                jobs.append(dict(index=len(jobs), task=task, fit_seed=seed, method=method,
                                 deployment_seed=660000+task, output=str(dest),
                                 config_sha256=digest(dest/'config.yaml'),
                                 schedule_sha256=digest(dest/'schedule.json')))
    save(manifest_path, dict(jobs=jobs, methods=METHODS, tasks=TASKS, fit_seeds=SEEDS,
        fit_N=16, deploy_N=16, common_state_N=64, steps=500, ode_start_t=.98,
        resampling=False, docking=dict(exhaustiveness=8,num_modes=9,pad=8.),
        anchor_reused_across_fit_seeds=True, reference_affinities={str(t):reference[str(t)] for t in TASKS},
        code_root=str(ROOT), cache=str(args.cache), assets=str(args.assets),
        template=str(args.template), template_sha256=digest(args.template),
        driver_sha256=digest(Path(__file__)),
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [
            ROOT/'molecule/src/sampling/sampler.py', ROOT/'rcpt/controller.py',
            ROOT/'molecule/src/evaluation/backends/qvina.py', ROOT/'molecule/src/lib/qvina2/qvina02']},
        comparison='Fresh paired controls; historical molecular outcomes not pooled. '
        'Ridge is prespecified fold-local deletion selection with existing guard. '
        'No chemistry-based selection. Conditional-ridge and raw-ridge remain mechanism-only sensitivities.'))
    print(f'Prepared {len(jobs)} jobs, {len(jobs)*16} generated slots', flush=True)


def generate(dest):
    import torch
    from omegaconf import OmegaConf
    from configs.config_benchmark import CrossDocked2020BenchConfig
    from configs.config_sampler import ACEPlusSamplerConfig
    from configs.config_weight import ACEBumpWeightConfig
    from run_crossdocked_inference import run_crossdocked_inference
    torch.set_num_threads(2)
    raw = OmegaConf.load(dest/'config.yaml')
    config = OmegaConf.create({
        'benchmark': OmegaConf.merge(OmegaConf.structured(CrossDocked2020BenchConfig),raw.benchmark),
        'sampler': OmegaConf.merge(OmegaConf.structured(ACEPlusSamplerConfig),raw.sampler),
        'weight': OmegaConf.merge(OmegaConf.structured(ACEBumpWeightConfig),raw.weight)})
    assert not (dest/'generation.json').exists()
    start = time.monotonic()
    run_crossdocked_inference(config, output_dir=dest)
    runs = list((dest/'runs').glob('*/inference_status.json'))
    assert len(runs) == 1, runs
    status = json.loads(runs[0].read_text())
    assert status['status'] == 'complete', status
    save(dest/'generation.json',dict(run=str(runs[0].parent),seconds=time.monotonic()-start,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        peak_vram_bytes=torch.cuda.max_memory_allocated(),finished=time.time()))


def evaluate(dest):
    from omegaconf import OmegaConf
    from evaluation.crossdocked import evaluate_crossdocked_run
    from analyze_scaffold_basis4_vs12_downstream import read_samples, summarize_pocket
    from analyze_scaffold_basis4_vs12_docking import pocket_metrics
    import torch
    from rdkit import Chem, rdBase
    cfg = OmegaConf.load(dest/'config.yaml')
    run = Path(json.loads((dest/'generation.json').read_text())['run'])
    start = time.monotonic()
    result = evaluate_crossdocked_run(run, Path(cfg.benchmark.data_root),
        metrics=('druglikeness','docking'), expected_num_samples=16,
        output_dir=run/'evaluation', max_ligand_atoms=29, docking_exhaustiveness=8,
        docking_num_modes=9,docking_seed=int(cfg.benchmark.seed),docking_pad=8.)
    task = int(cfg.benchmark.task_ids[0])
    rows = read_samples(run,task,16)
    # Fail infrastructure problems visibly; chemical/docking failures remain in denominator.
    errors = [str(r.get('docking_error','')) for r in rows]
    for e in errors:
        if any(s in e for s in ('No such file or directory','Could not locate Open Babel','Permission denied')):
            raise RuntimeError('Docking infrastructure failure: '+e)
    scaffold = Chem.RemoveHs(torch.load(Path(cfg.benchmark.data_root)/f'processed/{task}.pt',
                                      weights_only=False)['scaffold'])
    metrics, samples = summarize_pocket(rows,scaffold)
    metrics.update(pocket_metrics(samples))
    for row in samples:
        row['task_id'] = task
    with (dest/'per_sample.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
    save(dest/'metrics.json',dict(metrics=metrics,evaluation_seconds=time.monotonic()-start,
                                  rdkit_version=rdBase.rdkitVersion,
                                  run=str(run), finished=time.time()))


def worker(args):
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES')
    assert gpu in ('0','1','2','3','4','5'), 'Only the six authorized GPUs may be used'
    occupancy=subprocess.check_output(['nvidia-smi','--id='+gpu,
        '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    used,util=(int(x.strip()) for x in occupancy.strip().split(','))
    processes=subprocess.check_output(['nvidia-smi','--id='+gpu,
        '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    # Utilization can remain high for one sampling interval after our smoke
    # child exits; live compute PIDs and allocated memory are the launch gate.
    if used>1024 or processes:
        raise RuntimeError(f'GPU {gpu} no longer idle: {occupancy.strip()}; leave its processes alone')
    manifest = json.loads((args.output/'manifest.json').read_text())
    processed=0
    for job in manifest['jobs']:
        if job['index'] % args.workers != args.worker:
            continue
        dest=Path(job['output'])
        if (dest/'metrics.json').exists():
            continue
        if (dest/'failure.json').exists():
            continue  # A failed planned unit remains visible; no silent retry/drop.
        save(dest/'running.json',dict(pid=os.getpid(),worker=args.worker,start=time.time()))
        try:
            for phase in ('generate','evaluate'):
                if phase=='generate' and (dest/'generation.json').exists(): continue
                command=[sys.executable,str(Path(__file__).resolve()),phase,'--unit',str(dest)]
                with (dest/f'{phase}.log').open('a') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT/'molecule')
            print('COMPLETE',job,flush=True)
        except Exception:
            save(dest/'failure.json',dict(job=job,traceback=traceback.format_exc(),time=time.time()))
            print('FAILED',job,flush=True)
        import fcntl
        with (args.output/'aggregate.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'aggregate',
                                '--output',str(args.output)],check=True)
            except Exception:
                traceback.print_exc()  # Preserve completed molecular results even if reporting fails.
        processed+=1
        if args.limit and processed>=args.limit: break


def aggregate(args):
    import pandas as pd
    manifest=json.loads((args.output/'manifest.json').read_text())
    completed=[]; status=[]
    for job in manifest['jobs']:
        dest=Path(job['output']); info=dict(job)
        if (dest/'metrics.json').exists():
            obj=json.loads((dest/'metrics.json').read_text())
            gen=json.loads((dest/'generation.json').read_text())
            completed.append({**job,**obj['metrics'],'generation_seconds':gen['seconds'],
                              'evaluation_seconds':obj['evaluation_seconds']})
            info['status']='complete'
        elif (dest/'failure.json').exists(): info['status']='failed'
        elif (dest/'generation.json').exists(): info['status']='evaluating'
        elif (dest/'running.json').exists(): info['status']='running'
        else: info['status']='pending'
        status.append(info)
    pd.DataFrame(status).to_csv(args.output/'status.csv',index=False)
    if completed:
        frame=pd.DataFrame(completed)
        frame.to_csv(args.output/'per_fit_downstream.csv',index=False)
        metrics=['validity','valid_scaffold_yield','docking_success',
            'valid_scaffold_affinity_improved_yield','unique_useful_yield','uniqueness_valid',
            'diversity_valid','qed_mean_valid','sa_mean_valid','qvina_mean_valid_scaffold',
            'generation_seconds','evaluation_seconds']
        summary=frame.groupby('method')[metrics].mean().reindex(METHODS)
        summary['completed_units']=frame.groupby('method').size()
        summary.to_csv(args.output/'summary.csv')
        frame.groupby('method')[metrics].count().reindex(METHODS).to_csv(args.output/'metric_support.csv')
        table=summary.to_string()
    else: table='No completed downstream evaluations yet.'
    paired_text='Paired confidence intervals will be written when the complete prespecified cohort is available.'
    if len(completed)==len(manifest['jobs']):
        import numpy as np
        rng=np.random.default_rng(261110)
        draws=20000
        pockets=rng.integers(0,len(TASKS),size=(draws,len(TASKS)))
        fits=rng.integers(0,len(SEEDS),size=(draws,len(TASKS),len(SEEDS)))
        expanded=[]
        for task in TASKS:
            anchor=frame[(frame.task==task)&(frame.method=='anchor')].iloc[0]
            for seed in SEEDS:
                for method in METHODS:
                    row=anchor if method=='anchor' else frame[(frame.task==task)&(frame.fit_seed==seed)&(frame.method==method)].iloc[0]
                    expanded.append({**row.to_dict(),'fit_seed':seed,'anchor_reused':int(method=='anchor')})
        pairs=pd.DataFrame(expanded)
        pairs.to_csv(args.output/'paired_fit_method_results.csv',index=False)
        comparisons=[]
        for control in METHODS[:-1]:
            for metric in metrics:
                a=pairs[pairs.method=='structured_rcpt'].set_index(['task','fit_seed'])[metric]
                b=pairs[pairs.method==control].set_index(['task','fit_seed'])[metric]
                difference=(a-b).reindex(pd.MultiIndex.from_product([TASKS,SEEDS])).to_numpy().reshape(len(TASKS),len(SEEDS))
                # Conditional metrics can be undefined for zero valid/docked molecules.
                # Do not manufacture zero values or silently drop these units from a CI.
                finite=np.isfinite(difference)
                if finite.all():
                    samples=difference[pockets[:,:,None],fits].mean(axis=(1,2))
                    low,high=np.quantile(samples,[.025,.975])
                    mean=float(difference.mean())
                else: mean=low=high=float('nan')
                comparisons.append(dict(method='structured_rcpt',comparator=control,metric=metric,
                    mean_difference=mean,ci_low=low,ci_high=high,finite_pairs=int(finite.sum()),
                    total_pairs=32,independent_pockets=8,bootstrap_draws=draws))
        comparison=pd.DataFrame(comparisons)
        comparison.to_csv(args.output/'paired_comparisons.csv',index=False)
        paired_text='\n```text\n'+comparison[comparison.metric.isin(['validity','docking_success','unique_useful_yield'])].to_string(index=False)+'\n```\n'
    (args.output/'REPORT.md').write_text(
        '# Scaffold downstream comparison\n\n'
        f"Completed {len(completed)}/{len(status)} planned deployments.\n\n"
        'Paper protocol: fit 16, deploy 16, eight prespecified pockets, four fitting seeds; '
        '500-step proposal-only sampler, Hutchinson divergence, frozen schedules. '
        'Anchor generated once per pocket. Deployment seed 660000+pocket, shared across methods/fits. '
        'QVina exhaustiveness 8, 9 modes, pad 8; affinity threshold unchanged (<= reference). '
        'Invalid/failed samples remain in all-slot yield denominators. '
        'Conditional QVina/QED/SA/uniqueness are explicitly conditional metrics.\n\n'
        '**Partial, unmatched means must not be interpreted as method comparisons.** '
        'Final paired inference uses pockets as clusters with fit-seed resampling within pockets; '
        'deployment and fitting variation are not separately identified by this design. '
        'Common-state residual risk is distinct from the downstream outcomes here.\n\n'
        '```text\n'+table+'\n```\n\n'+paired_text+'\n')
    print(pd.DataFrame(status).status.value_counts().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','generate','evaluate','worker','aggregate'])
    p.add_argument('--output',type=Path);p.add_argument('--cache',type=Path)
    p.add_argument('--assets',type=Path);p.add_argument('--template',type=Path)
    p.add_argument('--unit',type=Path);p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    if args.mode=='generate': generate(args.unit)
    elif args.mode=='evaluate': evaluate(args.unit)
    else: globals()[args.mode](args)
