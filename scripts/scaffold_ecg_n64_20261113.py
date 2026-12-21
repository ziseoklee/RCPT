"""Missing raw ECG arm: historical Nfit64/deploy16 Scaffold protocol."""
import argparse,copy,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(os.environ.get('RCPT_ECG_ASSET_ROOT',str(Path(__file__).resolve().parents[1])))
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'molecule/src')]
OUT=Path(os.environ.get('RCPT_ECG_OUTPUT',str(ROOT/'results/scaffold_ecg_fit64_deploy16_20261113')))
PY=Path(os.environ.get('RCPT_ECG_PYTHON',str(ROOT/'molecule/.venv/bin/python')))
def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def markdown(frame):
 frame=frame.reset_index()
 def cell(x):return f'{x:.6g}' if isinstance(x,float) else str(x)
 return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))
def prepare():
 from omegaconf import OmegaConf
 base=ROOT/'results/scaffold_basis4_vs12_fitn_260820/n64'
 tasks=sorted(int(p.name.split('_')[1]) for p in base.glob('task_*'));assert len(tasks)==76
 if (OUT/'PROTOCOL.json').exists():return
 OUT.mkdir(exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 for task in tasks:
  paths=list((base/f'task_{task}/seed_424242/basis12/pilot').glob('**/.hydra/config.yaml'));assert len(paths)==1
  cfg=OmegaConf.load(paths[0]);assert cfg.sampler.batch_size==64 and cfg.benchmark.seed==424242
  assert cfg.sampler.ace_plus_fit_only and not cfg.sampler.apply_feynman_kac_correction
  cfg.benchmark.data_root=str(ROOT/'molecule/data/crossdocked');cfg.benchmark.save_dir=str(OUT/f'task_{task}/fit/runs')
  cfg.sampler.device='cuda:0';cfg.sampler.risk_controller='ecg';cfg.sampler.ace_plus_basis='scores'
  cfg.sampler.ace_plus_shadow_schedule_paths=[];cfg.sampler.ace_plus_controller_schedule_path=None
  dest=OUT/f'task_{task}/fit';dest.mkdir(parents=True,exist_ok=True);OmegaConf.save(cfg,dest/'config.yaml')
  save(dest/'SOURCE.json',dict(config=str(paths[0]),sha256=sha(paths[0])))
 protocol=dict(tasks=tasks,fit_N=64,deploy_N=16,fit_seed=424242,deploy_seed='122000000+1000*task',
  steps=500,ode_start_t=.98,correction=False,resampling=False,new_method='raw ECG',
  basis='Four log-expert potentials; gradient fields are expert scores, not12 gated velocities',
  ridge=1e-4,coefficient_cap=1.,hutchinson_probes=1,divergence='hutchinson',
  acceptance='No H/P shrinkage or VCG-risk rejection; inherited finite-value safeguards and cap only',
  reuse='Historical Anchor and N64 VCG4/VCG12/RCPT12 endpoint records',
  caveats=['One fitting seed; paired pockets do not establish fitting-seed robustness',
   'Same seed/config but different dictionary or code can alter RNG order; bitwise common states not assumed',
   'Active-path and training diagnostics are not common-state target-law risk',
   'No downstream selection; all76 pockets retained including failures'])
 save(OUT/'PROTOCOL.json',protocol)
 files=[Path(__file__),ROOT/'molecule/src/sampling/sampler.py',ROOT/'image/dlsm_rcpt/ecg_svgd_candidates.py',ROOT/'scripts/scaffold_downstream_reviewer_20261110.py']
 save(OUT/'SOURCE_MANIFEST.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),dirty=True,hashes={str(p.relative_to(ROOT)):sha(p) for p in files}))
def smoke():
 import torch
 from omegaconf import OmegaConf
 import sampling.sampler as sampler
 from configs.config_benchmark import CrossDocked2020BenchConfig
 from configs.config_sampler import ACEPlusSamplerConfig
 from configs.config_weight import ACEBumpWeightConfig
 from run_crossdocked_inference import run_crossdocked_inference
 from evaluation.backends.qvina import PATH_QVINA2
 torch.set_num_threads(2)
 task=json.loads((OUT/'PROTOCOL.json').read_text())['tasks'][0]
 if (OUT/'DISTRIBUTION.json').exists():
  assigned=json.loads((OUT/'DISTRIBUTION.json').read_text())[os.environ.get('RCPT_ECG_HOST','a100')]
  task=assigned[0]
 raw=OmegaConf.load(OUT/f'task_{task}/fit/config.yaml');raw.benchmark.save_dir=str(OUT/'smoke/runs')
 cfg=OmegaConf.create(dict(benchmark=OmegaConf.merge(OmegaConf.structured(CrossDocked2020BenchConfig),raw.benchmark),sampler=OmegaConf.merge(OmegaConf.structured(ACEPlusSamplerConfig),raw.sampler),weight=OmegaConf.merge(OmegaConf.structured(ACEBumpWeightConfig),raw.weight)))
 original=sampler.MoEPDESampler._ace_plus_sde_step;calls=[]
 class StopSmoke(RuntimeError):pass
 def hook(**kw):
  if kw['step']>=3:raise StopSmoke('excluded three-step smoke complete')
  result=original(**kw);calls.append(kw['step']);return result
 sampler.MoEPDESampler._ace_plus_sde_step=staticmethod(hook)
 started=time.time()
 try:
  try:run_crossdocked_inference(cfg,output_dir=OUT/'smoke')
  except RuntimeError:
   if calls!=[0,1,2]:raise
 finally:sampler.MoEPDESampler._ace_plus_sde_step=staticmethod(original)
 assert calls==[0,1,2]
 subprocess.run([str(PATH_QVINA2),'--help'],check=True,stdout=subprocess.DEVNULL)
 subprocess.run([str(OUT/'bin/obabel'),'-V'],check=True)
 save(OUT/'SMOKE_PASS.json',dict(steps=calls,seconds=time.time()-started,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
def phase(cmd,log,env):
 with log.open('a') as f:subprocess.run(cmd,cwd=ROOT/'molecule',env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
def aggregate():
 import pandas as pd,numpy as np
 protocol=json.loads((OUT/'PROTOCOL.json').read_text());rows=[];states=[]
 for task in protocol['tasks']:
  p=OUT/f'task_{task}/deploy'
  state='complete' if (p/'metrics.json').exists() else 'failed' if (OUT/f'task_{task}/failure.json').exists() else 'running' if (OUT/f'task_{task}/started.json').exists() else 'pending'
  states.append(dict(task_id=task,status=state))
  if state=='complete':rows.append(dict(task_id=task,arm='ecg64',**json.loads((p/'metrics.json').read_text())['metrics']))
 pd.DataFrame(states).to_csv(OUT/'STATUS.csv',index=False)
 if rows:pd.DataFrame(rows).to_csv(OUT/'ecg_pocket_metrics.csv',index=False)
 cols=['validity','valid_scaffold_yield','docking_success','unique_useful_yield','valid_scaffold_affinity_improved_yield','qed_mean_valid','sa_mean_valid']
 lines=['# Scaffold raw ECG Nfit64/deploy16','',f'Completed {len(rows)}/76 pockets; failures {sum(s["status"]=="failed" for s in states)}.',
  'Raw4-potential ECG, ridge1e-4, cap1, no residual-risk rejection or H/P shrinkage. Same target/pocket list, fit seed424242, deploy16 and seed122000000+1000*task,500steps, no FK/resampling. Other methods are historical controls; no bitwise cross-version claim.',
  'Intermediate tables use only completed matched pockets and can be completion-time biased. All planned pockets and infrastructure/scientific failures are retained in STATUS.csv. Training/active-path residual is not target-law/common-state risk.']
 if rows:
  original=ROOT/'results/scaffold_basis4_vs12_downstream_260821/analysis'
  old=pd.read_csv(original/'pocket_arm_metrics.csv');dock=pd.read_csv(original/'docking_pocket_arm_metrics.csv')
  old=old.merge(dock[['task_id','arm']+[c for c in dock if c not in old]],on=['task_id','arm'],validate='one_to_one')
  ids=[r['task_id'] for r in rows];controls=['anchor','n64_vcg4','n64_vcg12','n64_rcpt12']
  frame=pd.concat([old[old.task_id.isin(ids)&old.arm.isin(controls)],pd.DataFrame(rows)],ignore_index=True)
  frame.to_csv(OUT/'matched_pocket_metrics.csv',index=False)
  columns=[c for c in cols if c in frame]
  means=frame.groupby('arm')[columns].mean().reindex(['anchor','n64_vcg4','n64_vcg12','ecg64','n64_rcpt12']);means.to_csv(OUT/'matched_summary.csv')
  lines+=['',markdown(means)]
  pairs=[]
  for metric in columns:
   wide=frame.pivot(index='task_id',columns='arm',values=metric)
   for comp in controls:
    values=(wide.ecg64-wide[comp]).dropna().to_numpy();n=len(values)
    lo,hi=np.quantile(values[np.random.default_rng(261113).integers(0,n,(20000,n))].mean(1),[.025,.975]) if n>1 else [np.nan,np.nan]
    pairs.append(dict(metric=metric,comparator=comp,pockets=n,difference=values.mean(),ci_low=lo,ci_high=hi))
  pd.DataFrame(pairs).to_csv(OUT/'paired_contrasts.csv',index=False)
  lines+=['','Intervals use20,000 paired whole-pocket bootstrap draws, nominal95%, no multiplicity correction. One fitting seed does not identify fitting-seed uncertainty.']
 (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
def worker(gpu,shard):
 from omegaconf import OmegaConf
 tasks=json.loads((OUT/'PROTOCOL.json').read_text())['tasks']
 if (OUT/'DISTRIBUTION.json').exists():
  assignment=json.loads((OUT/'DISTRIBUTION.json').read_text())
  tasks=[t for t in tasks if t in assignment[os.environ.get('RCPT_ECG_HOST','a100')]]
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PATH=str(OUT/'bin')+':'+str(PY.parent)+':'+os.environ['PATH'],PYTHONPATH=':'.join([str(ROOT),str(ROOT/'molecule/src'),str(ROOT/'scripts')]))
 assert (OUT/'SMOKE_PASS.json').exists()
 for task in tasks[shard::int(os.environ.get('RCPT_ECG_SHARDS','2'))]:
  dest=OUT/f'task_{task}';fit=dest/'fit';dep=dest/'deploy';dep.mkdir(exist_ok=True)
  if (dep/'metrics.json').exists() or (dest/'failure.json').exists():continue
  save(dest/'started.json',dict(gpu=gpu,time=time.time()))
  try:
   driver=ROOT/'scripts/scaffold_downstream_reviewer_20261110.py'
   if not (fit/'generation.json').exists():phase([str(PY),str(driver),'generate','--unit',str(fit)],fit/'fit.log',env)
   schedules=list(fit.glob('runs/**/frozen_candidate_schedule.pt'));assert len(schedules)==1,schedules
   import torch
   schedule=torch.load(schedules[0],map_location='cpu',weights_only=False)
   assert schedule['pilot_particles']==64 and schedule['candidate_kind']=='ecg' and len(schedule['steps'])==490
   assert len(schedule['basis_names'])==4
   cfg=OmegaConf.load(ROOT/'results/scaffold_full76_paper_extension_20261110/deployment_template.yaml')
   cfg.benchmark.task_ids=[task];cfg.benchmark.seed=122000000+1000*task;cfg.benchmark.data_root=str(ROOT/'molecule/data/crossdocked');cfg.benchmark.save_dir=str(dep/'runs')
   cfg.sampler.device='cuda:0';cfg.sampler.ace_plus_basis='scores';cfg.sampler.ace_plus_controller_schedule_path=str(schedules[0]);cfg.sampler.ace_plus_shadow_schedule_paths=[]
   cfg.sampler.risk_controller='none';cfg.sampler.ace_plus_fit_only=False
   OmegaConf.save(cfg,dep/'config.yaml')
   save(dest/'schedule_provenance.json',dict(path=str(schedules[0]),sha256=sha(schedules[0]),basis=schedule['basis_names']))
   for name,marker in [('generate','generation.json'),('evaluate','metrics.json')]:
    if not (dep/marker).exists():phase([str(PY),str(driver),name,'--unit',str(dep)],dep/f'{name}.log',env)
   save(dest/'complete.json',dict(time=time.time()))
  except Exception:save(dest/'failure.json',dict(traceback=traceback.format_exc(),time=time.time()))
  with (OUT/'aggregate.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX);aggregate()
 save(OUT/f'WORKER_{gpu}_FINISHED.json',dict(time=time.time()))
def launch():
 prepare()
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PATH=str(PY.parent)+':'+os.environ['PATH'],PYTHONPATH=':'.join([str(ROOT),str(ROOT/'molecule/src'),str(ROOT/'scripts')]),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 if not (OUT/'SMOKE_PASS.json').exists():phase([str(PY),str(Path(__file__)),'smoke'],OUT/'logs/smoke.log',env)
 save(OUT/'LAUNCH_SOURCE.json',dict(script_sha256=sha(Path(__file__)),time=time.time(),setup_note='Initial smoke sampling passed; Open Babel needed existing venv bin prepended to PATH. Earlier logs retained.'))
 for gpu in [0,1]:
  mem=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip());assert mem<500,(gpu,mem)
  cmd=f'cd {ROOT} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 {PY} -u {Path(__file__)} worker --gpu {gpu} --shard {gpu} > {OUT}/logs/worker{gpu}.log 2>&1'
  subprocess.run(['tmux','new-session','-d','-s',f'scaffold_ecg64_gpu{gpu}_261113',cmd],check=True)
  print('Launched worker',gpu,flush=True)
 aggregate()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['launch','smoke','worker','aggregate']);p.add_argument('--gpu',type=int);p.add_argument('--shard',type=int);a=p.parse_args()
 if a.mode=='launch':launch()
 elif a.mode=='smoke':smoke()
 elif a.mode=='worker':worker(a.gpu,a.shard)
 else:aggregate()
