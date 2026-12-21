"""Fixed-amplitude frozen-policy deployment along the saved VCG ray."""
import argparse,json,os,sys,time,subprocess,traceback
from pathlib import Path
import torch
import pandas as pd
import cifar_pc_missing_baselines_20261113 as shared

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--job',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 root=a.root;plan=json.loads((root/'PROTOCOL.json').read_text());job=plan['jobs'][a.job]
 out=root/('smoke' if a.smoke else 'jobs')/job['key'];out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE').exists():return
 torch.set_num_threads(2);shared.restore_historical()
 assets=Path(os.environ['RCPT_DLSM_ASSETS'])
 models=shared.load_dlsm_models(dlsm_root=shared.DLSM,score_checkpoint=assets/'checkpoints/cifar10_score_checkpoint.pth',classifier_checkpoint=assets/'checkpoints/cifar10_classifier_checkpoint.pth',device=torch.device('cuda:0'))
 evaluator=shared.independent_evaluator(torch.device('cuda:0'));dataset=shared.ParquetCIFAR10(assets/'data/cifar10_test.parquet')
 schedules=torch.load(root/f'inputs/seed_{job["seed"]}.pt',map_location='cpu',weights_only=False)
 method=job['method'];rows=[];started=time.time()
 shared.dump(out/'MANIFEST.json',dict(**job,smoke=a.smoke,torch=torch.__version__,gpu=torch.cuda.get_device_name(),started=started,
  protocol='MainPC beta1/gamma1.5, Nfit16, same full10 fields, fixed alpha times original guarded VCG; no outcome selection',
  predictor='Historical half-coefficient transfer only; corrector stays at Anchor; not generator-exact PF-to-PC equivalence'))
 for c in ([0] if a.smoke else range(10)):
  cell=out/f'class_{c}';cell.mkdir(exist_ok=True)
  if (cell/'metrics.json').exists():rows.append(json.loads((cell/'metrics.json').read_text()));continue
  coefficients=schedules['coefficients'][method][c];assert coefficients.shape==(16,10)
  images,seconds,peak,finite=shared.generate_pc(models=models,target_class=c,coefficients=coefficients,node_times=shared.TIMES,
    anchor_scale=1.5,count=32,seed=shared.stable_seed('scale-deploy',job['seed'],c),steps=4 if a.smoke else 1000,snr=.16)
  assert finite and torch.isfinite(images).all()
  folder=out/('classes0_4' if c<5 else 'classes5_9')/'samples'/f'class_{c}';folder.mkdir(parents=True,exist_ok=True);torch.save(images,folder/f'{method}.pt')
  real=shared.class_images(dataset,c,256,shared.stable_seed('scale-target',job['seed'],c))
  logits,features=shared.evaluator_outputs(evaluator,images,device=torch.device('cuda:0'));_,rf=shared.evaluator_outputs(evaluator,real,device=torch.device('cuda:0'))
  row=dict(seed=job['seed'],class_id=c,method=method,alpha=job['alpha'],count=32,seconds=seconds,peak_memory_mb=peak,
   independent_accuracy=float((logits.argmax(-1)==c).float().mean()),dlsm_accuracy=shared.terminal_accuracy(models,images,c),resnet_kid=shared.polynomial_kid(features,rf))
  shared.dump(cell/'metrics.json',row);rows.append(row);pd.DataFrame(rows).to_csv(out/'deployment.csv',index=False)
  print(json.dumps(row),flush=True)
 shared.dump(out/'RUNTIME.json',dict(seconds=time.time()-started,smoke=a.smoke));(out/'COMPLETE').touch()
if __name__=='__main__':
 try:main()
 except Exception:
  print(traceback.format_exc(),flush=True);raise
