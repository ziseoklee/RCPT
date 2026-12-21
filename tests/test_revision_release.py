"""Portable launcher and packaging regressions; no models or GPU required."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('revision_launcher', ROOT/'scripts/run_revision.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_core_estimator_unchanged():
    assert hashlib.sha256((ROOT/'rcpt/controller.py').read_bytes()).hexdigest() == (
        'a425f2625e314dab433106ac50ebe88f5ae738500e10825b10fa32129285ba98')


def test_corrected_geometry_matches_audited_source():
    assert hashlib.sha256((ROOT/'image/dlsm_rcpt/geometry.py').read_bytes()).hexdigest() == (
        '96658c8459eaf82d16b23fe8513fe638042755249dce8f700975bf205d2f709c')
    tree = ast.parse((ROOT/'image/dlsm_rcpt/geometry.py').read_text())
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='classifier_residual_geometry')
    defaults = dict(zip([n.arg for n in fn.args.kwonlyargs],fn.args.kw_defaults))
    assert ast.literal_eval(defaults['include_base_score_cross']) is True


def test_historical_terminal_function_is_exact_extraction():
    manifest = json.loads((ROOT/'tests/revision_source_manifest.json').read_text())
    record = next(r for r in manifest['files'] if r['path']=='image/dlsm_rcpt/historical_pc.py')
    text = (ROOT/record['path']).read_text()
    fn = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='controlled_score')
    assert hashlib.sha256(ast.get_source_segment(text,fn).encode()).hexdigest() == record['source_function_sha256']


def test_cifar_launcher_keeps_main_protocol_and_seed():
    args = SimpleNamespace(domain='cifar',seed=572907,output=Path('results/test'),device='cuda:0')
    command,cwd = launcher.build_command(args)
    assert cwd == ROOT
    for flag,value in [('--anchor-scale','1.5'),('--n-fit','16'),('--steps','1000'),('--snr','0.16')]:
        assert command[command.index(flag)+1] == value
    assert 'image.dlsm_rcpt.revision_pc' in command


def test_qm9_online_budget_and_paired_seeds():
    for n in (18,36,72,144):
        args = SimpleNamespace(domain='qm9',n=n,seed=271835,output=Path('results/test'))
        command,cwd = launcher.build_command(args)
        assert cwd == ROOT/'third_party'/'EEGSDE'
        assert '--online-fit-output' in command
        assert command[command.index('--deploy-particles')+1] == str(n)
        assert command[command.index('--deploy-seed')+1] == '314859'
        assert command[command.index('--reward-basis-order')+1] == '6'


def test_dry_run_is_dependency_free_and_does_not_write(tmp_path):
    output = tmp_path/'not-created'
    for domain,flags in [('cifar',[]),('qm9',['--n','36']),('checker',[])]:
        result = subprocess.run([sys.executable,str(ROOT/'scripts/run_revision.py'),domain,
                                 '--output',str(output),'--dry-run',*flags],capture_output=True,text=True)
        assert result.returncode == 0, result.stderr
        assert 'Working directory:' in result.stdout
        assert not output.exists()


def test_historical_score_has_finite_exact_gradient():
    from image.dlsm_rcpt.historical_pc import controlled_score
    from image.dlsm_rcpt.geometry import VESchedule

    class Classifier(torch.nn.Module):
        def forward(self,x,sigma):
            return x.reshape(-1,1)*torch.linspace(-3,3,10,dtype=x.dtype)[None,:]

    class Score(torch.nn.Module):
        def forward(self,x,sigma):
            return -x

    models=SimpleNamespace(classifier=Classifier(),score=Score())
    x=torch.tensor([[-1.],[.1],[2.]],dtype=torch.float64)
    t=torch.tensor([.2,.5,.7],dtype=torch.float64)
    coef=torch.linspace(-.1,.1,10,dtype=torch.float64)
    actual=controlled_score(models=models,x=x,t=t,target_class=2,coefficients=coef,
                            anchor_scale=1.5,schedule=VESchedule())
    xx=x.clone().requires_grad_()
    lp=torch.log(torch.softmax(models.classifier(xx,torch.ones(3)),dim=-1)+1e-8)
    expected=-x+torch.autograd.grad((1.5*lp[:,2]+lp@coef).sum(),xx)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_fixed_sweep_preparation_matches_original_fit():
    from rcpt.controller import fit_weighted_vcg, NoCalibration
    spec=importlib.util.spec_from_file_location('sweep_preparer',ROOT/'scripts/prepare_cifar_sweep.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    generator=torch.Generator().manual_seed(261123)
    a=torch.randn(16,10,dtype=torch.float64,generator=generator)
    g=torch.randn(16,dtype=torch.float64,generator=generator)
    original=NoCalibration().apply(fit_weighted_vcg(a,g,torch.ones(16,dtype=torch.float64)/16,ridge=1e-4))
    for name,alpha,coefficient,_,_ in module.cell_coefficients(a,g,'alpha'):
        torch.testing.assert_close(coefficient,alpha*original.coefficients,rtol=0,atol=0)
    rows=module.cell_coefficients(a,g,'ridge')
    torch.testing.assert_close(rows[0][2],original.coefficients,rtol=0,atol=0)
    assert [r[1] for r in rows] == list(module.ETA_GRID)
