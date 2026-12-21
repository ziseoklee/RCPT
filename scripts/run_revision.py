"""Small stdlib-only launcher for the fixed revision protocols.

Use --dry-run to inspect commands without importing any model dependencies.
This does not allocate remote GPUs, submit queues, or choose settings from results.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_command(args):
    python = sys.executable
    if args.domain == 'cifar':
        cfg = json.loads((ROOT/'configs/revision/cifar_main_pc.json').read_text())
        if args.seed not in cfg['seeds']:
            raise ValueError(f'Choose a prespecified seed: {cfg["seeds"]}')
        command = [python, 'scripts/run_pinned_dlsm_module_v2.py',
                   'image.dlsm_rcpt.revision_pc', '--seed', str(args.seed),
                   '--output', str(args.output.resolve()), '--device', args.device]
        for key in ('anchor_scale','n_fit','n_eval','count','num_times','steps','snr','ridge'):
            command += ['--'+key.replace('_','-'), str(cfg[key])]
        return command, ROOT
    if args.domain == 'qm9':
        cfg = json.loads((ROOT/f'configs/revision/qm9_online_n{args.n}.json').read_text())
        pairs = {p['fit_seed']: p['deploy_seed'] for p in cfg['paired_seeds']}
        if args.seed not in pairs:
            raise ValueError(f'Choose a prespecified seed: {list(pairs)}')
        options = dict(cfg['config'], fit_seed=args.seed, deploy_seed=pairs[args.seed],
                       output_dir=str(args.output.resolve()))
        command = [python, 'run_reward_tilted_rcpt_multi.py']
        for key, value in options.items():
            if key == 'rdkit':
                if not value:
                    command.append('--no-rdkit')
                continue
            flag = '--'+key.replace('_','-')
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            elif value is not None:
                command += [flag] + [str(v) for v in (value if isinstance(value, list) else [value])]
        return command, ROOT/'third_party'/'EEGSDE'
    command = [python, '2d_synthetic/run_checker_realized_ray_regularization_audit.py',
               args.stage, '--output-dir', str(args.output.resolve()), '--device', args.device]
    if args.stage == 'reference':
        command += ['--reference-shard', str(args.shard)]
    elif args.stage in ('fit','deploy'):
        command += ['--fit-n', str(args.n_fit), '--seed', str(args.seed)]
        if args.stage == 'deploy':
            command += ['--deployment', args.deployment]
    return command, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='domain', required=True)
    for domain in ('checker','cifar','qm9'):
        p = sub.add_parser(domain)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--dry-run', action='store_true')
        p.add_argument('--seed', type=int, default={'checker':0,'cifar':572907,'qm9':271828}[domain])
        if domain != 'qm9':
            p.add_argument('--device', default='cuda:0')
        if domain == 'checker':
            p.add_argument('--stage', choices=('reference','fit','deploy','aggregate'), default='fit')
            p.add_argument('--shard', type=int, choices=(0,1), default=0)
            p.add_argument('--n-fit', type=int, choices=(8,16,32), default=16)
            p.add_argument('--deployment', choices=('proposal','smc'), default='proposal')
        if domain == 'qm9':
            p.add_argument('--n', type=int, choices=(18,36,72,144), default=144)
    args = parser.parse_args()
    try:
        command, cwd = build_command(args)
    except ValueError as error:
        parser.error(str(error))
    print(f'Working directory: {cwd}')
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if args.domain in ('cifar','qm9') and args.output.exists():
        parser.error('Output already exists. Choose a new directory; archived runs are never overwritten.')
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT/'2d_synthetic'), str(ROOT/'scripts')]
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        env.setdefault(key, '2')
    raise SystemExit(subprocess.call(command, cwd=cwd, env=env))


if __name__ == '__main__':
    main()
