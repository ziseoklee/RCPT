"""Prepare fixed-alpha or fixed-ridge schedules from one main-PC fitting cache.

No model calls or evaluation states. This only prepares jobs; it never launches
generation or selects a strength. All predeclared strengths remain in the plan.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from rcpt.controller import fit_weighted_vcg, NoCalibration
from rcpt.ridge_path_audit import ETA_GRID

ALPHAS = (.25, .5, .75)


def cell_coefficients(features, response, kind):
    a, g = features.double(), response.double()
    assert a.shape == (16, 10) and g.numel() == 16
    assert torch.isfinite(a).all() and torch.isfinite(g).all()
    w = torch.ones(16, dtype=torch.float64)/16
    ac = a-a.mean(0)
    scale = float(ac.square().sum()/160)
    if kind == 'alpha':
        fit = fit_weighted_vcg(a, g, w, ridge=1e-4)
        decision = NoCalibration().apply(fit)
        return [(f'fixed_alpha_{round(alpha*100):03d}', alpha, alpha*decision.coefficients,
                 1e-4, bool(decision.fallback_event)) for alpha in ALPHAS]
    rows = []
    for index, eta in enumerate(ETA_GRID):
        ridge = 1e-4+eta*scale
        fit = fit_weighted_vcg(a, g, w, ridge=ridge)
        decision = NoCalibration().apply(fit)
        rows.append((f'ridge_e{index}', eta, decision.coefficients, ridge, bool(decision.fallback_event)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=('alpha','ridge'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    main_config = json.loads((args.source/'manifest.json').read_text())
    revision = json.loads((args.source/'revision_protocol.json').read_text())
    assert revision['target_power'] == 1
    for key, value in dict(anchor_proposal_classifier_scale=1.5,n_fit=16,num_times=16,
                           steps=1000,snr=.16,count=32).items():
        # num_times is reflected in the saved schedules rather than in the
        # historical driver's manifest. Verify all other explicit fields here.
        if key != 'num_times':
            assert main_config[key] == value, (key,main_config[key])
    assert main_config['classes'] == list(range(10))
    if args.output.exists():
        parser.error('Output exists; choose a new directory.')
    seed = main_config['seed']
    rows, banks, hashes = [], {}, {}
    for c in range(10):
        for k in range(16):
            path = args.source/'cached_geometry'/f'class_{c}'/f'call_{k:02d}.pt'
            item = torch.load(path, map_location='cpu', weights_only=False)
            assert abs(item['time']-(k+.5)/16) < 1e-9
            hashes[f'class_{c}/call_{k:02d}.pt'] = hashlib.sha256(path.read_bytes()).hexdigest()
            for name, strength, coef, ridge, fallback in cell_coefficients(item['features'],item['response'],args.kind):
                banks.setdefault(name, [[] for _ in range(10)])[c].append(coef)
                rows.append(dict(seed=seed,class_id=c,time=item['time'],method=name,
                                 strength=strength,physical_ridge=ridge,fallback=fallback))
    schedules = {name:torch.stack([torch.stack(v) for v in classes]) for name,classes in banks.items()}
    (args.output/'inputs').mkdir(parents=True)
    torch.save(dict(coefficients=schedules,times=[(k+.5)/16 for k in range(16)]),
               args.output/'inputs'/f'seed_{seed}.pt')
    strengths = ALPHAS if args.kind == 'alpha' else ETA_GRID[1:]
    names = list(schedules) if args.kind == 'alpha' else list(schedules)[1:]
    field = 'alpha' if args.kind == 'alpha' else 'eta'
    jobs = [dict(key=f'seed_{seed}_{name}',seed=seed,method=name,**{field:float(value)})
            for name,value in zip(names,strengths)]
    protocol = dict(kind=args.kind,seeds=[seed],jobs=jobs,images_per_job=320,
                    new_images=320*len(jobs),target_power=1,anchor_scale=1.5,
                    nfit=16,steps=1000,snr=.16,
                    stopping='All predeclared strengths; no endpoint selection',
                    reuse='Ridge eta=0 is the original VCG, stored but not regenerated.')
    (args.output/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (args.output/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(
        training_cache_sha256=hashes,source=str(args.source.resolve())),indent=2)+'\n')
    with (args.output/'schedule_diagnostics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    worker=f'cifar_fixed_{args.kind}_deploy_'+('20261114.py' if args.kind=='alpha' else '20261113.py')
    print(f'Prepared {len(jobs)} jobs; no generation launched.')
    print(f'RCPT_DLSM_ASSETS=image/dlsm_rcpt python scripts/{worker} --root {args.output} --job 0')
    print(f'Run every job index 0..{len(jobs)-1}; then evaluate each saved job directory.')


if __name__ == '__main__':
    main()
