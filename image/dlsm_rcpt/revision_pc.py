"""Revised main CIFAR PC protocol with portable state/schedule capture.

The corrected PF fitting equations are unchanged. The historical terminal
potential and predictor-only half-coefficient transfer are explicit rather
than loaded from a private supplementary directory. Capturing tensors does
not draw random numbers or change the fitted/deployed fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from . import anchor_scale_directloo_pc as runner
from . import weakened_anchor_pc as base
from . import historical_pc


def main():
    # Let the established driver handle its own complete CLI, including --help.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--methods', nargs='+', default=list(runner.METHODS))
    opts, _ = parser.parse_known_args()
    if '--anchor-scale' not in sys.argv:
        sys.argv.extend(['--anchor-scale', '1.5'])
    base.controlled_score = historical_pc.controlled_score
    original_geometry = runner.scaled_geometry
    original_generate = runner.generate_pc
    calls, generated = {}, {}

    def geometry(**kwargs):
        response, features = original_geometry(**kwargs)
        c = kwargs['target_class']
        index = calls.get(c, 0)
        calls[c] = index + 1
        path = opts.output/'cached_geometry'/f'class_{c}'
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(response=response, features=features,
                        time=kwargs['time_value'], probe_seed=kwargs['probe_seed']),
                   path/f'call_{index:02d}.pt')
        return response, features

    def generate(**kwargs):
        c = kwargs['target_class']
        index = generated.get(c, 0)
        generated[c] = index + 1
        path = opts.output/'schedules'
        path.mkdir(exist_ok=True)
        torch.save(dict(coefficients=kwargs['coefficients'].detach().cpu(),
                        node_times=kwargs['node_times']),
                   path/f'class_{c}_{opts.methods[index]}.pt')
        return original_generate(**kwargs)

    runner.scaled_geometry = geometry
    runner.generate_pc = generate
    runner.main()
    # This metadata is additional; preserve the driver's original manifest.
    provenance = dict(
        entrypoint='image.dlsm_rcpt.revision_pc', target_power=1,
        terminal_potential='historical log(softmax + 1e-8)',
        potential_sha256=hashlib.sha256(Path(historical_pc.__file__).read_bytes()).hexdigest(),
        risk_scope='common noised class-conditional test images; PF surrogate',
        caveat='Half coefficient matches added drift, not the whole PF/PC generator. '
               'Floored terminal potential is retained for historical protocol matching.',
        geometry_calls_per_class=calls, deployment_calls_per_class=generated,
    )
    (opts.output/'revision_protocol.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    main()
