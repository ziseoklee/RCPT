"""Isolated online QM9 selector adapter; historical sampler is unchanged."""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import run_reward_tilted_rcpt_pilot as pilot
import run_reward_tilted_rcpt_multi as multi
from rcpt.binary_calibration import BinaryLOOCalibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=['binary_loo', 'directloo'], required=True)
    parser.add_argument('--smoke-steps', type=int)
    opts = parser.parse_args()
    source = json.loads(opts.source.read_text())
    args = multi.build_parser().parse_args([])
    for key, value in source['config'].items():
        if not hasattr(args, key):
            raise ValueError(f'Unknown archived option: {key}')
        setattr(args, key, value)
    assert args.online_fit_output and args.weight_mode == 'smc'
    args.methods = ['directloo_proposal']
    args.output_dir = str(opts.output.resolve())
    if opts.smoke_steps:
        args.diffusion_steps = opts.smoke_steps
    if (opts.output / 'summary.json').exists():
        raise FileExistsError(opts.output)
    if opts.arm == 'binary_loo':
        # Scoped to this process. All other fitting/sampling/evaluation is identical.
        pilot.DirectCVCalibration = BinaryLOOCalibration
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    result = multi.run(args)
    original = 'directloo_proposal'
    deployed = 'binary_loo_proposal' if opts.arm == 'binary_loo' else original
    if deployed != original:
        result['methods'][deployed] = result['methods'].pop(original)
        result['methods'][deployed]['display_name'] = 'Binary deletion LOO'
        result['config']['methods'] = [deployed]
        for path in opts.output.glob(original + '_*'):
            path.rename(path.with_name(path.name.replace(original, deployed, 1)))
    result['selector_adapter'] = {
        'arm': opts.arm, 'internal_sampler_dispatch': original,
        'source_summary': str(opts.source.resolve()),
        'source_sha256': hashlib.sha256(opts.source.read_bytes()).hexdigest(),
        'binary_rule': 'L(1) < L(0); ties reject; unchanged deployment guards',
        'smoke_only': bool(opts.smoke_steps),
    }
    temporary = opts.output / 'summary.json.tmp'
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(opts.output / 'summary.json')
    (opts.output / 'complete').touch()


if __name__ == '__main__':
    main()
