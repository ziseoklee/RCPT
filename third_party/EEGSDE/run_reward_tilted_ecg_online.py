"""Online N=144 Reward-SMC ECG baseline in the matched 12-field class.

This is the live-population counterpart of ``run_reward_tilted_ecg_multi_v2``.
At every reverse step, ECG/Ritz coefficients are fitted from the current SMC
population and immediately applied to that same population.  The outer method
label remains ``ecg_proposal``; internally the existing VCG controller branch
is reused solely as plumbing so that the fitted ECG coefficients are accepted
without RCPT shrinkage or a VCG-residual fallback.
"""

from __future__ import annotations

import run_reward_tilted_ecg_multi as ecg
import run_reward_tilted_ecg_multi_v2 as ecg_v2
import run_reward_tilted_rcpt_multi as multi
import run_reward_tilted_rcpt_pilot as pilot


_ORIGINAL_SAMPLE = pilot.sample_multi_reward_arm


def _online_ecg_sample(*args, **kwargs):
    method = kwargs.get("method")
    if method == ecg.ECG_METHOD:
        kwargs["method"] = "vcg_proposal"
    return _ORIGINAL_SAMPLE(*args, **kwargs)


def run(args):
    if not args.online_fit_output:
        raise ValueError("this dedicated runner requires --online-fit-output")
    if args.include_base_drift_basis:
        raise ValueError("matched ECG-12 excludes the non-potential base-drift field")
    if args.methods != [ecg.ECG_METHOD]:
        raise ValueError("this runner only executes ecg_proposal")

    ecg._FIT_CONTEXT.clear()
    ecg._FIT_CONTEXT.update(
        n_nodes=args.n_nodes,
        normalize_basis_rms=args.normalize_basis_rms,
    )
    multi.DISPLAY_NAMES[ecg.ECG_METHOD] = "Online ECG"

    # Patch only inside this dedicated process.  The sampler dynamics, SMC
    # weights, reward fields, seeds, and endpoint evaluation remain unchanged.
    pilot.multi_reward_gated_basis_fields = ecg._capture_basis
    pilot.fit_weighted_vcg = ecg._fit_ecg_as_proposal_fit
    _ORIGINAL_SAMPLE.__globals__["multi_reward_gated_basis_fields"] = ecg._capture_basis
    _ORIGINAL_SAMPLE.__globals__["fit_weighted_vcg"] = ecg._fit_ecg_as_proposal_fit
    _ORIGINAL_SAMPLE.__globals__["NoCalibration"] = ecg_v2.ECGController
    multi.sample_multi_reward_arm = _online_ecg_sample
    return multi.run(args)


if __name__ == "__main__":
    run(ecg.build_parser().parse_args())
