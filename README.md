# [ICLR 2027] Risk-Calibrated Proposal Transport for Finite-Particle Diffusion Steering

**Ziseok Lee, Jaehyeon Kim, Seungwon Kim, Seunghyun Moon, Haneul Choi, Wooyeol Lee, Donghyun Koh, Minhyeong Lee, Kyungsu Kim**

[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13.svg)](https://openreview.net/forum?id=nNUkE0dXLw)
[![arXiv](https://img.shields.io/badge/arXiv-2610.04171-b31b1b.svg)](https://arxiv.org/abs/2610.04171)
[![PDF](https://img.shields.io/badge/PDF-Download-red)](https://arxiv.org/pdf/2610.04171)
[![Project Page](https://img.shields.io/badge/Project-Website-blue)](https://ziseoklee.github.io/projects/RCPT/)
[![GitHub Stars](https://img.shields.io/github/stars/ziseoklee/RCPT?style=social)](https://github.com/ziseoklee/RCPT/)

<p align="center">
  <img src="figures/figure1.svg" width="850" alt="VCG and RCPT fitting risk versus independent risk. VCG can fit the training particles closely while exceeding Anchor’s risk on fresh samples." />
</p>

*Figure 1. Low fitting risk can hide high deployment risk. Both axes show risk relative to Anchor on a logarithmic scale. Lower points indicate better performance on fresh samples. Color denotes the number of fitting particles.*

A diffusion steering update can fit a small set of particles almost perfectly and still perform poorly on fresh samples. **Risk-Calibrated Proposal Transport (RCPT)** uses leave-one-out estimates to decide how much of the fitted update to keep. It can take the full step, shrink it, or return to the base proposal (Anchor), all without extra denoiser evaluations.

## Results at a glance

### Molecular property optimization on QM9

**RCPT achieved a 50.13% weighted success rate for meeting both molecular targets** with 36 online particles. Across eight paired runs, RCPT improved the success rate and reduced mean absolute error (MAE) relative to both Anchor and VCG. Independent evaluators measured polarizability and the HOMO–LUMO gap (Table 4).

| Online QM9 · 36 particles | Anchor | VCG | RCPT |
|---|---:|---:|---:|
| Weighted success on both targets ↑ | 29.18% | 45.60% | **50.13%** |
| Evaluator MAE ↓ | 0.9403 | 0.8238 | **0.7926** |

With a separate fitting batch of 16 particles, RCPT generated **66% more distinct valid molecules meeting both targets** than VCG. Across eight seeds, RCPT averaged 23.00 such molecules per 128 fresh outputs, compared with 13.88 for VCG.

### Checker

**On Checker, RCPT cut independent risk by 41% compared with leave-one-out selected ridge and 37% compared with binary leave-one-out selection.** All methods used the same 16 fitting particles per run. The table reports mean integrated risk over ten paired fits, relative to Anchor.

| Checker · lower is better | Anchor | VCG | Direct LOO | LOO ridge | Binary LOO | RCPT |
|---|---:|---:|---:|---:|---:|---:|
| Independent risk / Anchor | 1.0000 | 174.0 | 1.1260 | 0.8306 | 0.7837 | **0.4931** |

Binary selection either accepts the full fitted update or returns to Anchor. RCPT can also retain a fraction of the update. At this budget, the paired risk difference between RCPT and binary selection was −0.2906 (95% interval −0.8005 to −0.0263).

### Image generation and scaffold decoration

**CIFAR-10.** Across ten paired runs, RCPT improved all seven endpoint metrics over VCG. Independent accuracy rose from 55.66% to 60.91% (+5.25 percentage points, paired 95% interval +3.06 to +7.75). Compared with Direct LOO, four of seven paired intervals favored RCPT (Table 5 and Appendix L.5).

**Scaffold decoration.** Across 76 pockets, RCPT more than doubled unique useful yield over VCG, from **11.8% to 25.1%**. With 16 fitting particles and 16 fresh outputs per pocket, we counted distinct valid molecules that retained the scaffold and beat the reference docking score, divided by the number of output slots.

See the [project page](https://ziseoklee.github.io/projects/RCPT/) for additional baselines and particle budgets.

## Quick start

The CPU example compares Anchor, VCG, Direct LOO, and RCPT on synthetic data with an independent evaluation set. We recommend Python 3.11. You can run the example without datasets or checkpoints.

```bash
git clone https://github.com/ziseoklee/RCPT.git
cd RCPT
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/quickstart.py
make test-core
make test-revision
```

## Use RCPT in your sampler

At one time step, let `features` be the Stein/controller matrix, `response` the
Anchor FK rate, and `weights` the nonnegative fitting weights:

```python
from rcpt import fit_weighted_vcg, RCPTRiskCalibration

fit = fit_weighted_vcg(features, response, weights, ridge=1e-4)
decision = RCPTRiskCalibration(ridge=1e-4, loo_method="deletion").apply(fit)
coefficients = decision.coefficients

# Apply sum_j coefficients[j] * field_j to the Anchor drift.
# decision.alpha, decision.P_hat, and decision.H_hat expose the calibration.
```

RCPT reuses the evaluated VCG features. Weighted deletion refits add linear
algebra, **not additional denoiser or expert evaluations**. Structured RCPT and
Direct LOO both use deletion information. Their scalar selection rules differ.
Numerical clipping/fallbacks can change the deployed update, so use
`decision.coefficients`, not merely `decision.alpha * fit.coefficients`.

## Reproducing the paper

The lightweight launcher prints an exact command before running it. Add
`--dry-run` to inspect the command without importing a model or starting a GPU job.

| Experiment | Entry point | Required assets |
| --- | --- | --- |
| Checker realized-ray / ridge / PCR audit | `python scripts/run_revision.py checker --help` | Toy expert checkpoints |
| CIFAR-10 predictor–corrector sampling | `python scripts/run_revision.py cifar --help` | DLSM weights and CIFAR-10 |
| QM9 online Reward-SMC | `python scripts/run_revision.py qm9 --help` | EEGSDE generator, reward and evaluator weights, QM9 |
| Scaffold pilot | [One-pocket deployment](#scaffold-pilot) | Expert weights, processed CrossDocked data, QVina for docking |

Preview the CIFAR-10 command with the following dry run.

```bash
python scripts/run_revision.py cifar --seed 572907 \
  --output results/cifar/seed_572907 --dry-run
```

### Scaffold pilot

Place processed [CrossDocked inputs](https://zenodo.org/records/7980002) under `molecule/data/crossdocked/` and configure the expert weights in `molecule/src/experts/`. Run one pocket from the repository root with the molecular environment active.

```bash
TASK_ID=2 PILOT_PARTICLES=16 DEPLOY_PARTICLES=16 \
PILOT_SEED=424242 DEPLOY_SEED=122002000 DEVICE=cuda:0 \
ACE_PLUS_BASIS=component_relative_logq_legendre3 \
ACE_PLUS_RIDGE=1e-4 EXPERIMENT_MODE=proposal_only \
ACE_DIRECT_PYTHON="$(command -v python)" \
EXPERIMENT_ROOT="$PWD/results/scaffold/task2_seed424242" \
bash scripts/run_scaffold_pilot_deployment.sh
```

## Repository map

```text
rcpt/                    Weighted fit, structured calibration, comparison rules
examples/                Small CPU example
configs/revision/        Fixed paper protocols and paired seeds
2d_synthetic/            Checker simulation and calibration audits
image/dlsm_rcpt/         CIFAR-10/DLSM geometry, generation and metrics
molecule/                Scaffold fitting, frozen deployment and docking
third_party/EEGSDE/      EEGSDE with RCPT drivers for QM9 reward guidance
third_party/DriftLite/   DriftLite with RCPT integration
optimizer_agnostic_rcpt/  Separate ECG/SVGD candidate experiments
tests/                   Core and comparison-rule tests
```

## Citation

```bibtex
@inproceedings{lee2027riskcalibratedproposaltransport,
  title     = {{Risk-Calibrated Proposal Transport for Finite-Particle Diffusion Steering}},
  author    = {Ziseok Lee and Jaehyeon Kim and Seungwon Kim and Seunghyun Moon and Haneul Choi and Wooyeol Lee and Donghyun Koh and Minhyeong Lee and Kyungsu Kim},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=nNUkE0dXLw}
}
```

## License

The RCPT code is released under the [MIT License](LICENSE). Third-party components retain their own licenses.
