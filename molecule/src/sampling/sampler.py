import functools
import json
import logging
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float, Int
from torch.distributions import Normal
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from image.dlsm_rcpt.ecg_svgd_candidates import ImageSVGDCandidate, fit_image_ecg
from rcpt.controller import (
    ControlDecision,
    DirectCVCalibration,
    NoCalibration,
    RCPTRiskCalibration,
    fit_weighted_vcg,
)

from configs.config_sampler import _BaseSamplerConfig
from sampling.ace_plus import (
    ACEPlusBasis,
    build_molecule_basis,
    conditional_ess,
    divergence_comparison_metrics,
    effective_sample_size,
    log_weight_rate_features,
    resolve_diagnostics_paths,
    save_diagnostics,
    solve_instantaneous_wls,
    weighted_var,
)
from sampling.probability_path import (
    MoEProbabilityPath,
    estimate_velocity_trick_divergence,
)
from sampling.horizon_archive import midpoint_nodes, normalized_shadow_weight_statistics
from sampling.resampling_diagnostics import (
    resampling_checkpoint_met,
    resampling_criterion_met,
    resolve_resampling_diagnostics_path,
    save_resampling_events,
)

logger = logging.getLogger(__name__)

ParticleState = Float[torch.Tensor, "B data"]
ExpertLogQ = Float[torch.Tensor, "B E 1"]
ParticleLogWeight = Float[torch.Tensor, "B"]  # noqa: F821
Choices = Int[np.ndarray, "B"]  # noqa: F821
CategoryLogits = Float[torch.Tensor, "K"]  # noqa: F821
StateTrajectory = Float[torch.Tensor, "step B data"]
LogWeightTrajectory = Float[torch.Tensor, "step B"]
LogQTrajectory = Float[torch.Tensor, "step B E 1"]
ChoicesTrajectory = Int[np.ndarray, "step B"]

InterleaveFn = Callable[[ParticleState, Choices], ParticleState]
PostprocessFn = Callable[[ParticleState], ParticleState]


@dataclass
class VelocityTrickHistory:
    """Adjacent-step values required by the backward-free divergence estimate."""

    expert_velocity: torch.Tensor | None = None
    noise: torch.Tensor | None = None
    sigma: torch.Tensor | None = None

    def update(self, expert_velocity: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> None:
        self.expert_velocity = expert_velocity.detach()
        self.noise = noise.detach()
        self.sigma = sigma.detach()

    def resample(self, choice: Choices) -> None:
        if self.expert_velocity is None:
            return
        assert self.noise is not None
        assert self.sigma is not None
        self.expert_velocity = self.expert_velocity[choice]
        self.noise = self.noise[choice]
        self.sigma = self.sigma[choice]


@dataclass
class ACEPlusDivergenceCache:
    """Per-particle component divergences held between Hutchinson refreshes."""

    div_velocity: torch.Tensor | None = None
    div_score: torch.Tensor | None = None

    @property
    def is_ready(self) -> bool:
        return self.div_velocity is not None and self.div_score is not None

    def update(self, div_velocity: torch.Tensor, div_score: torch.Tensor) -> None:
        self.div_velocity = div_velocity.detach()
        self.div_score = div_score.detach()

    def resample(self, choice: Choices) -> None:
        if not self.is_ready:
            return
        assert self.div_velocity is not None
        assert self.div_score is not None
        self.div_velocity = self.div_velocity[choice]
        self.div_score = self.div_score[choice]


def load_frozen_controller_schedule(
    configured_path: str,
    *,
    num_sampling_steps: int,
    num_sde_steps: int,
) -> dict[str, object]:
    """Load and strictly validate an independently fitted coefficient path."""
    path = Path(configured_path).expanduser().resolve()
    if path.suffix.lower() == ".pt":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload.get("schema_version", -1)) != 2:
            raise ValueError(f"Unsupported frozen candidate schema in {path}.")
        if int(payload.get("num_sampling_steps", -1)) != num_sampling_steps:
            raise ValueError("Frozen candidate sampling-step mismatch.")
        steps = payload.get("steps")
        if not isinstance(steps, list) or len(steps) != num_sde_steps:
            raise ValueError("Frozen candidate SDE-step count mismatch.")
        for expected_step, entry in enumerate(steps):
            if not isinstance(entry, dict) or int(entry.get("step", -1)) != expected_step:
                raise ValueError("Frozen candidate entries must be contiguous.")
        payload["_resolved_path"] = str(path)
        return payload
    path = Path(configured_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen ACE+ controller schedule does not exist: {path}")
    payload = json.loads(path.read_text())
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported frozen controller schema in {path}.")
    if int(payload.get("num_sampling_steps", -1)) != num_sampling_steps:
        raise ValueError(
            f"Frozen schedule uses {payload.get('num_sampling_steps')} sampling steps, "
            f"but deployment requested {num_sampling_steps}."
        )
    basis_names = payload.get("basis_names")
    steps = payload.get("steps")
    if not isinstance(basis_names, list) or not basis_names:
        raise ValueError(f"Frozen schedule has no basis_names: {path}")
    if not isinstance(steps, list) or len(steps) != num_sde_steps:
        raise ValueError(
            f"Frozen schedule must contain exactly {num_sde_steps} SDE entries; "
            f"found {len(steps) if isinstance(steps, list) else 'invalid'}."
        )
    for expected_step, entry in enumerate(steps):
        if not isinstance(entry, dict) or int(entry.get("step", -1)) != expected_step:
            raise ValueError(f"Frozen schedule entries must be contiguous from step zero ({path}).")
        coefficients = entry.get("coefficients")
        if not isinstance(coefficients, list) or len(coefficients) != len(basis_names):
            raise ValueError(f"Frozen schedule coefficient dimension mismatch at step {expected_step}.")
        if not all(np.isfinite(float(value)) for value in coefficients):
            raise ValueError(f"Frozen schedule has non-finite coefficients at step {expected_step}.")
    payload["_resolved_path"] = str(path)
    logger.info(
        "Loaded frozen %s schedule from %s (%d SDE steps, %d coefficients)",
        payload.get("controller_name", "controller"),
        path,
        len(steps),
        len(basis_names),
    )
    return payload


def computation_overhead_logger(func):
    """
    A decorator to log the computation time and peak VRAM usage of a function.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not torch.cuda.is_available():
            result = func(*args, **kwargs)
            logger.info("CUDA is not available; skipped VRAM logging.")
            return result

        # ``sample`` can run concurrently on cuda:0 and cuda:1.  CUDA events
        # must be created and recorded in the sampler's own device context;
        # using the process-default device produces an invalid resource handle
        # when the configured sampler lives on another GPU.
        sampler_cfg = args[2]
        device = torch.device(sampler_cfg.device)
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()  # pyright: ignore[reportCallIssue]

            try:
                result = func(*args, **kwargs)
            finally:
                end_event.record()  # pyright: ignore[reportCallIssue]
                torch.cuda.synchronize(device)

                elapsed_time_ms = start_event.elapsed_time(end_event)

                peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
                peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
                current_allocated = torch.cuda.memory_allocated(device) / 1024**3
                current_reserved = torch.cuda.memory_reserved(device) / 1024**3

                logger.info(f"Computation time: {elapsed_time_ms / 1000:.4f} s")
                logger.info(f"Peak allocated VRAM: {peak_allocated:.2f} GB")
                logger.info(f"Peak reserved VRAM: {peak_reserved:.2f} GB")
                logger.info(f"Current allocated VRAM: {current_allocated:.2f} GB")
                logger.info(f"Current reserved VRAM: {current_reserved:.2f} GB")

        return result

    return wrapper


class MoEPDESampler:
    """
    A sampler for Mixture-of-Experts Probability Paths (MoE-PDEs) using Euler-Maruyama discretization and optional resampling.
    """

    @staticmethod
    def initialize_particles(
        moe_probability_path: MoEProbabilityPath,
        prior_sbdd: ParticleState,
        batch_size: int,
        device: str,
        generator: torch.Generator,
    ) -> tuple[ParticleState, ExpertLogQ, ParticleLogWeight]:
        """
        Initialize x0, logq, and log weights tensor for the sampler.
        """
        sample_size: int = moe_probability_path.sample_size
        x0: ParticleState = torch.randn(
            batch_size,
            sample_size,
            generator=generator,
            device=device,
        ).to(device)
        # !WARNING!: we assume the 4th expert is the DiffSBDD expert.
        mask_sbdd = moe_probability_path.q_list[3].mask_list[0]
        x0[..., mask_sbdd] = prior_sbdd

        standard_normal_dist = Normal(loc=0.0, scale=1.0)
        logq = standard_normal_dist.log_prob(x0)
        num_experts = len(moe_probability_path.q_list)
        logq: ExpertLogQ = logq.sum(dim=-1, keepdim=True).repeat(1, num_experts).unsqueeze(2)

        logweight: ParticleLogWeight = torch.zeros(batch_size, device=device)

        return x0, logq, logweight

    @classmethod
    @computation_overhead_logger
    def sample(
        cls,
        moe_probability_path: MoEProbabilityPath,
        sampler_cfg: _BaseSamplerConfig,
        prior_sbdd: ParticleState,
        interleave_fns: list[InterleaveFn] | None = None,
        postprocess_fns: list[PostprocessFn] | None = None,
        diagnostics_dir: Path | None = None,
        horizon_context_getter: Callable[[], dict[str, object]] | None = None,
        horizon_archive_metadata: dict[str, object] | None = None,
    ) -> tuple[ParticleState, StateTrajectory, LogWeightTrajectory, LogQTrajectory, ChoicesTrajectory]:
        """Sample MoE paths with SDE updates before ``ode_start_t`` and ODE updates after it.

        During the final ODE phase, particles are propagated deterministically with
        the PF-ODE velocity. The logq tensor, log weights, and resampling choices
        are intentionally frozen in this phase; this is an approximation used to
        avoid endpoint logq/reweighting instabilities while still applying the
        interleave functions to keep conditioning state aligned.
        """
        batch_size = sampler_cfg.batch_size
        device = sampler_cfg.device
        seed = sampler_cfg.seed
        generator = torch.Generator(device=device).manual_seed(seed)
        num_sampling_steps = sampler_cfg.num_sampling_steps
        dt = 1 / num_sampling_steps
        timesteps = torch.arange(0, 1, dt).to(device)

        use_logq = sampler_cfg.use_logq
        dlogq_calc_interval = sampler_cfg.dlogq_calc_interval
        dlogq_noise_scale = sampler_cfg.dlogq_noise_scale

        apply_feynman_kac_correction = bool(
            getattr(sampler_cfg, "apply_feynman_kac_correction", True)
        )
        track_shadow_feynman_kac_weights = bool(
            getattr(sampler_cfg, "ace_plus_track_shadow_feynman_kac_weights", False)
        )
        do_resample = sampler_cfg.do_resample and apply_feynman_kac_correction
        resampling_step_interval = sampler_cfg.resampling_step_interval
        resampling_strategy = str(getattr(sampler_cfg, "resampling_strategy", "fixed_interval")).lower()
        resampling_ess_threshold = float(getattr(sampler_cfg, "resampling_ess_threshold", 0.7))
        resampling_diagnostics_enabled = bool(getattr(sampler_cfg, "resampling_diagnostics", False))
        use_ace_plus = bool(getattr(sampler_cfg, "use_ace_plus", False))
        if track_shadow_feynman_kac_weights and not use_ace_plus:
            raise ValueError("Cumulative shadow FK weights require ACEPlusSampler.")
        if track_shadow_feynman_kac_weights and apply_feynman_kac_correction:
            raise ValueError(
                "Cumulative shadow FK diagnostics require Proposal-Only propagation; "
                "ordinary corrected weights remain a separate sampler state."
            )
        risk_controller = str(getattr(sampler_cfg, "risk_controller", "none")).lower()
        if risk_controller not in {"none", "rcpt", "direct_cv", "ecg", "svgd"}:
            raise ValueError(
                "sampler.risk_controller must be 'none', 'rcpt', 'direct_cv', 'ecg', or 'svgd'."
            )
        schedule_path = getattr(sampler_cfg, "ace_plus_controller_schedule_path", None)
        fit_only = bool(getattr(sampler_cfg, "ace_plus_fit_only", False))
        if fit_only and schedule_path is not None:
            raise ValueError(
                "sampler.ace_plus_fit_only cannot be combined with a frozen "
                "controller schedule."
            )
        gate_step = getattr(sampler_cfg, "correction_gate_step", None)
        if gate_step is not None:
            gate_step = int(gate_step)
            if not 0 <= gate_step < num_sampling_steps:
                raise ValueError("correction_gate_step must lie on the integration grid.")
        divergence_method = str(getattr(sampler_cfg, "divergence_method", "hutchinson")).lower()
        if divergence_method not in {"hutchinson", "velocitytrick"}:
            raise ValueError(
                f"Unsupported divergence method {divergence_method!r}; expected 'hutchinson' or 'velocitytrick'."
            )
        velocity_trick_history = VelocityTrickHistory() if divergence_method == "velocitytrick" else None
        ace_plus_divergence_cache = ACEPlusDivergenceCache() if use_ace_plus else None
        compare_divergence = bool(getattr(sampler_cfg, "ace_plus_compare_divergence", False))
        if compare_divergence and (not use_ace_plus or divergence_method != "velocitytrick"):
            raise ValueError(
                "ace_plus_compare_divergence requires ACE+ with divergence_method='velocitytrick'."
            )
        diagnostics_generator = None
        if compare_divergence:
            diagnostics_seed = int(getattr(sampler_cfg, "ace_plus_divergence_diagnostics_seed", 1729))
            diagnostics_generator = torch.Generator(device=device).manual_seed(seed + diagnostics_seed)

        profile_runtime = bool(getattr(sampler_cfg, "profile_runtime", False))
        moe_probability_path.reset_profile_counters()
        if profile_runtime and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        profile_started = time.perf_counter()

        # Initializations
        x, logq_tensor, logweight_tensor = cls.initialize_particles(
            moe_probability_path=moe_probability_path,
            prior_sbdd=prior_sbdd,
            batch_size=batch_size,
            device=device,
            generator=generator,
        )
        x.requires_grad = True
        shadow_logweight_state = [torch.zeros_like(logweight_tensor)]
        archive_horizon_nodes = bool(
            getattr(sampler_cfg, "ace_plus_archive_horizon_nodes", False)
        )
        horizon_nodes_by_step = (
            {
                node.native_pre_step_index: node
                for node in midpoint_nodes(
                    num_sampling_steps=num_sampling_steps,
                    num_nodes=int(
                        getattr(sampler_cfg, "ace_plus_horizon_num_nodes", 16)
                    ),
                    native_time_direction="increasing",
                )
            }
            if archive_horizon_nodes
            else {}
        )
        horizon_archive_records: list[dict[str, object]] = []
        if archive_horizon_nodes and schedule_path is None:
            raise ValueError(
                "Horizon construction archives require an independently frozen "
                "controller schedule; live online VCG is not a fixed semigroup."
            )

        # For trajectory storage
        x_tensor_list = []
        logweight_tensor_list = []
        shadow_logweight_tensor_list = []
        logq_tensor_list = []
        choices = []
        ace_plus_diagnostics: list[dict[str, float | int | str]] = []
        frozen_candidate_capture: list[dict[str, object]] | None = (
            []
            if bool(getattr(sampler_cfg, "ace_plus_fit_only", False))
            and str(getattr(sampler_cfg, "risk_controller", "none")).lower()
            in {"ecg", "svgd"}
            else None
        )
        resampling_diagnostics: list[dict[str, float | int | str]] = []
        initial_lineages = np.arange(batch_size, dtype=int)

        log_ode_switched = False  # Flag to indicate if ODE solver has been switched
        ode_start_step = ceil(sampler_cfg.ode_start_t * num_sampling_steps)  # Step at which to switch to ODE solver
        controller_schedule = None
        if schedule_path is not None:
            if not use_ace_plus:
                raise ValueError("A frozen controller schedule can only be used by ACEPlusSampler.")
            controller_schedule = load_frozen_controller_schedule(
                str(schedule_path),
                num_sampling_steps=num_sampling_steps,
                num_sde_steps=ode_start_step,
            )
        ha_block_delta = None
        ha_delta_path = getattr(sampler_cfg, "ace_plus_fixed_ha_delta_path", None)
        if ha_delta_path is not None:
            payload = json.loads(Path(ha_delta_path).read_text())
            values = payload.get("delta", payload) if isinstance(payload, dict) else payload
            ha_block_delta = torch.as_tensor(values, dtype=x.dtype, device=x.device).reshape(-1)
            if ha_block_delta.numel() != 48:
                raise ValueError(
                    "Scaffold HA delta file must contain exactly 48 values "
                    "(four temporal blocks by twelve existing fields)."
                )
        ha_relative_beta = None
        ha_relative_beta_path = getattr(
            sampler_cfg, "ace_plus_fixed_ha_relative_beta_path", None
        )
        if ha_relative_beta_path is not None:
            payload = json.loads(Path(ha_relative_beta_path).read_text())
            values = payload.get("beta", payload) if isinstance(payload, dict) else payload
            ha_relative_beta = torch.as_tensor(
                values, dtype=x.dtype, device=x.device
            ).reshape(-1)
            if ha_relative_beta.numel() != 4:
                raise ValueError(
                    "VCG-relative Scaffold HA beta must contain four temporal-block values."
                )
        ha_expert_time_beta = None
        ha_expert_time_beta_path = getattr(
            sampler_cfg, "ace_plus_fixed_ha_expert_time_beta_path", None
        )
        if ha_expert_time_beta_path is not None:
            payload = json.loads(Path(ha_expert_time_beta_path).read_text())
            values = payload.get("beta", payload) if isinstance(payload, dict) else payload
            ha_expert_time_beta = torch.as_tensor(
                values, dtype=x.dtype, device=x.device
            ).reshape(-1)
            if ha_expert_time_beta.numel() != 8:
                raise ValueError(
                    "On-policy Scaffold HA beta must contain eight values "
                    "(two time blocks by four expert families)."
                )
        if sum(value is not None for value in (
            ha_block_delta, ha_relative_beta, ha_expert_time_beta
        )) > 1:
            raise ValueError("Scaffold HA parameterizations are mutually exclusive.")
        capture_gaussian_scores = bool(
            getattr(sampler_cfg, "ace_plus_capture_gaussian_scores", False)
        )
        gaussian_score_accumulator = (
            torch.zeros((batch_size, 48), dtype=torch.float64, device=x.device)
            if capture_gaussian_scores
            else None
        )
        capture_gaussian_relative_scores = bool(
            getattr(
                sampler_cfg, "ace_plus_capture_gaussian_relative_scores", False
            )
        )
        gaussian_relative_score_accumulator = (
            torch.zeros((batch_size, 4), dtype=torch.float64, device=x.device)
            if capture_gaussian_relative_scores
            else None
        )
        shadow_controller_schedules: dict[str, dict[str, object]] = {}
        shadow_schedule_paths = list(
            getattr(sampler_cfg, "ace_plus_shadow_schedule_paths", []) or []
        )
        for shadow_path in shadow_schedule_paths:
            if not use_ace_plus:
                raise ValueError("Shadow controller schedules require ACEPlusSampler.")
            shadow = load_frozen_controller_schedule(
                str(shadow_path),
                num_sampling_steps=num_sampling_steps,
                num_sde_steps=ode_start_step,
            )
            shadow_name = str(shadow.get("controller_name", "frozen")).removeprefix("frozen_")
            if not shadow_name or not shadow_name.replace("_", "").isalnum():
                raise ValueError(f"Invalid shadow controller name {shadow_name!r}.")
            if shadow_name in shadow_controller_schedules:
                raise ValueError(f"Duplicate shadow controller schedule {shadow_name!r}.")
            shadow_controller_schedules[shadow_name] = shadow
        for step, t in enumerate(tqdm(timesteps, desc="MoE Sampling"), start=0):
            if t.dim() == 0:
                t = t * torch.ones(batch_size, 1).to(x.device)

            # The gate is selected on a separate pilot. Resample every tracked
            # particle quantity once, reset weights, then stop correction only.
            if gate_step is not None and step == gate_step:
                gate_choice = cls.resample_particles(logweight_tensor, batch_size, generator=generator)
                x, logq_tensor = cls.resample_particle_tensors(x, logq_tensor, gate_choice)
                initial_lineages = initial_lineages[gate_choice]
                logweight_tensor = torch.zeros_like(logweight_tensor)
                if velocity_trick_history is not None:
                    velocity_trick_history.resample(gate_choice)
                if ace_plus_divergence_cache is not None:
                    ace_plus_divergence_cache.resample(gate_choice)
            correction_active = apply_feynman_kac_correction and (gate_step is None or step < gate_step)

            if step >= ode_start_step:
                if not log_ode_switched:
                    logger.info(
                        f"From step {step} (t={t[0].item():.4f}), switching to ODE solver for deterministic propagation."
                        "It is recommended for numerical stability near t=1."
                    )
                    logger.info(
                        "Note: This will freeze the logq tensor, log weights, and disable resampling for the remaining steps."
                    )
                    log_ode_switched = True

                # ==== ODE Sampling Step =====
                moe_v = moe_probability_path.v(t, x)
                x_next = x + moe_v * dt
                logq_tensor_next = logq_tensor
                logweight_tensor_next = logweight_tensor
                choice = torch.arange(batch_size).numpy()
                phase = "ode"
                criterion_met = False
                resampling_checkpoint = False
                resampled = False
                ess_before_resampling = float(effective_sample_size(logweight_tensor_next).item())
                if not torch.isfinite(x_next).all():
                    raise FloatingPointError(
                        f"Non-finite particle state at ODE sampling step {step}; "
                        "the trial is invalid and will not be evaluated."
                    )

            else:
                # ===== SDE Sampling Step =====
                phase = "sde"
                if use_ace_plus:
                    horizon_capture = None
                    horizon_node = horizon_nodes_by_step.get(step)
                    if horizon_node is not None:
                        horizon_capture = {
                            "node_index": horizon_node.node_index,
                            "normalized_generation_time": horizon_node.normalized_generation_time,
                            "native_sampler_time": horizon_node.native_sampler_time,
                            "native_pre_step_index": horizon_node.native_pre_step_index,
                            "continuous_latent_state": x.detach().cpu(),
                            "expert_log_densities": logq_tensor.detach().cpu(),
                            "cumulative_shadow_log_weights": shadow_logweight_state[0].detach().cpu(),
                            "sampler_generator_state_before_step": generator.get_state().detach().cpu(),
                            "diffsbdd_context": (
                                horizon_context_getter()
                                if horizon_context_getter is not None
                                else None
                            ),
                        }
                    x_next, logq_tensor_next, logweight_tensor_next, step_diagnostics = cls._ace_plus_sde_step(
                        moe_probability_path=moe_probability_path,
                        sampler_cfg=sampler_cfg,
                        step=step,
                        t=t,
                        dt=dt,
                        x=x,
                        logq_tensor=logq_tensor,
                        logweight_tensor=logweight_tensor,
                        shadow_logweight_state=(
                            shadow_logweight_state
                            if track_shadow_feynman_kac_weights
                            else None
                        ),
                        generator=generator,
                        velocity_trick_history=velocity_trick_history,
                        diagnostics_generator=diagnostics_generator,
                        divergence_cache=ace_plus_divergence_cache,
                        correction_active=correction_active,
                        controller_schedule=controller_schedule,
                        shadow_controller_schedules=shadow_controller_schedules,
                        frozen_candidate_capture=frozen_candidate_capture,
                        horizon_capture=horizon_capture,
                        ha_block_delta=ha_block_delta,
                        ha_relative_beta=ha_relative_beta,
                        ha_expert_time_beta=ha_expert_time_beta,
                        gaussian_score_accumulator=gaussian_score_accumulator,
                        gaussian_relative_score_accumulator=(
                            gaussian_relative_score_accumulator
                        ),
                        num_sde_steps=ode_start_step,
                    )
                    if horizon_capture is not None:
                        horizon_archive_records.append(horizon_capture)
                else:
                    moe_mu = moe_probability_path.drift_coeff(t, x)  # Algorithm L4
                    moe_sigma = moe_probability_path.sigma(t)

                    if divergence_method == "velocitytrick":
                        normalized_noise = torch.randn(
                            x.shape, device=x.device, dtype=x.dtype, generator=generator
                        )
                        dW = normalized_noise * np.sqrt(dt)  # noqa: N806
                    else:
                        dW = torch.randn(  # noqa: N806
                            x.shape, device=x.device, dtype=x.dtype, generator=generator
                        ) * np.sqrt(dt)
                    x_next = x + moe_mu * dt + moe_sigma * dW

                    # Preserve the existing ACE/FKC/NR log-q approximation.
                    if use_logq and step % dlogq_calc_interval == 0:
                        dlogq_kwargs = {}
                        if velocity_trick_history is not None:
                            current_expert_velocity = moe_probability_path._expert_v(t, x)
                            div_v, _ = estimate_velocity_trick_divergence(
                                current_expert_velocity,
                                previous_expert_velocity=velocity_trick_history.expert_velocity,
                                previous_noise=velocity_trick_history.noise,
                                previous_sigma=velocity_trick_history.sigma,
                                dt=dt,
                            )
                            div_s = moe_probability_path.score_divergences_from_velocity_divergences(t, x, div_v)
                            dlogq_kwargs = {"div_v": div_v, "div_s": div_s}
                        dlogq_tensor_drift_term, dlogq_tensor_diffusion_term = moe_probability_path.get_dlogq(
                            t,
                            x,
                            generator=generator,
                            **dlogq_kwargs,
                        )
                        logq_tensor_next = logq_tensor + dlogq_tensor_drift_term * (dt * dlogq_calc_interval)
                        logq_tensor_next = logq_tensor_next + torch.einsum(
                            "bij,bij->bi",
                            dlogq_tensor_diffusion_term,
                            dW.unsqueeze(1) * np.sqrt(dlogq_calc_interval) * dlogq_noise_scale,
                        ).unsqueeze(2)
                    else:
                        logq_tensor_next = logq_tensor

                    dlog_weight = moe_probability_path.get_dlog_weight(
                        t, x, use_logq=use_logq, logq_tensor=logq_tensor
                    )
                    if correction_active:
                        logweight_tensor_next = logweight_tensor + dlog_weight * dt
                    else:
                        logweight_tensor_next = logweight_tensor

                    if velocity_trick_history is not None:
                        current_expert_velocity = moe_probability_path._expert_v(t, x)
                        velocity_trick_history.update(
                            current_expert_velocity,
                            normalized_noise,
                            moe_sigma,
                        )

                for tensor_name, tensor in (
                    ("particle state", x_next),
                    ("expert log-density", logq_tensor_next),
                    ("particle log-weight", logweight_tensor_next),
                ):
                    if not torch.isfinite(tensor).all():
                        raise FloatingPointError(
                            f"Non-finite {tensor_name} at sampling step {step}; "
                            "the trial is invalid and will not be evaluated."
                        )

                # Algorithm 11-14: Resampling (if needed)
                ess_before_resampling = float(effective_sample_size(logweight_tensor_next).item())
                resampling_checkpoint = resampling_checkpoint_met(
                    strategy=resampling_strategy,
                    step=step,
                    step_interval=resampling_step_interval,
                )
                criterion_met = resampling_criterion_met(
                    strategy=resampling_strategy,
                    step=step,
                    step_interval=resampling_step_interval,
                    ess=ess_before_resampling,
                    batch_size=batch_size,
                    ess_threshold=resampling_ess_threshold,
                )
                resampled = do_resample and correction_active and criterion_met
                if resampled:
                    choice = cls.resample_particles(logweight_tensor_next, batch_size, generator=generator)
                    x_next, logq_tensor_next = cls.resample_particle_tensors(x_next, logq_tensor_next, choice)
                    initial_lineages = initial_lineages[choice]
                    # Algorithm L14: Reset log weights to zero after resampling
                    logweight_tensor_next = torch.zeros_like(logweight_tensor_next)
                    if use_ace_plus:
                        step_diagnostics["resampled"] = 1
                        step_diagnostics["resampling_event"] = 1
                    if velocity_trick_history is not None:
                        velocity_trick_history.resample(choice)
                    if ace_plus_divergence_cache is not None:
                        ace_plus_divergence_cache.resample(choice)
                else:
                    choice = torch.arange(batch_size).numpy()

                if use_ace_plus and bool(getattr(sampler_cfg, "ace_plus_diagnostics", True)):
                    ace_plus_diagnostics.append(step_diagnostics)

            if resampling_diagnostics_enabled:
                unique, counts = np.unique(choice, return_counts=True)
                resampling_diagnostics.append(
                    {
                        "step": step,
                        "t": float(t[0].item()),
                        "phase": phase,
                        "sampler": sampler_cfg.name,
                        "resampling_strategy": resampling_strategy,
                        "resampling_step_interval": resampling_step_interval,
                        "do_resample": int(do_resample),
                        "apply_feynman_kac_correction": int(apply_feynman_kac_correction),
                        "resampling_eligible": int(
                            do_resample
                            and correction_active
                            and phase == "sde"
                            and resampling_checkpoint
                        ),
                        "ess_before_resampling": ess_before_resampling,
                        "ess_fraction": ess_before_resampling / batch_size,
                        "ess_threshold_fraction": resampling_ess_threshold,
                        "ess_threshold_absolute": resampling_ess_threshold * batch_size,
                        "criterion_met": int(criterion_met),
                        "resampled": int(resampled),
                        "num_unique_ancestors": int(len(unique)),
                        "max_offspring": int(counts.max()),
                        "ancestry": ";".join(str(int(index)) for index in choice),
                        "num_unique_initial_lineages": int(np.unique(initial_lineages).size),
                        "initial_lineage_ancestry": ";".join(
                            str(int(index)) for index in initial_lineages
                        ),
                    }
                )

            x_next = cls.apply_interleave_fns(x_next, choice, interleave_fns)

            # Store trajectories
            x_tensor_list.append(x_next.detach().cpu())
            logweight_tensor_list.append(logweight_tensor_next.detach().cpu())
            shadow_logweight_tensor_list.append(
                shadow_logweight_state[0].detach().cpu()
            )
            logq_tensor_list.append(logq_tensor_next.detach().cpu())
            choices.append(choice)

            # Update for next iteration
            x = x_next
            logq_tensor = logq_tensor_next
            logweight_tensor = logweight_tensor_next

        if (
            apply_feynman_kac_correction
            and bool(getattr(sampler_cfg, "final_resample", False))
        ):
            terminal_ess = float(effective_sample_size(logweight_tensor).item())
            terminal_choice = cls.resample_particles(logweight_tensor, batch_size, generator=generator)
            x, logq_tensor = cls.resample_particle_tensors(x, logq_tensor, terminal_choice)
            x = cls.apply_interleave_fns(x, terminal_choice, interleave_fns)
            initial_lineages = initial_lineages[terminal_choice]
            if resampling_diagnostics_enabled:
                unique, counts = np.unique(terminal_choice, return_counts=True)
                resampling_diagnostics.append(
                    {
                        "step": num_sampling_steps,
                        "t": 1.0,
                        "phase": "terminal",
                        "sampler": sampler_cfg.name,
                        "resampling_strategy": resampling_strategy,
                        "resampling_step_interval": resampling_step_interval,
                        "do_resample": int(do_resample),
                        "apply_feynman_kac_correction": 1,
                        "resampling_eligible": 0,
                        "ess_before_resampling": terminal_ess,
                        "ess_fraction": terminal_ess / batch_size,
                        "ess_threshold_fraction": resampling_ess_threshold,
                        "ess_threshold_absolute": resampling_ess_threshold * batch_size,
                        "criterion_met": 1,
                        "resampled": 1,
                        "num_unique_ancestors": int(len(unique)),
                        "max_offspring": int(counts.max()),
                        "ancestry": ";".join(str(int(index)) for index in terminal_choice),
                        "num_unique_initial_lineages": int(np.unique(initial_lineages).size),
                        "initial_lineage_ancestry": ";".join(
                            str(int(index)) for index in initial_lineages
                        ),
                    }
                )
            logweight_tensor = torch.zeros_like(logweight_tensor)

        x_trajectory = torch.stack(x_tensor_list)
        x1 = cls.apply_postprocess_fns(x, postprocess_fns)
        logweight_trajectory = torch.stack(logweight_tensor_list)
        shadow_logweight_trajectory = torch.stack(shadow_logweight_tensor_list)
        logq_trajectory = torch.stack(logq_tensor_list)
        choices = np.array(choices)

        if capture_gaussian_scores:
            if diagnostics_dir is None:
                raise ValueError(
                    "ace_plus_capture_gaussian_scores requires diagnostics_dir."
                )
            assert gaussian_score_accumulator is not None
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "estimator": "exact_discrete_gaussian_transition_score",
                    "score_definition": (
                        "sum_k (d mu_k / d lambda)^T Sigma_k^-1 "
                        "(X_{k+1}-mu_k), accumulated in four equal SDE-step blocks"
                    ),
                    "num_sampling_steps": num_sampling_steps,
                    "num_sde_steps": ode_start_step,
                    "num_temporal_blocks": 4,
                    "num_basis_fields": 12,
                    "path_scores": gaussian_score_accumulator.detach().cpu(),
                    "terminal_expert_log_densities": logq_tensor.detach().cpu(),
                    "terminal_full_latent_state": x.detach().cpu(),
                    "terminal_postprocessed_state": x1.detach().cpu(),
                    "fixed_ha_delta": (
                        None if ha_block_delta is None else ha_block_delta.detach().cpu()
                    ),
                    "controller_mode": (
                        "online_vcg" if controller_schedule is None else "frozen_vcg"
                    ),
                    "controller_schedule_path": (
                        None if schedule_path is None else str(schedule_path)
                    ),
                },
                diagnostics_dir / "gaussian_transition_scores.pt",
            )

        if capture_gaussian_relative_scores:
            if diagnostics_dir is None:
                raise ValueError(
                    "ace_plus_capture_gaussian_relative_scores requires diagnostics_dir."
                )
            assert gaussian_relative_score_accumulator is not None
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "estimator": "exact_discrete_gaussian_vcg_relative_score",
                    "score_definition": (
                        "four blockwise scores for lambda_k(beta)=(1+beta_b)lambda_k^VCG"
                    ),
                    "num_sampling_steps": num_sampling_steps,
                    "num_sde_steps": ode_start_step,
                    "num_temporal_blocks": 4,
                    "num_basis_fields": 12,
                    "path_scores": gaussian_relative_score_accumulator.detach().cpu(),
                    "controller_schedule_path": (
                        None if schedule_path is None else str(schedule_path)
                    ),
                },
                diagnostics_dir / "gaussian_transition_relative_scores.pt",
            )

        if archive_horizon_nodes and diagnostics_dir is not None:
            if len(horizon_archive_records) != len(horizon_nodes_by_step):
                raise RuntimeError(
                    "Horizon archive did not capture every predeclared midpoint: "
                    f"{len(horizon_archive_records)}/{len(horizon_nodes_by_step)}."
                )
            node_log_weights = torch.stack(
                [
                    record["cumulative_shadow_log_weights"]
                    for record in horizon_archive_records
                ]
            )
            node_weight_stats = normalized_shadow_weight_statistics(node_log_weights)
            for node_index, record in enumerate(horizon_archive_records):
                for key, value in node_weight_stats.items():
                    record[key] = value[node_index]
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "semantics": "single-path semigroup cross-moment archive",
                    "single_endpoint_is_pointwise_semigroup_value": False,
                    "single_endpoint_is_valid_cross_moment_observation": True,
                    "native_time_direction": "increasing_0_to_1",
                    "num_sampling_steps": num_sampling_steps,
                    "num_nodes": len(horizon_archive_records),
                    "controller_schedule_path": str(schedule_path),
                    "controller_name": controller_schedule.get("controller_name"),
                    "metadata": horizon_archive_metadata or {},
                    "nodes": horizon_archive_records,
                    "terminal_full_latent_state": x.detach().cpu(),
                    "terminal_postprocessed_state": x1.detach().cpu(),
                    "terminal_diffsbdd_context": (
                        horizon_context_getter()
                        if horizon_context_getter is not None
                        else None
                    ),
                    "terminal_cumulative_shadow_log_weights": (
                        shadow_logweight_trajectory[-1]
                    ),
                },
                diagnostics_dir / "horizon_shadow_archive.pt",
            )

        if track_shadow_feynman_kac_weights and diagnostics_dir is not None:
            normalized_shadow = torch.softmax(shadow_logweight_trajectory, dim=1)
            shadow_ess = torch.reciprocal(normalized_shadow.square().sum(dim=1))
            shadow_entropy = -(
                normalized_shadow
                * torch.log(normalized_shadow.clamp_min(torch.finfo(normalized_shadow.dtype).tiny))
            ).sum(dim=1)
            shadow_log_normalizer = (
                torch.logsumexp(shadow_logweight_trajectory, dim=1)
                - math.log(batch_size)
            )
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "schema_version": 1,
                    "semantics": "diagnostic cumulative target-law importance weights",
                    "canonical_increment": "g_dynamics * dt from ACE+ correction path",
                    "changes_propagation": False,
                    "enters_controller_fit": False,
                    "triggers_resampling": False,
                    "num_sampling_steps": num_sampling_steps,
                    "native_time_direction": "increasing_0_to_1",
                    "native_times_after_step": torch.arange(
                        1, num_sampling_steps + 1, dtype=torch.float64
                    ) / num_sampling_steps,
                    "cumulative_log_weights": shadow_logweight_trajectory,
                    "normalized_weights": normalized_shadow,
                    "ess": shadow_ess,
                    "max_normalized_weight": normalized_shadow.max(dim=1).values,
                    "weight_entropy": shadow_entropy,
                    "cumulative_log_normalizer": shadow_log_normalizer,
                    "ordinary_log_weights": logweight_trajectory,
                },
                diagnostics_dir / "shadow_feynman_kac_weights.pt",
            )

        if frozen_candidate_capture is not None:
            if diagnostics_dir is None:
                raise ValueError("Frozen candidate capture requires diagnostics_dir.")
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            controller_name = str(getattr(sampler_cfg, "risk_controller", "none")).lower()
            basis_names = list(frozen_candidate_capture[0]["basis_names"])
            torch.save(
                {
                    "schema_version": 2,
                    "controller_name": f"frozen_{controller_name}",
                    "candidate_kind": controller_name,
                    "num_sampling_steps": num_sampling_steps,
                    "num_sde_steps": ode_start_step,
                    "basis_names": basis_names,
                    "pilot_particles": batch_size,
                    "pilot_seed": seed,
                    "steps": frozen_candidate_capture,
                },
                diagnostics_dir / "frozen_candidate_schedule.pt",
            )

        if use_ace_plus and bool(getattr(sampler_cfg, "ace_plus_diagnostics", True)):
            paths = resolve_diagnostics_paths(
                getattr(sampler_cfg, "ace_plus_save_diagnostics", None),
                diagnostics_dir,
            )
            if paths is not None:
                csv_path, summary_path = paths
                save_diagnostics(
                    ace_plus_diagnostics,
                    csv_path=csv_path,
                    summary_path=summary_path,
                    dt=dt,
                    batch_size=batch_size,
                    total_steps=num_sampling_steps,
                    final_ess=float(effective_sample_size(logweight_tensor).item()),
                )
                logger.info("Saved ACE+ diagnostics to %s and %s", csv_path, summary_path)

        if resampling_diagnostics_enabled:
            resampling_path = resolve_resampling_diagnostics_path(
                getattr(sampler_cfg, "resampling_save_diagnostics", None),
                diagnostics_dir,
            )
            if resampling_path is not None:
                save_resampling_events(
                    resampling_diagnostics,
                    csv_path=resampling_path,
                    sampler=sampler_cfg.name,
                    batch_size=batch_size,
                    total_steps=num_sampling_steps,
                    strategy=resampling_strategy,
                    step_interval=resampling_step_interval,
                    ess_threshold=resampling_ess_threshold,
                )
                logger.info("Saved resampling event log to %s", resampling_path)

        if profile_runtime:
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            runtime_profile = {
                "sampler": sampler_cfg.name,
                "num_sampling_steps": num_sampling_steps,
                "num_particles": batch_size,
                "sampling_seconds": time.perf_counter() - profile_started,
                "cached_expert_field_evaluations": (
                    moe_probability_path.cached_expert_field_evaluations
                ),
                "proposal_solve_calls": sum(
                    int(row.get("proposal_solve_performed", 1))
                    for row in ace_plus_diagnostics
                ),
                "proposal_solve_seconds": sum(
                    float(row.get("proposal_solve_seconds", 0.0))
                    for row in ace_plus_diagnostics
                ),
                "peak_allocated_gb": (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                    if torch.cuda.is_available()
                    else 0.0
                ),
                "peak_reserved_gb": (
                    torch.cuda.max_memory_reserved(device) / 1024**3
                    if torch.cuda.is_available()
                    else 0.0
                ),
                "network_count_scope": (
                    "cached component score-field evaluations; divergence-only "
                    "autograd reevaluations are not included"
                ),
            }
            if diagnostics_dir is not None:
                diagnostics_dir.mkdir(parents=True, exist_ok=True)
                profile_path = diagnostics_dir / "runtime_profile.json"
                profile_path.write_text(json.dumps(runtime_profile, indent=2) + "\n")
                logger.info("Saved runtime profile to %s", profile_path)

        return x1.detach(), x_trajectory, logweight_trajectory, logq_trajectory, choices

    @staticmethod
    def _ace_plus_sde_step(
        *,
        moe_probability_path: MoEProbabilityPath,
        sampler_cfg: _BaseSamplerConfig,
        step: int,
        t: torch.Tensor,
        dt: float,
        x: ParticleState,
        logq_tensor: ExpertLogQ,
        logweight_tensor: ParticleLogWeight,
        shadow_logweight_state: list[torch.Tensor] | None = None,
        generator: torch.Generator,
        velocity_trick_history: VelocityTrickHistory | None = None,
        diagnostics_generator: torch.Generator | None = None,
        divergence_cache: ACEPlusDivergenceCache | None = None,
        correction_active: bool | None = None,
        controller_schedule: dict[str, object] | None = None,
        shadow_controller_schedules: dict[str, dict[str, object]] | None = None,
        supplied_normalized_noise: torch.Tensor | None = None,
        frozen_candidate_capture: list[dict[str, object]] | None = None,
        horizon_capture: dict[str, object] | None = None,
        ha_block_delta: torch.Tensor | None = None,
        ha_relative_beta: torch.Tensor | None = None,
        ha_expert_time_beta: torch.Tensor | None = None,
        gaussian_score_accumulator: torch.Tensor | None = None,
        gaussian_relative_score_accumulator: torch.Tensor | None = None,
        num_sde_steps: int | None = None,
    ) -> tuple[ParticleState, ExpertLogQ, ParticleLogWeight, dict[str, float | int | str]]:
        """Apply one ordered ACE+ SDE step using pre-propagation fields."""
        n_probe = int(getattr(sampler_cfg, "ace_plus_num_hutchinson", 1))
        divergence_interval = int(getattr(sampler_cfg, "ace_plus_divergence_interval", 1))
        divergence_method = str(getattr(sampler_cfg, "divergence_method", "hutchinson")).lower()
        refresh_divergence = (
            divergence_interval == 1
            or step % divergence_interval == 0
            or divergence_cache is None
            or not divergence_cache.is_ready
        )
        if refresh_divergence:
            terms = moe_probability_path.get_ace_plus_component_terms(
                t,
                x,
                generator=generator,
                n_probe=n_probe,
                divergence_method=divergence_method,
                previous_expert_velocity=(
                    velocity_trick_history.expert_velocity if velocity_trick_history is not None else None
                ),
                previous_noise=velocity_trick_history.noise if velocity_trick_history is not None else None,
                previous_sigma=velocity_trick_history.sigma if velocity_trick_history is not None else None,
                dt=dt,
                compare_divergence=bool(getattr(sampler_cfg, "ace_plus_compare_divergence", False)),
                diagnostics_generator=diagnostics_generator,
            )
            if divergence_cache is not None:
                divergence_cache.update(terms["div_velocity"], terms["div_score"])
        else:
            assert divergence_cache is not None
            assert divergence_cache.div_velocity is not None
            assert divergence_cache.div_score is not None
            with torch.no_grad():
                expert_score = moe_probability_path._expert_score(t, x)
                expert_v = moe_probability_path._expert_v(t, x)
                gamma = moe_probability_path._gamma(t, x)
                score_star = (gamma * expert_score).sum(dim=1)
                anchor_velocity = (gamma * expert_v).sum(dim=1)
                anchor_divergence = (gamma * divergence_cache.div_velocity).sum(dim=1)
            terms = {
                "gamma": gamma,
                "d_gamma": moe_probability_path._exponent_derivatives(t),
                "expert_v": expert_v,
                "expert_score": expert_score,
                "score_star": score_star,
                "anchor_velocity": anchor_velocity,
                "div_velocity": divergence_cache.div_velocity,
                "div_score": divergence_cache.div_score,
                "anchor_divergence": anchor_divergence,
                "velocity_trick_warm_start": x.new_zeros(()),
            }
        gamma = terms["gamma"]
        d_gamma = terms["d_gamma"]
        expert_v = terms["expert_v"]
        expert_score = terms["expert_score"]
        score_star = terms["score_star"]
        anchor_velocity = terms["anchor_velocity"]
        div_velocity = terms["div_velocity"]
        div_score = terms["div_score"]
        anchor_divergence = terms["anchor_divergence"]

        component_source = div_velocity + (expert_v * expert_score).sum(dim=2, keepdim=True)
        b_t = (d_gamma * logq_tensor).sum(dim=1) - (gamma * component_source).sum(dim=1)
        g_anchor = anchor_divergence + (anchor_velocity * score_star).sum(dim=1, keepdim=True) + b_t

        schedule_entry = (
            controller_schedule["steps"][step]
            if controller_schedule is not None
            else None
        )
        requested_controller_name = str(getattr(sampler_cfg, "risk_controller", "none")).lower()
        frozen_candidate_kind = (
            str(controller_schedule.get("candidate_kind", "")).lower()
            if controller_schedule is not None
            else ""
        )
        svgd_candidate = None
        if frozen_candidate_kind == "svgd":
            assert schedule_entry is not None
            candidate_payload = schedule_entry["svgd_candidate"]
            svgd_candidate = ImageSVGDCandidate(
                centers=candidate_payload["centers"],
                center_scores=candidate_payload["center_scores"],
                bandwidth=float(candidate_payload["bandwidth"]),
            )
            svgd_velocity = svgd_candidate.flat_field(x).to(x)
            svgd_divergence = svgd_candidate.divergence(x).to(x)
            basis = ACEPlusBasis(
                names=("svgd_rbf",),
                velocities=svgd_velocity[:, None, :],
                divergences=svgd_divergence[:, None, None],
                context={"svgd_bandwidth2": [svgd_candidate.bandwidth ** 2]},
            )
        elif controller_schedule is None and requested_controller_name == "svgd":
            svgd_candidate = ImageSVGDCandidate.fit(x.detach(), score_star.detach())
            svgd_velocity = svgd_candidate.flat_field(x).to(x)
            svgd_divergence = svgd_candidate.divergence(x).to(x)
            basis = ACEPlusBasis(
                names=("svgd_rbf",),
                velocities=svgd_velocity[:, None, :],
                divergences=svgd_divergence[:, None, None],
                context={"svgd_bandwidth2": [svgd_candidate.bandwidth ** 2]},
            )
        else:
            basis = build_molecule_basis(
                str(getattr(sampler_cfg, "ace_plus_basis", "component_velocities")),
                x=x,
                expert_velocities=expert_v,
                expert_velocity_divergences=div_velocity,
                anchor_velocity=anchor_velocity,
                anchor_divergence=anchor_divergence,
                expert_scores=expert_score,
                expert_score_divergences=div_score,
                expert_log_densities=logq_tensor,
                basis_context=(
                    schedule_entry.get("basis_context")
                    if schedule_entry is not None
                    else None
                ),
            )
        features = log_weight_rate_features(basis, score_star)
        apply_correction = (
            bool(getattr(sampler_cfg, "apply_feynman_kac_correction", True))
            if correction_active is None else bool(correction_active)
        )
        fit_logweights = logweight_tensor if apply_correction else torch.zeros_like(logweight_tensor)
        particle_weights = torch.softmax(fit_logweights, dim=0)[:, None]
        direct_cv_decision = None
        direct_cv_quadratic: dict[str, float] | None = None
        if controller_schedule is None:
            if bool(getattr(sampler_cfg, "profile_runtime", False)) and torch.cuda.is_available():
                torch.cuda.synchronize(x.device)
            proposal_solve_started = time.perf_counter()
            ridge = float(getattr(sampler_cfg, "ace_plus_ridge", 1e-4))
            max_rank = getattr(sampler_cfg, "ace_plus_max_rank", None)
            fit = fit_weighted_vcg(
                features,
                g_anchor,
                particle_weights,
                ridge=ridge,
                max_rank=max_rank,
            )
            controller_name = str(getattr(sampler_cfg, "risk_controller", "none")).lower()
            external_raw_lamb = None
            if controller_name == "ecg":
                if not all(name.startswith("score:") for name in basis.names):
                    raise ValueError("ECG requires sampler.ace_plus_basis=scores.")
                external_raw_lamb = fit_image_ecg(
                    anchor_response=g_anchor.squeeze(-1),
                    log_probabilities=logq_tensor.squeeze(-1),
                    class_gradients=expert_score,
                    probability_flow_scale=1.0,
                    weights=particle_weights.squeeze(-1),
                    ridge=ridge,
                ).to(features.dtype)
            elif controller_name == "svgd":
                external_raw_lamb = features.new_ones((1,))
            if external_raw_lamb is not None:
                coefficient_clip = getattr(sampler_cfg, "ace_plus_lambda_clip", None)
                external_lamb = external_raw_lamb
                external_clip_event = False
                if coefficient_clip is not None:
                    clipped = external_lamb.clamp(-float(coefficient_clip), float(coefficient_clip))
                    external_clip_event = bool(torch.any(clipped != external_lamb).item())
                    external_lamb = clipped
                external_selected = weighted_var(
                    g_anchor + features @ external_lamb[:, None], particle_weights
                ).to(torch.float64)
                zero = fit.anchor_residual.new_zeros(())
                one = fit.anchor_residual.new_ones(())
                n_eff = torch.reciprocal(torch.sum(fit.normalized_weights.square()))
                decision = ControlDecision(
                    coefficients=external_lamb.to(torch.float64),
                    alpha=one,
                    H_hat=torch.clamp(fit.anchor_residual - external_selected, min=0.0),
                    P_hat=zero,
                    empirical_gain=torch.clamp(fit.anchor_residual - external_selected, min=0.0),
                    loo_residual=external_selected,
                    effective_rank=fit.effective_rank,
                    regression_effective_count=n_eff,
                    max_leverage=zero,
                    anchor_residual=fit.anchor_residual,
                    selected_training_residual=external_selected,
                    coefficient_norm=torch.linalg.vector_norm(external_lamb.to(torch.float64)),
                    clip_event=external_clip_event,
                    fallback_event=False,
                    solve_status=f"{controller_name}_raw_candidate",
                    loo_method="external_candidate_raw",
                )
            if external_raw_lamb is None:
                if controller_name == "rcpt":
                    controller = RCPTRiskCalibration(
                        ridge=ridge,
                        residual_tolerance=1e-6,
                        penalty_scale=float(
                            getattr(sampler_cfg, "ace_plus_penalty_scale", 1.0)
                        ),
                    )
                elif controller_name == "direct_cv":
                    controller = DirectCVCalibration(
                        ridge=ridge,
                        residual_tolerance=1e-6,
                    )
                else:
                    controller = NoCalibration(residual_tolerance=1e-6)
                decision = controller.apply(
                    fit, coefficient_clip=getattr(sampler_cfg, "ace_plus_lambda_clip", None)
                )
            direct_cv_controller = None
            if controller_name == "direct_cv":
                assert isinstance(controller, DirectCVCalibration)
                direct_cv_controller = controller
                direct_cv_decision = decision
            elif controller_name not in {"ecg", "svgd"} and bool(getattr(sampler_cfg, "ace_plus_record_direct_cv", False)):
                direct_cv_controller = DirectCVCalibration(
                    ridge=ridge,
                    residual_tolerance=1e-6,
                )
                direct_cv_decision = direct_cv_controller.apply(
                    fit,
                    coefficient_clip=getattr(sampler_cfg, "ace_plus_lambda_clip", None),
                )
            if direct_cv_controller is not None:
                if direct_cv_controller.last_quadratic is None:
                    raise RuntimeError("Direct-CV calibration did not retain its LOO quadratic.")
                direct_cv_quadratic = {
                    name: float(value.item())
                    for name, value in direct_cv_controller.last_quadratic.items()
                }
            if bool(getattr(sampler_cfg, "profile_runtime", False)) and torch.cuda.is_available():
                torch.cuda.synchronize(x.device)
            proposal_solve_seconds = time.perf_counter() - proposal_solve_started
            raw_lamb = (external_raw_lamb if external_raw_lamb is not None else fit.coefficients).to(features.dtype)
            lamb = decision.coefficients.to(features.dtype)
            lambda_was_clipped = decision.clip_event
            solve_status = decision.solve_status
            alpha = float(decision.alpha.item())
            h_hat = float(decision.H_hat.item())
            p_hat = float(decision.P_hat.item())
            empirical_gain = float(decision.empirical_gain.item())
            loo_residual = float(decision.loo_residual.item())
            effective_rank = float(decision.effective_rank.item())
            regression_effective_count = float(decision.regression_effective_count.item())
            max_leverage = float(decision.max_leverage.item())
            fallback_event = int(decision.fallback_event)
            clip_event = int(decision.clip_event)
            loo_method = decision.loo_method
            proposal_solve_performed = 1
            if frozen_candidate_capture is not None:
                capture_entry: dict[str, object] = {
                    "step": step,
                    "t": float(t[0].item()),
                    "basis_names": list(basis.names),
                    "coefficients": lamb.detach().cpu().tolist(),
                    "alpha": alpha,
                    "clip_event": clip_event,
                }
                if controller_name == "svgd":
                    if svgd_candidate is None:
                        raise RuntimeError("SVGD candidate capture is missing pilot parameters.")
                    capture_entry["svgd_candidate"] = {
                        "centers": svgd_candidate.centers.detach().cpu(),
                        "center_scores": svgd_candidate.center_scores.detach().cpu(),
                        "bandwidth": float(svgd_candidate.bandwidth),
                    }
                frozen_candidate_capture.append(capture_entry)
        else:
            schedule_basis_names = tuple(str(name) for name in controller_schedule["basis_names"])
            if schedule_basis_names != basis.names:
                raise ValueError(
                    "Frozen schedule basis does not match the deployment basis: "
                    f"{schedule_basis_names!r} != {basis.names!r}."
                )
            assert schedule_entry is not None
            lamb = features.new_tensor(schedule_entry["coefficients"])
            raw_lamb = lamb
            controller_name = str(controller_schedule.get("controller_name", "frozen"))
            lambda_was_clipped = int(schedule_entry.get("clip_event", 0))
            solve_status = "frozen_schedule"
            alpha = float(schedule_entry.get("alpha", 1.0))
            h_hat = float(schedule_entry.get("H_hat", 0.0))
            p_hat = float(schedule_entry.get("P_hat", 0.0))
            empirical_gain = float(schedule_entry.get("empirical_gain", 0.0))
            loo_residual = float(schedule_entry.get("loo_residual", 0.0))
            effective_rank = float(schedule_entry.get("effective_rank", 0.0))
            regression_effective_count = float(
                schedule_entry.get("regression_effective_count", 0.0)
            )
            max_leverage = float(schedule_entry.get("max_leverage", 0.0))
            fallback_event = int(schedule_entry.get("fallback_event", 0))
            clip_event = int(schedule_entry.get("clip_event", 0))
            loo_method = "independent_pilot_frozen"
            proposal_solve_seconds = 0.0
            proposal_solve_performed = 0

        # Preserve the unmodified VCG coefficient for the low-dimensional
        # relative-score parameterization before applying either HA update.
        vcg_reference_lamb = lamb.clone()
        if ha_block_delta is not None:
            if ha_block_delta.numel() != 48:
                raise ValueError("Scaffold HA delta must contain 12 x 4 = 48 values.")
            if len(basis.names) != 12:
                raise ValueError("Scaffold HA delta requires the existing 12-field basis.")
            if num_sde_steps is None or num_sde_steps <= 0:
                raise ValueError("num_sde_steps is required for blockwise Scaffold HA.")
            block = min(3, (4 * step) // num_sde_steps)
            fixed_delta = ha_block_delta.reshape(4, 12)[block].to(
                device=lamb.device, dtype=lamb.dtype
            )
            lamb = lamb + fixed_delta
        if ha_relative_beta is not None:
            if len(basis.names) != 12:
                raise ValueError("VCG-relative Scaffold HA requires the 12-field basis.")
            if num_sde_steps is None or num_sde_steps <= 0:
                raise ValueError("num_sde_steps is required for blockwise Scaffold HA.")
            block = min(3, (4 * step) // num_sde_steps)
            lamb = lamb * (1.0 + ha_relative_beta[block].to(lamb))
        if ha_expert_time_beta is not None:
            if len(basis.names) != 12:
                raise ValueError("Expert-time Scaffold HA requires the 12-field basis.")
            if num_sde_steps is None or num_sde_steps <= 0:
                raise ValueError("num_sde_steps is required for expert-time Scaffold HA.")
            if not all("relative_logq_legendre" in name for name in basis.names):
                raise ValueError("Expert-time Scaffold HA requires the gated expert basis.")
            time_block = min(1, (2 * step) // num_sde_steps)
            expert_beta = ha_expert_time_beta.reshape(2, 4)[time_block].to(lamb)
            expert_scale = torch.cat([1.0 + expert_beta] * 3)
            lamb = lamb * expert_scale

        g_selected = g_anchor + features @ lamb[:, None]
        g_vcg_reference = g_anchor + features @ vcg_reference_lamb[:, None]
        g_raw_selected = g_anchor + features @ raw_lamb[:, None]
        var_anchor = weighted_var(g_anchor, particle_weights)
        var_selected = weighted_var(g_selected, particle_weights)
        var_vcg_reference = weighted_var(g_vcg_reference, particle_weights)
        var_raw_selected = weighted_var(g_raw_selected, particle_weights)
        shadow_metrics: dict[str, float] = {}
        for shadow_name, shadow_schedule in (shadow_controller_schedules or {}).items():
            shadow_basis_names = tuple(str(name) for name in shadow_schedule["basis_names"])
            if shadow_basis_names != basis.names:
                raise ValueError(
                    f"Shadow schedule {shadow_name!r} basis does not match deployment basis."
                )
            shadow_entry = shadow_schedule["steps"][step]
            shadow_lamb = features.new_tensor(shadow_entry["coefficients"])
            shadow_g = g_anchor + features @ shadow_lamb[:, None]
            shadow_var = weighted_var(shadow_g, particle_weights)
            shadow_cess = conditional_ess(
                fit_logweights,
                shadow_g.squeeze(-1) * dt,
            )
            shadow_metrics[f"shadow_var_{shadow_name}"] = float(shadow_var.item())
            shadow_metrics[f"shadow_cess_{shadow_name}"] = float(shadow_cess.item())
            shadow_metrics[f"shadow_lambda_norm_{shadow_name}"] = float(
                torch.linalg.vector_norm(shadow_lamb).item()
            )

        dynamics_lamb = (
            torch.zeros_like(lamb)
            if bool(getattr(sampler_cfg, "ace_plus_fit_only", False))
            and controller_schedule is None
            else lamb
        )
        g_dynamics = g_anchor + features @ dynamics_lamb[:, None]
        selected_velocity = anchor_velocity + torch.einsum(
            "bkd,k->bd", basis.velocities, dynamics_lamb
        )
        relative_score_velocity = torch.einsum(
            "bkd,k->bd", basis.velocities, vcg_reference_lamb
        )
        if horizon_capture is not None:
            horizon_capture.update(
                {
                    "target_score": score_star.detach().cpu(),
                    "basis_velocities": basis.velocities.detach().cpu(),
                    "basis_divergences": basis.divergences.detach().cpu(),
                    "residual_features_a_t": features.detach().cpu(),
                    "reference_residual_r_t": g_dynamics.squeeze(-1).detach().cpu(),
                    "frozen_vcg_coefficients": dynamics_lamb.detach().cpu(),
                    "basis_names": list(basis.names),
                    "basis_context": basis.context,
                }
            )
        ess_before = effective_sample_size(logweight_tensor)
        c_ess_anchor = conditional_ess(fit_logweights, g_anchor.squeeze(-1) * dt)
        c_ess_selected = conditional_ess(fit_logweights, g_selected.squeeze(-1) * dt)
        canonical_logweight_increment = g_dynamics.squeeze(-1) * dt
        correction_logweight_next = fit_logweights + canonical_logweight_increment
        current_cumulative_shadow = (
            shadow_logweight_state[0]
            if shadow_logweight_state is not None
            else torch.zeros_like(logweight_tensor)
        )
        cumulative_shadow_logweight_next = (
            current_cumulative_shadow + canonical_logweight_increment
        )
        if shadow_logweight_state is not None:
            shadow_logweight_state[0] = cumulative_shadow_logweight_next.detach()
        shadow_ess_after_increment = effective_sample_size(
            cumulative_shadow_logweight_next
        )
        if apply_correction:
            logweight_next = correction_logweight_next
        else:
            logweight_next = logweight_tensor
        ess_after_increment = effective_sample_size(logweight_next)

        sigma = moe_probability_path.sigma(t)
        if supplied_normalized_noise is not None:
            if supplied_normalized_noise.shape != x.shape:
                raise ValueError(
                    "Supplied Brownian noise must match the current particle-state shape."
                )
            normalized_noise = supplied_normalized_noise.to(
                device=x.device, dtype=x.dtype
            )
            dW = normalized_noise * np.sqrt(dt)  # noqa: N806
        elif velocity_trick_history is not None:
            normalized_noise = torch.randn(
                x.shape,
                device=x.device,
                dtype=x.dtype,
                generator=generator,
            )
            dW = normalized_noise * np.sqrt(dt)  # noqa: N806
        else:
            normalized_noise = torch.randn(
                x.shape,
                device=x.device,
                dtype=x.dtype,
                generator=generator,
            )
            dW = normalized_noise * np.sqrt(dt)  # noqa: N806
        selected_sde_drift = selected_velocity + 0.5 * sigma.square() * score_star
        x_next = x + selected_sde_drift * dt + sigma * dW

        if gaussian_score_accumulator is not None:
            if gaussian_score_accumulator.shape != (x.shape[0], 48):
                raise ValueError("Gaussian score accumulator must have shape [batch, 48].")
            if len(basis.names) != 12:
                raise ValueError("Gaussian Scaffold-HA score requires the 12-field basis.")
            if num_sde_steps is None or num_sde_steps <= 0:
                raise ValueError("num_sde_steps is required for Gaussian score capture.")
            block = min(3, (4 * step) // num_sde_steps)
            # mu = x + dt * drift and Cov = sigma^2 * dt * I.  Therefore
            # (dmu/dlambda)^T Cov^-1 (x_next-mu)
            # = sqrt(dt) * <basis_velocity, normalized_noise> / sigma.
            score_increment = (
                math.sqrt(dt)
                * torch.einsum("bkd,bd->bk", basis.velocities, normalized_noise)
                / sigma.reshape(x.shape[0], 1).clamp_min(torch.finfo(x.dtype).eps)
            )
            gaussian_score_accumulator[
                :, block * 12 : (block + 1) * 12
            ] += score_increment.to(gaussian_score_accumulator.dtype)

        if gaussian_relative_score_accumulator is not None:
            if len(basis.names) != 12:
                raise ValueError(
                    "Gaussian VCG-relative score requires the 12-field basis."
                )
            if num_sde_steps is None or num_sde_steps <= 0:
                raise ValueError(
                    "num_sde_steps is required for Gaussian relative-score capture."
                )
            block = min(3, (4 * step) // num_sde_steps)
            relative_increment = (
                math.sqrt(dt)
                * torch.einsum(
                    "bd,bd->b", relative_score_velocity, normalized_noise
                )
                / sigma.reshape(x.shape[0]).clamp_min(torch.finfo(x.dtype).eps)
            )
            gaussian_relative_score_accumulator[:, block] += relative_increment.to(
                gaussian_relative_score_accumulator.dtype
            )

        dlogq_drift, dlogq_diffusion = moe_probability_path.get_dlogq(
            t,
            x,
            generator=generator,
            v_star=selected_velocity,
            div_v=div_velocity,
            div_s=div_score,
            n_probe=n_probe,
        )
        logq_next = logq_tensor + dlogq_drift * dt
        logq_next = logq_next + torch.einsum(
            "bed,bed->be",
            dlogq_diffusion,
            dW.unsqueeze(1),
        ).unsqueeze(-1)

        if velocity_trick_history is not None:
            velocity_trick_history.update(expert_v, normalized_noise, sigma)

        removable = torch.clamp(var_anchor - var_selected, min=0.0)
        floor = torch.clamp(var_anchor - removable, min=0.0)
        r2 = removable / var_anchor.clamp_min(1e-12)
        diagnostics: dict[str, float | int | str] = {
            "step": step,
            "t": float(t[0].item()),
            "time": float(t[0].item()),
            "var_anchor": float(var_anchor.item()),
            "var_selected": float(var_selected.item()),
            "var_vcg_reference": float(var_vcg_reference.item()),
            "var_raw_selected": float(var_raw_selected.item()),
            "anchor_residual": float(var_anchor.item()),
            "selected_training_residual": float(var_selected.item()),
            "floor": float(floor.item()),
            "removable": float(removable.item()),
            "r2": float(r2.item()),
            "lambda_norm": float(torch.linalg.vector_norm(lamb).item()),
            "coefficient_norm": float(torch.linalg.vector_norm(lamb).item()),
            "max_abs_lambda": float(torch.max(torch.abs(lamb)).item()),
            "unclipped_lambda_norm": float(torch.linalg.vector_norm(raw_lamb).item()),
            "unclipped_max_abs_lambda": float(torch.max(torch.abs(raw_lamb)).item()),
            "lambda_was_clipped": int(lambda_was_clipped),
            "ess_before": float(ess_before.item()),
            "ess_after_increment": float(ess_after_increment.item()),
            "particle_ess": float(ess_after_increment.item()),
            "shadow_ess_after_increment": float(shadow_ess_after_increment.item()),
            "resampled": 0,
            "c_ess_anchor": float(c_ess_anchor.item()),
            "c_ess_selected": float(c_ess_selected.item()),
            "condition_number_anchor": float(x.shape[0] / max(float(c_ess_anchor.item()), 1e-12)),
            "condition_number_selected": float(x.shape[0] / max(float(c_ess_selected.item()), 1e-12)),
            "condition_number_excess": float(x.shape[0] / max(float(c_ess_selected.item()), 1e-12) - 1.0),
            "apply_feynman_kac_correction": int(apply_correction),
            "correction_active": int(apply_correction),
            "basis_size": len(basis.names),
            "active_basis_count": int(torch.count_nonzero(lamb).item()),
            "solve_status": solve_status,
            "alpha": alpha,
            "H_hat": h_hat,
            "P_hat": p_hat,
            "empirical_gain": empirical_gain,
            "loo_residual": loo_residual,
            "effective_rank": effective_rank,
            "regression_effective_count": regression_effective_count,
            "max_leverage": max_leverage,
            "fallback_event": fallback_event,
            "clip_event": clip_event,
            "resampling_event": 0,
            "risk_controller": controller_name,
            "loo_method": loo_method,
            "proposal_solve_seconds": proposal_solve_seconds,
            "proposal_solve_performed": proposal_solve_performed,
            "fit_only_anchor_propagation": int(
                bool(getattr(sampler_cfg, "ace_plus_fit_only", False))
            ),
            "divergence_method": str(getattr(sampler_cfg, "divergence_method", "hutchinson")).lower(),
            "velocity_trick_warm_start": int(terms["velocity_trick_warm_start"].item()),
            "divergence_refreshed": int(refresh_divergence),
            "ace_plus_divergence_interval": divergence_interval,
        }
        diagnostics.update(shadow_metrics)
        if direct_cv_quadratic is not None:
            assert direct_cv_decision is not None
            diagnostics.update(
                {
                    "directloo_alpha": float(direct_cv_decision.alpha.item()),
                    "directloo_H_hat": float(direct_cv_decision.H_hat.item()),
                    "directloo_P_hat": float(direct_cv_decision.P_hat.item()),
                    "directloo_clip_event": int(direct_cv_decision.clip_event),
                    "directloo_fallback_event": int(direct_cv_decision.fallback_event),
                    "directloo_quadratic_constant": direct_cv_quadratic["constant"],
                    "directloo_quadratic_linear": direct_cv_quadratic["linear"],
                    "directloo_quadratic_curvature": direct_cv_quadratic["curvature"],
                    "directloo_loss_alpha_0": direct_cv_quadratic["loss_alpha_0"],
                    "directloo_loss_alpha_1": direct_cv_quadratic["loss_alpha_1"],
                    "directloo_loss_selected": direct_cv_quadratic["loss_selected"],
                }
            )
        for basis_index, basis_name in enumerate(basis.names):
            diagnostics[f"basis_{basis_index}_name"] = basis_name
            diagnostics[f"lambda_{basis_index}"] = float(lamb[basis_index].item())
            diagnostics[f"vcg_reference_lambda_{basis_index}"] = float(
                vcg_reference_lamb[basis_index].item()
            )
            diagnostics[f"raw_lambda_{basis_index}"] = float(raw_lamb[basis_index].item())
            if direct_cv_decision is not None:
                diagnostics[f"directloo_lambda_{basis_index}"] = float(
                    direct_cv_decision.coefficients[basis_index].item()
                )
        if basis.context is not None and "relative_logq_center" in basis.context:
            for expert_index, value in enumerate(
                basis.context["relative_logq_center"]
            ):
                diagnostics[f"basis_logq_center_{expert_index}"] = value
            for expert_index, value in enumerate(
                basis.context["relative_logq_scale"]
            ):
                diagnostics[f"basis_logq_scale_{expert_index}"] = value
        hutchinson_div_velocity = terms.get("hutchinson_div_velocity")
        if hutchinson_div_velocity is not None:
            diagnostics.update(
                divergence_comparison_metrics(
                    div_velocity,
                    hutchinson_div_velocity,
                    relative_epsilon=float(
                        getattr(sampler_cfg, "ace_plus_divergence_relative_epsilon", 1e-8)
                    ),
                    valid=not bool(terms["velocity_trick_warm_start"].item()),
                )
            )
        return x_next.detach(), logq_next.detach(), logweight_next.detach(), diagnostics

    @staticmethod
    def resample_particle_tensors(
        x: ParticleState,
        logq_tensor: ExpertLogQ,
        choice: Choices,
    ) -> tuple[ParticleState, ExpertLogQ]:
        """Apply one ancestry vector to particles and every tracked expert log q."""
        return x[choice], logq_tensor[choice]

    @staticmethod
    def apply_interleave_fns(
        x: ParticleState,
        choices: Choices,
        interleave_fns: list[InterleaveFn] | None,
    ) -> ParticleState:
        if interleave_fns is None:
            return x

        for interleave_fn in interleave_fns:
            x = interleave_fn(x, choices)
        return x

    @staticmethod
    def apply_postprocess_fns(
        x: ParticleState,
        postprocess_fns: list[PostprocessFn] | None,
    ) -> ParticleState:
        if postprocess_fns is None:
            return x

        for postprocess_fn in postprocess_fns:
            x = postprocess_fn(x)
        return x

    @staticmethod
    def resample_particles(
        logits: CategoryLogits,
        num_out_particles: int,  # (B,)
        generator: torch.Generator,
        tol: float = 1e-6,
        stratified: bool = True,
    ) -> Choices:
        """
        Draw one categorical sample per row of `logits` using stratified uniforms.
        - Collapses tiny probs (<= tol) to 0 and renormalizes.
        - Uses torch.searchsorted on the CDF to avoid np.digitize monotonicity errors.

        Args:
            logits: shape (K, 1)
            num_out_particles: number of particles to sample (i.e. output batch size), shape (B,)
            tol: probabilities <= tol are collapsed to zero
            stratified: use stratified uniforms across [0,1)

        Returns:
            ids: LongTensor of shape (B,) with chosen category per row
            None: placeholder to match your original signature
        """
        logits = logits.unsqueeze(0).expand(num_out_particles, -1)
        num_rows, num_categories = logits.shape

        # Stable softmax, then collapse tiny probs
        probs = torch.softmax(logits, dim=-1)
        probs = torch.where(probs <= tol, torch.zeros_like(probs), probs)

        # Renormalize (rows that got fully zeroed become uniform)
        row_sum = probs.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(probs, 1.0 / num_categories)
        probs = torch.where(row_sum > 0, probs / row_sum.clamp_min(torch.finfo(probs.dtype).eps), uniform)

        # CDF (non-decreasing; duplicates OK)
        cdf = torch.cumsum(probs, dim=-1).clamp(max=1.0)

        # Stratified uniforms u in [0,1)
        if stratified:
            base = torch.rand((), device=logits.device, dtype=logits.dtype, generator=generator)
            # center within each stratum (optional but nice)
            u = (base + (torch.arange(num_rows, device=logits.device, dtype=logits.dtype) + 0.5) / num_rows) % 1.0
        else:
            u = torch.rand(num_rows, device=logits.device, dtype=logits.dtype, generator=generator)

        # Use torch.searchsorted to find the indices where u would be inserted to maintain order in cdf
        ids = torch.searchsorted(cdf, u.unsqueeze(-1), right=True).squeeze(-1)
        ids = ids.clamp_(0, num_categories - 1)

        return ids.cpu().numpy()
