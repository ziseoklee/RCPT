import math
from dataclasses import dataclass, field


@dataclass
class _BaseSamplerConfig:
    name: str
    use_logq: bool
    do_resample: bool
    dlogq_calc_interval: int = (
        10  # How often to calculate dlogq correction term. This is effectively the step size for logq correction.
    )
    dlogq_noise_scale: float = 3.16227766017  # sqrt(10)
    resampling_step_interval: int = 10
    # ``fixed_interval`` preserves the original behavior exactly. The
    # alternative resamples only when ESS / batch_size falls below this fraction.
    resampling_strategy: str = "fixed_interval"
    resampling_ess_threshold: float = 0.7
    resampling_diagnostics: bool = False
    resampling_save_diagnostics: str | None = None
    # General sampling parameters
    num_sampling_steps: int = 500
    ode_start_t: float = 0.98  # At `ode_start_t` < t <= 1.0, use ODE sampling to avoid endpoint instability.
    batch_size: int = 5
    device: str = "cuda:0"
    seed: int = 42  # Random seed for reproducibility
    divergence_method: str = "hutchinson"
    profile_runtime: bool = False
    # Risk-only diagnostics can stop before RDKit molecule construction.
    # Sampling states and terminal tensors are still saved.
    decode_molecules: bool = True
    # Decouple proposal transport from Feynman--Kac correction.  Disabling this
    # leaves log-density tracking available to PIVOT but keeps particle weights
    # uniform and disables resampling.
    apply_feynman_kac_correction: bool = True
    # For corrected benchmark cells, optionally turn the remaining terminal
    # normalized weights into an unweighted output population.
    final_resample: bool = False
    # Optional step selected from an independent pilot residual profile.
    correction_gate_step: int | None = None
    risk_controller: str = "none"

    def __post_init__(self) -> None:
        strategy = self.resampling_strategy.lower()
        if strategy not in {
            "fixed_interval",
            "ess_threshold",
            "ess_threshold_interval",
        }:
            raise ValueError(
                "resampling_strategy must be 'fixed_interval', 'ess_threshold', "
                "or 'ess_threshold_interval', "
                f"got {self.resampling_strategy!r}."
            )
        if self.resampling_step_interval <= 0:
            raise ValueError("resampling_step_interval must be positive.")
        if not math.isfinite(float(self.resampling_ess_threshold)) or not (
            0.0 < self.resampling_ess_threshold <= 1.0
        ):
            raise ValueError("resampling_ess_threshold must be finite and in (0, 1].")
        if self.correction_gate_step is not None and self.correction_gate_step < 0:
            raise ValueError("correction_gate_step must be nonnegative or null.")
        if self.risk_controller.lower() not in {"none", "rcpt", "direct_cv", "ecg", "svgd"}:
            raise ValueError(
                "risk_controller must be 'none', 'rcpt', 'direct_cv', 'ecg', or 'svgd'."
            )


@dataclass
class NRSamplerConfig(_BaseSamplerConfig):
    name: str = "NRSampler"
    use_logq: bool = False
    do_resample: bool = False


@dataclass
class FKCSamplerConfig(_BaseSamplerConfig):
    name: str = "FKCSampler"
    do_resample: bool = True
    use_logq: bool = False


@dataclass
class ACESamplerConfig(_BaseSamplerConfig):
    name: str = "ACESampler"
    do_resample: bool = True
    use_logq: bool = True


@dataclass
class ACEPlusSamplerConfig(_BaseSamplerConfig):
    """ACE with a per-step, within-class variance-minimized proposal drift."""

    name: str = "ACEPlusSampler"
    do_resample: bool = True
    use_logq: bool = True
    use_ace_plus: bool = True
    # ``component_relative_logq_legendre3`` is the opt-in twelve-field
    # finite-particle stress basis (four components times three bounded gates).
    ace_plus_basis: str = "component_velocities"
    ace_plus_ridge: float = 1e-4
    # Optional principal-subspace restriction for finite-particle controller
    # fitting. None preserves the original full-basis VCG/RCPT estimator.
    ace_plus_max_rank: int | None = None
    # Multiplicative calibration of the RCPT estimation penalty. The default
    # of one preserves the paper estimator; other values must be selected on a
    # disjoint calibration ensemble.
    ace_plus_penalty_scale: float = 1.0
    ace_plus_lambda_clip: float | None = 1.0
    ace_plus_num_hutchinson: int = 1
    # Recompute Hutchinson divergences every N SDE steps. Values above one are
    # an opt-in zero-order-hold approximation; fresh fields and WLS are still
    # evaluated every step.
    ace_plus_divergence_interval: int = 1
    ace_plus_diagnostics: bool = True
    ace_plus_save_diagnostics: str | None = None
    # Audit-only: evaluate Direct deletion-LOO alpha from the exact same VCG
    # fit while leaving the selected online controller unchanged.
    ace_plus_record_direct_cv: bool = False
    # Fit and log an online controller while propagating the Anchor path.
    # This is used only for common-state pilot audits; deployment leaves it off.
    ace_plus_fit_only: bool = False
    # A JSON coefficient path learned on an independent pilot. When supplied,
    # ACE+ evaluates the usual component fields but skips all online fitting.
    ace_plus_controller_schedule_path: str | None = None
    # Optional frozen schedules evaluated counterfactually on the same
    # deployment particles. They never alter propagation or particle weights;
    # they provide a held-out, same-state test of transport risk.
    ace_plus_shadow_schedule_paths: list[str] = field(default_factory=list)
    # Opt-in validation of velocitytrick against a same-state Hutchinson
    # reference. Disabled for normal benchmarks because it restores the
    # expensive backward pass solely for measurement.
    ace_plus_compare_divergence: bool = False
    ace_plus_divergence_relative_epsilon: float = 1e-8
    ace_plus_divergence_diagnostics_seed: int = 1729
    # Proposal-Only target-geometry diagnostics. This cumulative weight state
    # reuses the canonical ACE+ FK increment but never affects propagation,
    # controller fitting, resampling, or the ordinary Proposal-Only weights.
    ace_plus_track_shadow_feynman_kac_weights: bool = False
    # Archive exact midpoint-node construction state for the horizon-aware
    # scaffold protocol. The experiment uses 16 nodes and 512 steps so every
    # normalized midpoint lies exactly on the native integration grid.
    ace_plus_archive_horizon_nodes: bool = False
    ace_plus_horizon_num_nodes: int = 16
    # Optional task-aligned terminal-objective pilot controls.  The fixed HA
    # delta contains 12 existing basis coefficients crossed with four equal
    # SDE-time blocks.  It is added after either a frozen schedule lookup or a
    # live Online-VCG solve; it never changes the fitted VCG coefficients.
    ace_plus_fixed_ha_delta_path: str | None = None
    # Record the exact Gaussian transition likelihood score for the same
    # 12-by-4 parameterization.  This is independent of FK residuals/weights.
    ace_plus_capture_gaussian_scores: bool = False
    # Lower-variance VCG-relative terminal-objective pilot.  Four coefficients
    # multiplicatively scale the complete VCG-12 correction in four equal SDE
    # time blocks.  This can be applied to either a frozen schedule or the live
    # Online-VCG coefficient at that step.
    ace_plus_fixed_ha_relative_beta_path: str | None = None
    # Capture the exact four-dimensional Gaussian transition score for the
    # VCG-relative parameterization above.  This is distinct from the free
    # 12-by-4 additive-score capture.
    ace_plus_capture_gaussian_relative_scores: bool = False
    # On-policy terminal-objective calibration. Eight values cross the four
    # relative-density expert families with two equal SDE-time blocks. At
    # each live Online-VCG solve all three gated coefficients for expert e are
    # multiplied by 1 + beta[e, block]. A zero vector is exactly Online VCG.
    ace_plus_fixed_ha_expert_time_beta_path: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.use_logq:
            raise ValueError("ACE+ requires tracked log q values (use_logq=True).")
        if not self.ace_plus_basis.strip():
            raise ValueError("ace_plus_basis cannot be empty.")
        if not math.isfinite(float(self.ace_plus_ridge)) or self.ace_plus_ridge < 0:
            raise ValueError("ace_plus_ridge must be finite and non-negative.")
        if self.ace_plus_max_rank is not None and self.ace_plus_max_rank <= 0:
            raise ValueError("ace_plus_max_rank must be positive or null.")
        if (
            not math.isfinite(float(self.ace_plus_penalty_scale))
            or self.ace_plus_penalty_scale < 0
        ):
            raise ValueError("ace_plus_penalty_scale must be finite and non-negative.")
        if self.ace_plus_lambda_clip is not None and (
            not math.isfinite(float(self.ace_plus_lambda_clip)) or self.ace_plus_lambda_clip <= 0
        ):
            raise ValueError("ace_plus_lambda_clip must be null or a positive finite value.")
        if self.ace_plus_num_hutchinson <= 0:
            raise ValueError("ace_plus_num_hutchinson must be positive.")
        if self.ace_plus_divergence_interval <= 0:
            raise ValueError("ace_plus_divergence_interval must be positive.")
        if self.ace_plus_divergence_interval > 1 and self.divergence_method.lower() != "hutchinson":
            raise ValueError("ace_plus_divergence_interval > 1 is only supported with Hutchinson divergence.")
        if not math.isfinite(float(self.ace_plus_divergence_relative_epsilon)) or (
            self.ace_plus_divergence_relative_epsilon <= 0
        ):
            raise ValueError("ace_plus_divergence_relative_epsilon must be positive and finite.")
        if self.ace_plus_divergence_diagnostics_seed < 0:
            raise ValueError("ace_plus_divergence_diagnostics_seed must be non-negative.")
        if self.ace_plus_horizon_num_nodes <= 0:
            raise ValueError("ace_plus_horizon_num_nodes must be positive.")
        if self.ace_plus_archive_horizon_nodes and not self.ace_plus_track_shadow_feynman_kac_weights:
            raise ValueError(
                "Horizon-node archives require cumulative shadow Feynman--Kac weights."
            )
        if self.ace_plus_archive_horizon_nodes and self.apply_feynman_kac_correction:
            raise ValueError(
                "The Proposal-Only horizon archive must not apply FK correction or resampling."
            )
        if self.ace_plus_archive_horizon_nodes and self.divergence_method.lower() != "hutchinson":
            raise ValueError(
                "Resumable horizon archives currently require fresh Hutchinson divergences."
            )
        if self.ace_plus_archive_horizon_nodes and self.ace_plus_divergence_interval != 1:
            raise ValueError(
                "Resumable horizon archives require ace_plus_divergence_interval=1."
            )
        if self.ace_plus_archive_horizon_nodes and (
            self.num_sampling_steps % (2 * self.ace_plus_horizon_num_nodes) != 0
        ):
            raise ValueError(
                "num_sampling_steps must be divisible by twice the horizon-node count "
                "so normalized midpoint nodes lie exactly on the native grid."
            )
        if self.ace_plus_controller_schedule_path is not None and not (
            self.ace_plus_controller_schedule_path.strip()
        ):
            raise ValueError("ace_plus_controller_schedule_path must be null or a non-empty path.")
        if self.ace_plus_controller_schedule_path is not None and self.risk_controller.lower() != "none":
            raise ValueError(
                "A frozen ace_plus_controller_schedule_path requires risk_controller='none'; "
                "the schedule already records the pilot controller."
            )
        if self.ace_plus_fit_only and self.ace_plus_controller_schedule_path is not None:
            raise ValueError(
                "ace_plus_fit_only cannot be combined with a frozen controller "
                "schedule."
            )
        if any(not isinstance(path, str) or not path.strip() for path in self.ace_plus_shadow_schedule_paths):
            raise ValueError("ace_plus_shadow_schedule_paths must contain only non-empty paths.")
        if self.ace_plus_compare_divergence and self.divergence_method.lower() != "velocitytrick":
            raise ValueError("ace_plus_compare_divergence requires divergence_method='velocitytrick'.")


@dataclass
class ACEliteSamplerConfig(_BaseSamplerConfig):
    name: str = "ACEliteSampler"
    do_resample: bool = False
    use_logq: bool = True
