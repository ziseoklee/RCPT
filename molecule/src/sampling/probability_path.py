import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol

import torch
from jaxtyping import Bool, Float

logger = logging.getLogger(__name__)


ScoreFunctionType = Callable[
    [Float[torch.Tensor, "B 1"], Float[torch.Tensor, "B data"]],
    Float[torch.Tensor, "B data"],
]
ExponentFunctionType = Callable[[Float[torch.Tensor, "B 1"]], Float[torch.Tensor, "B 1"]]
DataMask = Bool[torch.Tensor, "data"]  # noqa: F821
SCORE_CLAMP_MAGNITUDE = 20.0  # ! IMPORTANT: clamp score function to avoid numerical instability near t=0 or t=1
CacheKeyType = tuple[int, int, int, int, tuple[int, ...], tuple[int, ...], torch.device, torch.device]


class SDEScheduler(Protocol):
    def drift_coeff(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]: ...

    def diffusion_coeff(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B 1"]: ...


class ProbabilityPathABC(ABC):
    @abstractmethod
    def drift_coeff(
        self, t: Float[torch.Tensor, "B 1"], x: Float[torch.Tensor, "B data"]
    ) -> Float[torch.Tensor, "B data"]:
        pass

    @abstractmethod
    def v(self, t: Float[torch.Tensor, "B 1"], x: Float[torch.Tensor, "B data"]) -> Float[torch.Tensor, "B data"]:
        pass

    @abstractmethod
    def score(self, t: Float[torch.Tensor, "B 1"], x: Float[torch.Tensor, "B data"]) -> Float[torch.Tensor, "B data"]:
        pass

    @abstractmethod
    def sigma(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B 1"]:
        pass


class ProbabilityPath(ProbabilityPathABC):
    """
    Unlike conventional path definition, we  assume t = 0 -> t = 1 for both forward and reverse processes, and the scheduler is defined on [0, 1].
    """

    def __init__(
        self,
        scheduler: SDEScheduler,
        score_model: ScoreFunctionType,
        reverse: bool = True,
    ):
        self.scheduler = scheduler
        self.score_model = score_model
        self.reverse = reverse

    def drift_coeff(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Drift coefficient of SDE"""
        if not self.reverse:
            return self.scheduler.drift_coeff(t, x)
        else:
            f = self.scheduler.drift_coeff(1 - t, x)
            return -f + self.sigma(t) ** 2 * self.score(t, x).clamp(-SCORE_CLAMP_MAGNITUDE, SCORE_CLAMP_MAGNITUDE)

    def v(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Velocity of PF-ODE"""
        return self.v_from_score(t, x, self.score(t, x))

    def v_from_score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        score: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Velocity of the PF-ODE using an already evaluated score field."""
        score = score.clamp(-SCORE_CLAMP_MAGNITUDE, SCORE_CLAMP_MAGNITUDE)
        if not self.reverse:
            f = self.scheduler.drift_coeff(t, x)
            return f - 0.5 * self.scheduler.diffusion_coeff(t) ** 2 * score
        else:
            f = self.scheduler.drift_coeff(1 - t, x)
            return -f + 0.5 * self.sigma(t) ** 2 * score

    def velocity_divergence_from_score_divergence(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        score_divergence: Float[torch.Tensor, "B 1"],
        *,
        generator: torch.Generator | None = None,
        n_probe: int = 1,
    ) -> Float[torch.Tensor, "B 1"]:
        """PF-velocity divergence from an already estimated score divergence."""
        scheduler_t = 1 - t if self.reverse else t
        drift_divergence_fn = getattr(self.scheduler, "drift_divergence", None)
        if drift_divergence_fn is not None:
            drift_divergence = drift_divergence_fn(scheduler_t, x)
        else:
            drift_divergence = divergence_hutchinson(
                self.scheduler.drift_coeff,
                scheduler_t,
                x,
                generator=generator,
                n_probe=n_probe,
                jitter=0.0,
            )
        score_coefficient = 0.5 * self.scheduler.diffusion_coeff(scheduler_t).square()
        if self.reverse:
            return -drift_divergence + score_coefficient * score_divergence
        return drift_divergence - score_coefficient * score_divergence

    def score_divergence_from_velocity_divergence(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        velocity_divergence: Float[torch.Tensor, "B 1"],
    ) -> Float[torch.Tensor, "B 1"]:
        """Recover score divergence algebraically from PF-velocity divergence."""
        scheduler_t = 1 - t if self.reverse else t
        drift_divergence_fn = getattr(self.scheduler, "drift_divergence", None)
        if drift_divergence_fn is None:
            raise TypeError("velocitytrick requires a scheduler with analytic drift_divergence.")
        drift_divergence = drift_divergence_fn(scheduler_t, x)
        score_coefficient = 0.5 * self.scheduler.diffusion_coeff(scheduler_t).square()
        score_coefficient = score_coefficient.clamp_min(torch.finfo(x.dtype).eps)
        if self.reverse:
            return (velocity_divergence + drift_divergence) / score_coefficient
        return (drift_divergence - velocity_divergence) / score_coefficient

    def score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Score function of SDE"""
        if not self.reverse:
            return self.score_model(t, x)
        else:
            return self.score_model(1 - t, x)

    def sigma(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B 1"]:
        """Diffusion coefficient of SDE"""
        if not self.reverse:
            return self.scheduler.diffusion_coeff(t)
        else:
            return self.scheduler.diffusion_coeff(1 - t)


class PaddedProbabilityPath(ProbabilityPathABC):
    """
    A wrapper around ProbabilityPath that pads the input and output to a common dimension. This is useful for MoE where different paths may have different dimensions but we want to combine them in a single tensor.

    len(paths) = len(mask_list) = 2 should hold. The first path will be responsible for original data dimensions, and the second path will be responsible for the extra dimensions (e.g., for control or steering). The masks indicate which dimensions each path is responsible for.
    """

    def __init__(self, paths: list["ProbabilityPath"], mask_list: list[DataMask]):
        assert len(paths) == len(mask_list), "Number of paths and masks must be the same"
        assert len(paths) == 2, "Paths must be of length 2 for original and extra dimensions"
        self.paths = paths
        self.mask_list = mask_list
        self.sample_size = mask_list[0].shape[0]
        self.reverse = self.check_reverse()
        self.scheduler = self.paths[0].scheduler

    def check_reverse(self) -> bool:
        for path in self.paths:
            if path.reverse != self.paths[0].reverse:
                raise ValueError("All paths must have the same reverse value")
        return self.paths[0].reverse

    def drift_coeff(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        out = torch.zeros(x.shape[0], self.sample_size, device=x.device)
        for i in range(len(self.paths)):
            out[:, self.mask_list[i]] = self.paths[i].drift_coeff(t, x[:, self.mask_list[i]])
        return out

    def v(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        return self.v_from_score(t, x, self.score(t, x))

    def v_from_score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        score: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Padded PF velocity using scores already evaluated on each mask."""
        out = torch.zeros_like(x)
        for i in range(len(self.paths)):
            mask = self.mask_list[i]
            out[:, mask] = self.paths[i].v_from_score(t, x[:, mask], score[:, mask])

        return out

    def velocity_divergence_from_score_divergence(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        score_divergence: Float[torch.Tensor, "B 1"],
        *,
        generator: torch.Generator | None = None,
        n_probe: int = 1,
    ) -> Float[torch.Tensor, "B 1"]:
        """Reuse total padded score divergence when both subpaths share a scheduler."""
        reference = self.paths[0]
        if all(path.scheduler is reference.scheduler and path.reverse == reference.reverse for path in self.paths):
            return reference.velocity_divergence_from_score_divergence(
                t,
                x,
                score_divergence,
                generator=generator,
                n_probe=n_probe,
            )
        return divergence_hutchinson(self.v, t, x, generator=generator, n_probe=n_probe)

    def score_divergence_from_velocity_divergence(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        velocity_divergence: Float[torch.Tensor, "B 1"],
    ) -> Float[torch.Tensor, "B 1"]:
        """Invert the shared-scheduler PF-velocity divergence identity."""
        reference = self.paths[0]
        if not all(path.scheduler is reference.scheduler and path.reverse == reference.reverse for path in self.paths):
            raise TypeError("velocitytrick requires padded subpaths to share one scheduler and direction.")
        return reference.score_divergence_from_velocity_divergence(t, x, velocity_divergence)

    def score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        out = torch.zeros(x.shape[0], self.sample_size, device=x.device)
        for i in range(len(self.paths)):
            out[:, self.mask_list[i]] = self.paths[i].score(t, x[:, self.mask_list[i]])
        return out

    def sigma(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B 1"]:
        return self.paths[0].sigma(t)


class MoEProbabilityPath(ProbabilityPathABC):
    def __init__(
        self,
        scheduler: SDEScheduler,  # global noise schedule for MoE path, can be different from individual paths' schedulers
        q_list: list["PaddedProbabilityPath"],
        mask_list: list[DataMask],
        exponent_list: list[ExponentFunctionType],
        sample_size: int,
    ):
        super().__init__()
        self.q_list = q_list
        self.mask_list = mask_list
        self.reverse = self.check_reverse()
        self.exponent_list = exponent_list
        self.scheduler = scheduler

        self.sample_size = sample_size
        self._cached_expert_field_evaluations = 0

        # for caching the mixture weights, to avoid recomputing them every time
        self.clear_cache()

    def check_reverse(self) -> bool:
        for path in self.q_list:
            if path.reverse != self.q_list[0].reverse:
                raise ValueError("All paths must have the same reverse value")
        return self.q_list[0].reverse

    def clear_cache(self):
        self._cache_key: CacheKeyType | None = None
        self._cache = {}

    def reset_profile_counters(self) -> None:
        self._cached_expert_field_evaluations = 0

    @property
    def cached_expert_field_evaluations(self) -> int:
        """Number of component score-field evaluations entering the shared cache."""
        return self._cached_expert_field_evaluations

    def _make_cache_key(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> CacheKeyType:
        return (
            id(t),
            id(x),
            t._version,
            x._version,
            tuple(t.shape),
            tuple(x.shape),
            t.device,
            x.device,
        )

    def _ensure_cache_context(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> None:
        cache_key = self._make_cache_key(t, x)
        if self._cache_key != cache_key:
            self._cache_key = cache_key
            self._cache = {}

    def _gamma(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B E 1"]:
        self._ensure_cache_context(t, x)
        if "gamma" not in self._cache:
            self._cache["gamma"] = torch.stack([exponent_fn(t) for exponent_fn in self.exponent_list], dim=1)
        return self._cache["gamma"]

    def _expert_v(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B E data"]:
        self._ensure_expert_fields(t, x)
        return self._cache["expert_v"]

    def _expert_score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B E data"]:
        self._ensure_expert_fields(t, x)
        return self._cache["expert_score"]

    def _ensure_expert_fields(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> None:
        """Cache component scores and derive PF velocities from the same forwards."""
        self._ensure_cache_context(t, x)
        if "expert_score" in self._cache and "expert_v" in self._cache:
            return

        score_subsets = [
            q.score(t, x[:, mask]).clamp(-SCORE_CLAMP_MAGNITUDE, SCORE_CLAMP_MAGNITUDE)
            for q, mask in zip(self.q_list, self.mask_list)
        ]
        self._cached_expert_field_evaluations += len(score_subsets)
        velocity_subsets = [
            q.v_from_score(t, x[:, mask], score_subset)
            for q, mask, score_subset in zip(self.q_list, self.mask_list, score_subsets)
        ]
        self._cache["expert_score"] = torch.stack(
            [pad_tensor(score, self.sample_size, dim=1) for score in score_subsets],
            dim=1,
        )
        self._cache["expert_v"] = torch.stack(
            [pad_tensor(velocity, self.sample_size, dim=1) for velocity in velocity_subsets],
            dim=1,
        )

    def drift_coeff(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Drift coefficient of MoE SDE, calculated as weighted mixture of component-wise velocities and scores."""
        self._ensure_cache_context(t, x)
        if "moe_drift" not in self._cache:
            moe_v = self.v(t, x)
            moe_score = self.score(t, x)
            self._cache["moe_drift"] = moe_v + 0.5 * self.sigma(t) ** 2 * moe_score
        return self._cache["moe_drift"]

    def v(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Velocity of MoE PF-ODE, calculated as weighted mixture of component-wise velocities."""
        self._ensure_cache_context(t, x)
        if "moe_v" not in self._cache:
            self._cache["moe_v"] = (self._gamma(t, x) * self._expert_v(t, x)).sum(dim=1)
        return self._cache["moe_v"]

    def score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        """Score function of MoE SDE, calculated as weighted mixture of component-wise scores."""
        self._ensure_cache_context(t, x)
        if "moe_score" not in self._cache:
            self._cache["moe_score"] = (self._gamma(t, x) * self._expert_score(t, x)).sum(dim=1)
        return self._cache["moe_score"]

    def sigma(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B 1"]:
        """Diffusion coefficient of MoE SDE, calculated as diffusion of global scheduler (not a mixture)."""
        gamma = 2.0  # !FIXME: I have no idea why this is 2.0, but it seems to work well in practice.
        if not self.reverse:
            return gamma * self.scheduler.diffusion_coeff(t)
        else:
            return gamma * self.scheduler.diffusion_coeff(1 - t)

    def get_dlogq(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        generator: torch.Generator | None = None,
        *,
        v_star: Float[torch.Tensor, "B data"] | None = None,
        div_v: Float[torch.Tensor, "B E 1"] | None = None,
        div_s: Float[torch.Tensor, "B E 1"] | None = None,
        n_probe: int = 1,
    ) -> tuple[Float[torch.Tensor, "B E 1"], Float[torch.Tensor, "B E data"]]:
        """
        Calculate the logq correction term for each expert, which is used for logq correction in drift and resampling.
        """
        # line 8's logq correction term
        v: Float[torch.Tensor, "B E data"] = self._expert_v(t, x)
        s: Float[torch.Tensor, "B E data"] = self._expert_score(t, x)

        if div_s is None or div_v is None:
            x_subset_list = [x[:, mask] for mask in self.mask_list]
            if div_s is None:
                div_s = torch.stack(
                    [
                        divergence_hutchinson(q.score, t, x_subset, generator=generator, n_probe=n_probe)
                        for q, x_subset in zip(self.q_list, x_subset_list)
                    ],
                    dim=1,
                )
            if div_v is None:
                div_v = torch.stack(
                    [
                        divergence_hutchinson(q.v, t, x_subset, generator=generator, n_probe=n_probe)
                        for q, x_subset in zip(self.q_list, x_subset_list)
                    ],
                    dim=1,
                )
        sigma = self.sigma(t).unsqueeze(1)  # (B, 1)

        if v_star is None:
            # Preserve the legacy ACE/FKC/NR evaluation path exactly.
            dlogq_tensor_drift_term = (
                -div_v
                + ((self.drift_coeff(t, x).unsqueeze(1) - v) * s).sum(dim=2, keepdim=True)
                + 0.5 * sigma**2 * div_s
            )
        else:
            score_star = self.score(t, x)
            dlogq_tensor_drift_term = (
                -div_v
                + ((v_star.unsqueeze(1) - v) * s).sum(dim=2, keepdim=True)
                + 0.5
                * sigma**2
                * ((score_star.unsqueeze(1) * s).sum(dim=2, keepdim=True) + div_s)
            )
        dlogq_tensor_diffusion_term = sigma * s  # dW related term

        return dlogq_tensor_drift_term, dlogq_tensor_diffusion_term

    def score_divergences_from_velocity_divergences(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        velocity_divergences: Float[torch.Tensor, "B E 1"],
    ) -> Float[torch.Tensor, "B E 1"]:
        """Recover every component score divergence without autograd."""
        if velocity_divergences.shape[:2] != (x.shape[0], len(self.q_list)):
            raise ValueError("Component velocity divergences have an incompatible shape.")
        x_subset_list = [x[:, mask] for mask in self.mask_list]
        return torch.stack(
            [
                q.score_divergence_from_velocity_divergence(t, x_subset, velocity_divergences[:, idx])
                for idx, (q, x_subset) in enumerate(zip(self.q_list, x_subset_list))
            ],
            dim=1,
        )

    def get_ace_plus_component_terms(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        generator: torch.Generator | None = None,
        n_probe: int = 1,
        *,
        divergence_method: str = "hutchinson",
        previous_expert_velocity: Float[torch.Tensor, "B E data"] | None = None,
        previous_noise: Float[torch.Tensor, "B data"] | None = None,
        previous_sigma: Float[torch.Tensor, "B 1"] | None = None,
        dt: float | None = None,
        compare_divergence: bool = False,
        diagnostics_generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate all pre-propagation fields needed by one ACE+ step.

        Divergences are estimated only in each expert's active subspace, then
        reused by the WLS features, ACE source term, and tracked log-q update.
        """
        if n_probe <= 0:
            raise ValueError(f"ACE+ Hutchinson probe count must be positive, got {n_probe}.")
        if divergence_method not in {"hutchinson", "velocitytrick"}:
            raise ValueError(
                f"Unsupported divergence method {divergence_method!r}; expected 'hutchinson' or 'velocitytrick'."
            )
        if compare_divergence and divergence_method != "velocitytrick":
            raise ValueError("Divergence comparison requires divergence_method='velocitytrick'.")

        x_subset_list = [x[:, mask] for mask in self.mask_list]
        score_subsets = []
        velocity_subsets = []
        score_divergences = []
        velocity_divergences = []
        for q, x_subset in zip(self.q_list, x_subset_list):

            def clamped_score(
                curr_t: Float[torch.Tensor, "B 1"],
                curr_x: Float[torch.Tensor, "B data"],
            ) -> Float[torch.Tensor, "B data"]:
                return q.score(curr_t, curr_x).clamp(-SCORE_CLAMP_MAGNITUDE, SCORE_CLAMP_MAGNITUDE)

            evaluate_hutchinson = divergence_method == "hutchinson" or compare_divergence
            if evaluate_hutchinson:
                score_subset, score_divergence = field_and_divergence_hutchinson(
                    clamped_score,
                    t,
                    x_subset,
                    generator=diagnostics_generator if compare_divergence else generator,
                    n_probe=n_probe,
                )
            else:
                with torch.no_grad():
                    score_subset = clamped_score(t, x_subset)
                score_divergence = None
            velocity_subset = q.v_from_score(t, x_subset, score_subset)
            score_subsets.append(score_subset)
            velocity_subsets.append(velocity_subset)
            if evaluate_hutchinson:
                assert score_divergence is not None
                velocity_divergence = q.velocity_divergence_from_score_divergence(
                    t,
                    x_subset,
                    score_divergence,
                    generator=diagnostics_generator if compare_divergence else generator,
                    n_probe=n_probe,
                )
                score_divergences.append(score_divergence)
                velocity_divergences.append(velocity_divergence)

        expert_score = torch.stack(
            [pad_tensor(value, self.sample_size, dim=1) for value in score_subsets],
            dim=1,
        )
        expert_v = torch.stack(
            [pad_tensor(value, self.sample_size, dim=1) for value in velocity_subsets],
            dim=1,
        )
        hutchinson_div_velocity = None
        if divergence_method == "hutchinson":
            div_score = torch.stack(score_divergences, dim=1)
            div_velocity = torch.stack(velocity_divergences, dim=1)
            warm_start = x.new_zeros(())
        else:
            div_velocity, warm_start = estimate_velocity_trick_divergence(
                expert_v,
                previous_expert_velocity=previous_expert_velocity,
                previous_noise=previous_noise,
                previous_sigma=previous_sigma,
                dt=dt,
            )
            div_score = self.score_divergences_from_velocity_divergences(t, x, div_velocity)
            if compare_divergence:
                hutchinson_div_velocity = torch.stack(velocity_divergences, dim=1)
        gamma = self._gamma(t, x)
        score_star = (gamma * expert_score).sum(dim=1)
        anchor_velocity = (gamma * expert_v).sum(dim=1)
        anchor_divergence = (gamma * div_velocity).sum(dim=1)

        self._cache["expert_score"] = expert_score
        self._cache["expert_v"] = expert_v
        self._cache["moe_score"] = score_star
        self._cache["moe_v"] = anchor_velocity

        result = {
            "gamma": gamma,
            "d_gamma": self._exponent_derivatives(t),
            "expert_v": expert_v,
            "expert_score": expert_score,
            "score_star": score_star,
            "anchor_velocity": anchor_velocity,
            "div_velocity": div_velocity,
            "div_score": div_score,
            "anchor_divergence": anchor_divergence,
            "velocity_trick_warm_start": warm_start,
        }
        if hutchinson_div_velocity is not None:
            result["hutchinson_div_velocity"] = hutchinson_div_velocity
        return result

    def _exponent_derivatives(self, t: Float[torch.Tensor, "B 1"]) -> Float[torch.Tensor, "B E 1"]:
        derivatives = []
        for exponent_fn in self.exponent_list:
            jacobian = torch.func.jacfwd(exponent_fn, argnums=0)(t)
            if jacobian.shape != (t.shape[0], 1, t.shape[0], 1):
                raise ValueError(
                    "ACE+ exponent functions must map [batch, 1] to [batch, 1], "
                    f"but their Jacobian has shape {tuple(jacobian.shape)}."
                )
            derivatives.append(jacobian[:, 0, :, 0].diagonal()[:, None].detach())
        return torch.stack(derivatives, dim=1)

    def get_dlog_weight(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
        use_logq: bool,
        logq_tensor: Float[torch.Tensor, "B E 1"] | None,
    ) -> Float[torch.Tensor, "B"]:  # noqa: F821
        """
        Calculate the time derivative of log weight for each expert, which is used for resampling and logq correction.
        """
        gamma: Float[torch.Tensor, "B E 1"] = self._gamma(t, x)
        v: Float[torch.Tensor, "B E data"] = self._expert_v(t, x)
        s: Float[torch.Tensor, "B E data"] = self._expert_score(t, x)
        # dlog_weight except for logq correction
        dlog_weight_base: Float[torch.Tensor, "B 1"] = (
            gamma * ((self.v(t, x).unsqueeze(1) - v) * s).sum(dim=2, keepdim=True)
        ).sum(dim=1)

        # update log weight with logq correction if needed
        if use_logq:
            assert logq_tensor is not None, "logq_tensor must be provided when use_logq is True"
            d_gamma = torch.stack(  # time derivatives of exponents
                [
                    torch.func.jacfwd(exponent_fn, argnums=0)(t).squeeze().diag().unsqueeze(1)  # type: ignore
                    for exponent_fn in self.exponent_list
                ],
                dim=1,
            )
            dlog_weight = dlog_weight_base + (d_gamma * logq_tensor).sum(dim=1)
        else:
            dlog_weight = dlog_weight_base

        return dlog_weight.squeeze(-1)  # (B,)


def pad_tensor(x: Float[torch.Tensor, "B data"], pad_size: int, dim: int) -> Float[torch.Tensor, "B data"]:
    padding_shape = list(x.shape)
    padding_shape[dim] = pad_size - x.shape[dim]
    return torch.cat([x, torch.zeros(padding_shape, device=x.device)], dim=dim)


def divergence_hutchinson(
    score_fn: ScoreFunctionType,
    t: Float[torch.Tensor, "B 1"],
    x: Float[torch.Tensor, "B data"],
    generator: torch.Generator | None = None,
    n_probe: int = 1,
    rademacher: bool = True,
    create_graph: bool = False,  # sampling usually doesn't need higher-order grads
    t_eps: float = 1e-4,
    jitter: float = 1e-6,
    grad_clip: float = 1e6,
) -> Float[torch.Tensor, "B 1"]:
    """
    Safe Hutchinson trace estimator: E_eps[ eps^T (∂ score / ∂x) eps ].

    - clamps t to (t_eps, 1 - t_eps)
    - jitters x -> x + jitter * eps to avoid 1/0 singularities inside score_fn
    - nan_to_num on score and grads
    - clips extreme grads
    - retries once with 10x jitter if backward still fails
    """
    # Ensure t is batch-shaped and safe
    if t.dim() == 0:
        t = t * torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
    else:
        # broadcast to (..., 1) if needed
        if t.shape[-1] != 1:
            t = t.view(-1, 1)
    t = t.clamp(t_eps, 1.0 - t_eps)

    # We need grads w.r.t x
    if not x.requires_grad:
        x = x.clone().detach().requires_grad_(True)

    div = x.new_zeros((x.shape[0], 1))
    for k in range(n_probe):
        if rademacher:
            eps = torch.randint(
                low=0,
                high=2,
                size=x.shape,
                device=x.device,
                generator=generator,
            ).to(dtype=x.dtype)
            eps = eps.mul_(2).sub_(1)
        else:
            eps = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)

        def one_pass(curr_jitter: float):
            with torch.enable_grad():
                xj = x + curr_jitter * eps  # break exact coincidences / zeros
                s = score_fn(t, xj)
                # sanitize forward values (don’t crash on inf/nan)
                s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
                phi = (s * eps).sum(dim=-1)
                (g,) = torch.autograd.grad(
                    phi.sum(),
                    x,
                    retain_graph=(k + 1 < n_probe),
                    create_graph=create_graph,
                    allow_unused=True,
                )
                if g is None:
                    g = torch.zeros_like(x)
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                if grad_clip is not None:
                    g = torch.clamp(g, -grad_clip, grad_clip)
                return (g * eps).sum(dim=-1, keepdim=True)

        try:
            contrib = one_pass(jitter)
        except RuntimeError as e:
            logger.error(f"RuntimeError: {e}")
            # Often "ReciprocalBackward0 returned nan"; try with a bigger jitter once.
            contrib = one_pass(jitter * 10)

        div = div + contrib
    return div / n_probe


def field_and_divergence_hutchinson(
    field_fn: ScoreFunctionType,
    t: Float[torch.Tensor, "B 1"],
    x: Float[torch.Tensor, "B data"],
    generator: torch.Generator | None = None,
    n_probe: int = 1,
    rademacher: bool = True,
    grad_clip: float = 1e6,
) -> tuple[Float[torch.Tensor, "B data"], Float[torch.Tensor, "B 1"]]:
    """Evaluate a field once and reuse its graph for Hutchinson divergence."""
    if n_probe <= 0:
        raise ValueError(f"Hutchinson probe count must be positive, got {n_probe}.")
    if t.dim() == 0:
        t = t * torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
    elif t.shape[-1] != 1:
        t = t.view(-1, 1)

    x_for_grad = x.detach().clone().requires_grad_(True)
    try:
        with torch.enable_grad():
            field = field_fn(t, x_for_grad)
            field = torch.nan_to_num(field, nan=0.0, posinf=0.0, neginf=0.0)
            divergence = x.new_zeros((x.shape[0], 1))
            for probe_idx in range(n_probe):
                if rademacher:
                    eps = torch.randint(
                        0,
                        2,
                        x.shape,
                        device=x.device,
                        generator=generator,
                    ).to(dtype=x.dtype)
                    eps = eps.mul_(2).sub_(1)
                else:
                    eps = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
                projected = (field * eps).sum()
                if projected.requires_grad:
                    (gradient,) = torch.autograd.grad(
                        projected,
                        x_for_grad,
                        retain_graph=probe_idx + 1 < n_probe,
                        create_graph=False,
                        allow_unused=True,
                    )
                else:
                    gradient = None
                if gradient is None:
                    gradient = torch.zeros_like(x_for_grad)
                gradient = torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)
                if grad_clip is not None:
                    gradient = torch.clamp(gradient, -grad_clip, grad_clip)
                divergence = divergence + (gradient * eps).sum(dim=-1, keepdim=True)
        return field.detach(), (divergence / n_probe).detach()
    except RuntimeError as exc:
        logger.warning("Fused field/divergence evaluation failed; using jittered fallback: %s", exc)
        with torch.no_grad():
            field = field_fn(t, x)
            field = torch.nan_to_num(field, nan=0.0, posinf=0.0, neginf=0.0)
        divergence = divergence_hutchinson(
            field_fn,
            t,
            x,
            generator=generator,
            n_probe=n_probe,
            rademacher=rademacher,
            grad_clip=grad_clip,
        )
        return field.detach(), divergence.detach()


def estimate_velocity_trick_divergence(
    expert_velocity: Float[torch.Tensor, "B E data"],
    *,
    previous_expert_velocity: Float[torch.Tensor, "B E data"] | None,
    previous_noise: Float[torch.Tensor, "B data"] | None,
    previous_sigma: Float[torch.Tensor, "B 1"] | None,
    dt: float | None,
) -> tuple[Float[torch.Tensor, "B E 1"], torch.Tensor]:
    """Estimate component-velocity divergence from adjacent forward evaluations.

    The first SDE step has no previous state. It uses a zero velocity-divergence
    warm start so the velocity-trick backend remains entirely backward-free.
    The returned scalar flag is one for this warm-start step and zero otherwise.
    """
    batch_size, num_experts, _ = expert_velocity.shape
    if (
        previous_expert_velocity is None
        or previous_noise is None
        or previous_sigma is None
    ):
        return expert_velocity.new_zeros((batch_size, num_experts, 1)), expert_velocity.new_ones(())
    if dt is None or not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError(f"velocitytrick requires a positive finite dt, got {dt!r}.")
    if previous_expert_velocity.shape != expert_velocity.shape:
        raise ValueError(
            "Previous and current expert velocities must have the same shape: "
            f"{tuple(previous_expert_velocity.shape)} != {tuple(expert_velocity.shape)}."
        )
    if previous_noise.shape != (batch_size, expert_velocity.shape[2]):
        raise ValueError("Previous normalized Brownian noise has an incompatible shape.")
    if previous_sigma.shape != (batch_size, 1):
        raise ValueError("Previous diffusion coefficient must have shape [batch, 1].")

    velocity_difference = expert_velocity - previous_expert_velocity
    numerator = torch.einsum("bd,bed->be", previous_noise, velocity_difference).unsqueeze(-1)
    denominator = previous_sigma.abs().unsqueeze(1) * math.sqrt(float(dt))
    denominator = denominator.clamp_min(torch.finfo(expert_velocity.dtype).eps)
    return numerator / denominator, expert_velocity.new_zeros(())
