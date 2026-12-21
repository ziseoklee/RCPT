import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
from typing import Tuple


class DiffusionSchedule(ABC):
    """Abstract base class for diffusion schedules."""

    @abstractmethod
    def sample_noises(self, key: jax.Array, batch_size: int) -> jax.Array:
        """Sample random times for training."""
        pass

    @abstractmethod
    def get_time_steps(self, num_steps: int) -> jax.Array:
        """Get discretized time steps for sampling."""
        pass

    @abstractmethod
    def forward_process(self, key: jax.Array, x0: jax.Array, sigma: jax.Array) -> jax.Array:
        """Apply forward diffusion process: x_0 -> x_t."""
        pass

    @abstractmethod
    def get_noise_variance(self, t: jax.Array) -> jax.Array:
        """Get noise variance at time t."""
        pass

    @abstractmethod
    def get_loss_weight(self, sigma: jax.Array) -> jax.Array:
        """Get loss weighting for training."""
        pass


    @abstractmethod
    def get_c_skip(self, sigma: jax.Array) -> jax.Array:
        """Get c_skip coefficient for EDM parameterization."""
        pass

    @abstractmethod
    def get_c_out(self, sigma: jax.Array) -> jax.Array:
        """Get c_out coefficient for EDM parameterization."""
        pass

    @abstractmethod
    def get_c_in(self, sigma: jax.Array) -> jax.Array:
        """Get c_in coefficient for EDM parameterization."""
        pass

    @abstractmethod
    def get_c_noise(self, sigma: jax.Array) -> jax.Array:
        """Get c_noise coefficient for EDM parameterization."""
        pass

    @abstractmethod
    def get_sample_noise_pdf(self, t: jax.Array) -> jax.Array:
        """Get the probability density function of the noise sampling distribution."""
        pass

    @abstractmethod
    def t_to_sigma(self, t: jax.Array) -> jax.Array:
        """Convert time t to noise level sigma."""
        pass

    @abstractmethod
    def sigma_to_t(self, sigma: jax.Array) -> jax.Array:
        """Convert noise level sigma to time t."""
        pass

    @abstractmethod
    def s(self, t: jax.Array) -> jax.Array:
        """scaling factor s(t)"""
        pass

    @abstractmethod
    def f(self, t: jax.Array) -> jax.Array:
        """f(t) = s'(t)/s(t)"""
        pass

    @abstractmethod
    def g_sq(self, t: jax.Array) -> jax.Array:
        """g^2(t) = 2 s(t)^2 sigma'(t) sigma(t)"""
        pass

    def _sample_zero_com_noise(self, key: jax.Array, shape: Tuple) -> jax.Array:
        """Sample noise with zero center of mass."""
        assert len(shape) == 3, "Zero COM noise requires shape (batch, n_particles, dim)"
        noise = jax.random.normal(key, shape)
        com = jnp.mean(noise, axis=1, keepdims=True)
        return noise - com


class EDMVPSchedule(DiffusionSchedule):
    """
    EDM VP (Variance Preserving) schedule implementation.
    """

    def __init__(self,
                 beta_d: float = 19.9,
                 beta_min: float = 0.1,
                 eps_s: float = 1e-3,
                 eps_t: float = 1e-5,
                 M: float = 1000.0,
                 N: int = 1000):

        super().__init__()
        self.schedule_type = 'vp'
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.eps_s = eps_s
        self.eps_t = eps_t
        self.M = M
        self.N = N

    def _integral_beta(self, t: jax.Array) -> jax.Array:
        """Compute integral of β from 0 to t."""
        return 0.5 * self.beta_d * t**2 + self.beta_min * t

    def t_to_sigma(self, t: jax.Array) -> jax.Array:
        """sigma(t) = sqrt(e^(0.5 * β_d * t^2 + β_min * t) - 1)"""
        integral = self._integral_beta(t)
        return jnp.sqrt(jnp.expm1(integral))

    def sigma_to_t(self, sigma: jax.Array) -> jax.Array:
        """Convert noise level σ to time t (approximate inverse)."""


        a = 0.5 * self.beta_d
        b = self.beta_min
        c = -jnp.log(sigma**2 + 1.0)

        discriminant = b**2 - 4 * a * c
        t = (-b + jnp.sqrt(discriminant)) / (2 * a)
        return t

    def s(self, t: jax.Array) -> jax.Array:
        """s(t) = 1 / sqrt(e^(0.5 * β_d * t^2 + β_min * t))"""
        integral = self._integral_beta(t)
        return 1.0 / jnp.sqrt(jnp.exp(integral))

    def f(self, t: jax.Array) -> jax.Array:
        """f(t) = s'(t)/s(t)"""
        return - 0.5 * (self.beta_d * t + self.beta_min)

    def g_sq(self, t: jax.Array) -> jax.Array:
        """g^2(t) = 2 s(t)^2 sigma'(t) sigma(t) = beta_d * t + beta_min"""
        return self.beta_d * t + self.beta_min

    def sample_noises(self, key: jax.Array, batch_size: int) -> jax.Array:
        """Sample sigma from uniform distribution for training."""

        t = jax.random.uniform(key, (batch_size,), minval=self.eps_t, maxval=1.0)
        return self.t_to_sigma(t)

    def get_time_steps(self, num_steps: int) -> jax.Array:
        """Get discretized time steps for sampling."""

        indices = jnp.arange(num_steps)
        t = 1.0 + indices / (num_steps - 1) * (self.eps_s - 1.0)
        return t

    def get_time_steps_inverse(self, t) -> jax.Array:


        return (t - 1.0) / (self.eps_s - 1.0)

    def get_time_steps_inverse_grad(self, t) -> jax.Array:

        return 1.0 / (self.eps_s - 1.0)

    def forward_process(self, key: jax.Array, x0: jax.Array, sigma: jax.Array, enforce_zero_com: bool = False) -> jax.Array:
        """Forward process: x_t = s(t) * (x_0 + σ(t) * ε)"""
        t = self.sigma_to_t(sigma)
        s = self.s(t)


        while sigma.ndim < x0.ndim:
            sigma = sigma[..., None]
            s = s[..., None]

        if enforce_zero_com and x0.ndim == 3:
            noise = self._sample_zero_com_noise(key, x0.shape)
        else:
            noise = jax.random.normal(key, x0.shape)

        return s * (x0 + sigma * noise)

    def get_noise_variance(self, t: jax.Array) -> jax.Array:
        """Get noise variance at time t."""
        return self.t_to_sigma(t)**2

    def get_loss_weight(self, sigma: jax.Array) -> jax.Array:
        """VP loss weighting: λ(σ) = 1/σ²"""
        return 1.0 / (sigma**2 + 1e-8)

    def get_c_skip(self, sigma: jax.Array) -> jax.Array:
        """VP coefficient: c_skip = 1"""
        return jnp.ones_like(sigma)

    def get_c_out(self, sigma: jax.Array) -> jax.Array:
        """VP coefficient: c_out = -σ"""
        return -sigma

    def get_c_in(self, sigma: jax.Array) -> jax.Array:
        """VP coefficient: c_in = 1/sqrt(1+σ²)"""
        return 1.0 / jnp.sqrt(1.0 + sigma**2)

    def get_c_noise(self, sigma: jax.Array) -> jax.Array:
        """VP coefficient: c_noise = (M-1) * σ^(-1)(σ)"""
        return (self.M - 1.0) * self.sigma_to_t(sigma)

    def get_sample_noise_pdf(self, t: jax.Array) -> jax.Array:
        """
        Compute the PDF of the sampling distribution for t.
        In the VP schedule, t is sampled from Uniform(eps_t, 1).
        """
        p_t = 1.0 / (1.0 - self.eps_t)
        is_in_range = (t >= self.eps_t) & (t <= 1.0)
        return jnp.where(is_in_range, p_t, 0.0)

    def __repr__(self):
        return f"EDMVPSchedule(beta_d={self.beta_d}, beta_min={self.beta_min}, eps_s={self.eps_s}, eps_t={self.eps_t}, M={self.M}, N={self.N})"


class EDMVESchedule(DiffusionSchedule):
    """
    EDM VE (Variance Exploding) schedule implementation.

    VE formulation: dx = sqrt(d[σ²(t)]/dt) dw
    """

    def __init__(self,
                 sigma_min: float = 0.02,
                 sigma_max: float = 100.0):
        super().__init__()
        self.schedule_type = 've'
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def sample_noises(self, key: jax.Array, batch_size: int) -> jax.Array:
        """Sample times according to VE training distribution."""

        ln_sigma = jax.random.uniform(
            key, (batch_size,),
            minval=jnp.log(self.sigma_min),
            maxval=jnp.log(self.sigma_max)
        )
        return jnp.exp(ln_sigma)

    def get_sample_noise_pdf(self, t: jax.Array) -> jax.Array:
        """
        Compute the PDF of the sampling distribution for t.
        ln(sigma) ~ U(ln(sigma_min), ln(sigma_max)), and t = sigma^2.
        This means 0.5 * ln(t) ~ U(ln(sigma_min), ln(sigma_max)).
        Let y = ln(t), then dy/dt = 1/t.
        p(y) = 1 / (2 * (ln(sigma_max) - ln(sigma_min))) for y in [2*ln(sigma_min), 2*ln(sigma_max)]
        p(t) = p(y(t)) * |dy/dt| = p(y(t)) / t.
        """
        pdf = 1.0 / (t * 2 * (jnp.log(self.sigma_max) - jnp.log(self.sigma_min)))


        is_in_range = (t >= self.sigma_min**2) & (t <= self.sigma_max**2)
        return jnp.where(is_in_range, pdf, 0.0)

    def get_time_steps(self, num_steps: int) -> jax.Array:
        """VE time steps according to table formula."""

        indices = jnp.arange(num_steps)
        ratio = (self.sigma_min**2 / self.sigma_max**2)
        return self.sigma_max**2 * (ratio ** (indices / (num_steps - 1)))

    def get_time_steps_inverse(self, t) -> jax.Array:


        ratio = (self.sigma_min**2 / self.sigma_max**2)
        return jnp.log(t / self.sigma_max**2) / jnp.log(ratio)

    def get_time_steps_inverse_grad(self, t) -> jax.Array:

        ratio = (self.sigma_min**2 / self.sigma_max**2)
        return 1.0 / (jnp.log(ratio) * t)

    def forward_process(self, key: jax.Array, x0: jax.Array, sigma: jax.Array, enforce_zero_com: bool = False) -> jax.Array:
        """VE forward process: x_t = x_0 + sqrt(t) * ε"""
        while sigma.ndim < x0.ndim:
            sigma = sigma[..., None]

        if enforce_zero_com and x0.ndim == 3:
            noise = self._sample_zero_com_noise(key, x0.shape)
        else:
            noise = jax.random.normal(key, x0.shape)

        return x0 + sigma * noise

    def get_noise_variance(self, t: jax.Array) -> jax.Array:
        """VE noise variance: t"""
        return t

    def get_loss_weight(self, sigma: jax.Array) -> jax.Array:
        """VE loss weighting."""
        return 1.0 / sigma**2

    def get_c_skip(self, sigma: jax.Array) -> jax.Array:
        """VE coefficient: c_skip = 1"""
        return jnp.ones_like(sigma)

    def get_c_out(self, sigma: jax.Array) -> jax.Array:
        """VE coefficient: c_out = σ"""
        return sigma

    def get_c_in(self, sigma: jax.Array) -> jax.Array:
        """VE coefficient: c_in = 1"""
        return jnp.ones_like(sigma)

    def get_c_noise(self, sigma: jax.Array) -> jax.Array:
        """VE coefficient: c_noise = ln(σ/2)"""
        return jnp.log(sigma / 2.0 + 1e-8)

    def t_to_sigma(self, t: jax.Array) -> jax.Array:
        """For VE, t is σ²."""
        return jnp.sqrt(t)

    def sigma_to_t(self, sigma: jax.Array) -> jax.Array:
        """For VE, t is σ²."""
        return sigma**2

    def s(self, t: jax.Array) -> jax.Array:
        """s(t) = 1"""
        return jnp.ones_like(t)

    def f(self, t: jax.Array) -> jax.Array:
        """f(t) = 0"""
        return jnp.zeros_like(t)

    def g_sq(self, t: jax.Array) -> jax.Array:
        """g^2(t) = 1"""
        return jnp.ones_like(t)

    def __repr__(self):
        return f"EDMVESchedule(sigma_min={self.sigma_min}, sigma_max={self.sigma_max})"


class EDMSchedule(DiffusionSchedule):
    """
    EDM schedule with flexible parameterization.

    This implements the general EDM framework with configurable parameters.
    """

    def __init__(self,
                 sigma_min: float = 0.002,
                 sigma_max: float = 80.0,
                 sigma_data: float = 0.5,
                 rho: float = 7.0,
                 P_mean: float = -1.2,
                 P_std: float = 1.2):
        super().__init__()
        self.schedule_type = 'edm'
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho
        self.P_mean = P_mean
        self.P_std = P_std

    def sample_noises(self, key: jax.Array, batch_size: int) -> jax.Array:
        """Sample noise levels for training."""
        ln_sigma = jax.random.normal(key, (batch_size,)) * self.P_std + self.P_mean
        return jnp.exp(ln_sigma)

    def get_sample_noise_pdf(self, t: jax.Array) -> jax.Array:
        """
        Compute the PDF of the noise sampling distribution.
        ln(sigma) is sampled from Normal(P_mean, P_std^2), and t = sigma,
        which means t follows a log-normal distribution.
        """


        mu = self.P_mean
        sigma = self.P_std
        return (1.0 / (t * sigma * jnp.sqrt(2 * jnp.pi))) * jnp.exp(-((jnp.log(t) - mu)**2) / (2 * sigma**2))

    def get_time_steps(self, num_steps: int) -> jax.Array:
        """Power-law time spacing."""

        step_indices = jnp.arange(num_steps)
        return (self.sigma_max**(1/self.rho) + step_indices/(num_steps-1) *
                (self.sigma_min**(1/self.rho) - self.sigma_max**(1/self.rho)))**self.rho

    def get_time_steps_inverse(self, t) -> jax.Array:


        return (t - self.sigma_max) / (self.sigma_min - self.sigma_max)

    def get_time_steps_inverse_grad(self, t) -> jax.Array:


        return 1.0 / (self.sigma_min - self.sigma_max)

    def forward_process(self, key: jax.Array, x0: jax.Array, sigma: jax.Array, enforce_zero_com: bool = False) -> jax.Array:
        while sigma.ndim < x0.ndim:
            sigma = sigma[..., None]
        if enforce_zero_com and x0.ndim == 3:
            noise = self._sample_zero_com_noise(key, x0.shape)
        else:
            noise = jax.random.normal(key, x0.shape)
        return x0 + sigma * noise

    def get_noise_variance(self, t: jax.Array) -> jax.Array:
        return t**2

    def get_loss_weight(self, sigma: jax.Array) -> jax.Array:
        return (self.sigma_data**2 + sigma**2) / (sigma * self.sigma_data)**2

    def get_c_skip(self, sigma: jax.Array) -> jax.Array:
        return self.sigma_data**2 / (sigma**2 + self.sigma_data**2)

    def get_c_out(self, sigma: jax.Array) -> jax.Array:
        return sigma * self.sigma_data / jnp.sqrt(sigma**2 + self.sigma_data**2)

    def get_c_in(self, sigma: jax.Array) -> jax.Array:
        return 1.0 / jnp.sqrt(sigma**2 + self.sigma_data**2)

    def get_c_noise(self, sigma: jax.Array) -> jax.Array:
        return jnp.log(sigma + 1e-8) / 4.0

    def t_to_sigma(self, t: jax.Array) -> jax.Array:
        return t

    def sigma_to_t(self, sigma: jax.Array) -> jax.Array:
        return sigma

    def s(self, t: jax.Array) -> jax.Array:
        return jnp.ones_like(t)

    def f(self, t: jax.Array) -> jax.Array:
        """f(t) = 0"""
        return jnp.zeros_like(t)

    def g_sq(self, t: jax.Array) -> jax.Array:
        """g^2(t) = 2 * t"""
        return 2.0 * t

    def __repr__(self):
        return f"EDMSchedule(sigma_min={self.sigma_min}, sigma_max={self.sigma_max}, sigma_data={self.sigma_data}, rho={self.rho}, P_mean={self.P_mean}, P_std={self.P_std})"


def create_schedule_from_config(simulation_config) -> DiffusionSchedule:
    """Factory function to create diffusion schedules."""
    schedule_type = simulation_config.schedule_type

    if schedule_type == 'vp':
        return EDMVPSchedule(
            beta_d=simulation_config.beta_d,
            beta_min=simulation_config.beta_min,
            eps_s=simulation_config.eps_s,
            eps_t=simulation_config.eps_t,
            M=simulation_config.M,
            N=simulation_config.N,
        )
    elif schedule_type == 've':
        return EDMVESchedule(
            sigma_min=simulation_config.sigma_min,
            sigma_max=simulation_config.sigma_max,
        )
    elif schedule_type == 'edm':
        return EDMSchedule(
            sigma_min=simulation_config.sigma_min,
            sigma_max=simulation_config.sigma_max,
            sigma_data=simulation_config.sigma_data,
            rho=simulation_config.rho,
            P_mean=simulation_config.P_mean,
            P_std=simulation_config.P_std,
        )
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}. Available: 'vp', 've', 'edm'")

def get_schedule(schedule_type: str, **kwargs) -> DiffusionSchedule:
    if schedule_type == 'vp':
        return EDMVPSchedule(**kwargs)
    elif schedule_type == 've':
        return EDMVESchedule(**kwargs)
    elif schedule_type == 'edm':
        return EDMSchedule(**kwargs)
