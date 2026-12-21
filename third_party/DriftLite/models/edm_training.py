"""
EDM (Elucidating the Design Space of Diffusion Models) training utilities.

This module provides functions for training denoising networks according to the 
EDM framework and converting between denoisers and score functions.
"""

import jax
import jax.numpy as jnp
import optax
from typing import Optional
from schedules import DiffusionSchedule
from functools import partial


class EDMNetworkWrapper:
    """
    Wrapper to handle EDM model training and inference.
    
    This class encapsulates the network, parameters, and schedule, providing
    methods for loss computation, training step creation, and data generation.
    """

    def __init__(self, 
                 network, 
                 schedule: DiffusionSchedule, 
                 network_type: str = 'simple',
                 enforce_zero_com: bool = False):
        self.network = network
        self.schedule = schedule
        self.network_type = network_type
        self.enforce_zero_com = enforce_zero_com

    def __call__(self, params, t: jax.Array, x: jax.Array) -> jax.Array:
        """
        Convert denoiser to score function interface: (t, x) -> score
        """
        sigma = self.schedule.t_to_sigma(t)
        denoiser_output = self.apply_denoiser(params, sigma, x)
        return denoiser_to_score(denoiser_output, x, sigma)

    def apply_denoiser(self, params, sigma: jax.Array, x: jax.Array, training: bool = False, rng_key: Optional[jax.Array] = None) -> jax.Array:
        """
        Apply network as denoiser: (σ, x) -> D(x; σ)
        
        This method combines input preparation, network application, and output
        parameterization from the EDM framework.
        """
        c_in = self.schedule.get_c_in(sigma)
        c_noise = self.schedule.get_c_noise(sigma)
        c_skip = self.schedule.get_c_skip(sigma)
        c_out = self.schedule.get_c_out(sigma)

        c_in_w, c_skip_w, c_out_w = c_in, c_skip, c_out
        while c_in_w.ndim < x.ndim:
            c_in_w = c_in_w[..., None]
            c_skip_w = c_skip_w[..., None]
            c_out_w = c_out_w[..., None]

        x_scaled = c_in_w * x

        if self.network_type in ['resnet']:
            if training:
                rng_key = jax.random.PRNGKey(0) if rng_key is None else rng_key
                network_output = self.network.apply(params, c_noise.squeeze(), x_scaled, training=True, rngs={'dropout': rng_key})
            else:
                network_output = self.network.apply(params, c_noise.squeeze(), x_scaled, training=False)
        else:
            network_output = self.network.apply(params, c_noise, x_scaled)

        x_out = c_skip_w * x + c_out_w * network_output
        if self.enforce_zero_com:
            x_out = x_out - jnp.mean(x_out, axis=0, keepdims=True)
        return x_out

    def loss(self, params, batch_sigma, batch_x_noisy, batch_x_clean, rng_key: Optional[jax.Array] = None) -> jax.Array:
        """
        Compute EDM denoising loss for a batch.
        """
        c_in = self.schedule.get_c_in(batch_sigma)
        c_noise = self.schedule.get_c_noise(batch_sigma)
        c_skip = self.schedule.get_c_skip(batch_sigma)
        c_out = self.schedule.get_c_out(batch_sigma)

        c_in_w, c_skip_w, c_out_w = c_in, c_skip, c_out
        while c_in_w.ndim < batch_x_noisy.ndim:
            c_in_w = c_in_w[..., None]
            c_skip_w = c_skip_w[..., None]
            c_out_w = c_out_w[..., None]

        if self.network_type in ['resnet'] and rng_key is not None:
            batch_size = batch_sigma.shape[0]
            sample_hashes = jax.vmap(lambda x: jnp.sum(x * jnp.arange(1, x.size + 1)))(
                (c_in_w * batch_x_noisy).reshape(batch_size, -1)
            )

            sample_seeds = (sample_hashes % (2**31 - 1)).astype(jnp.uint32)
            dropout_keys = jax.vmap(lambda seed: jax.random.fold_in(rng_key, seed))(sample_seeds)

            eff_outputs = jax.vmap(
                lambda p, s, x, key: self.network.apply(p, s, x, training=True, rngs={'dropout': key}),
                in_axes=(None, 0, 0, 0)
            )(params, c_noise, c_in_w * batch_x_noisy, dropout_keys)
        else:
            eff_outputs = jax.vmap(
                lambda p, s, x: self.network.apply(p, s, x),
                in_axes=(None, 0, 0)
            )(params, c_noise, c_in_w * batch_x_noisy)

        eff_targets = (batch_x_clean - c_skip_w * batch_x_noisy) / c_out_w

        diff = eff_outputs - eff_targets
        mse_loss = jnp.sum(diff**2, axis=tuple(range(1, diff.ndim)))

        loss_weights = self.schedule.get_loss_weight(batch_sigma)
        loss_weights = loss_weights * c_out**2
        loss = jnp.mean(mse_loss * loss_weights)

        return loss

    def create_train_step(self, optimizer):
        """
        Create a compiled training step function for EDM.
        """
        if self.network_type in ['resnet']:
            @jax.jit
            def train_step(params, opt_state, batch_sigma, batch_x_noisy, batch_x_clean, rng_key):
                loss_val, grads = jax.value_and_grad(self.loss)(
                    params, batch_sigma, batch_x_noisy, batch_x_clean, rng_key
                )
                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return params, opt_state, loss_val
        else:
            @jax.jit
            def train_step(params, opt_state, batch_sigma, batch_x_noisy, batch_x_clean, rng_key):
                loss_val, grads = jax.value_and_grad(self.loss)(
                    params, batch_sigma, batch_x_noisy, batch_x_clean, None
                )
                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return params, opt_state, loss_val
        return train_step

    def generate_training_batch(self, key, example, batch_size, verbose: bool = False, **kwargs):
        """
        Generate training batch for EDM framework.
        """
        key1, key2, key3 = jax.random.split(key, 3)

        seed_int = int(jax.random.randint(key1, (), 0, 2**31 - 1))
        batch_x_clean = example.sample_p0(batch_size, seed=seed_int, verbose=verbose, **kwargs)
        if self.enforce_zero_com:
            batch_x_clean = batch_x_clean - jnp.mean(batch_x_clean, axis=1, keepdims=True)

        batch_sigma = self.schedule.sample_noises(key2, batch_size)

        while batch_sigma.ndim < batch_x_clean.ndim:
            batch_sigma = batch_sigma[..., None]

        noise = jax.random.normal(key3, batch_x_clean.shape)
        if self.enforce_zero_com:
            noise = noise - jnp.mean(noise, axis=1, keepdims=True)

        batch_x_noisy = batch_x_clean + batch_sigma * noise

        return batch_sigma.squeeze(), batch_x_noisy, batch_x_clean

    def get_edm_score(self, params):
        """
        Get EDM score function for a batch.
        """
        return partial(self.__call__, params)

    def get_edm_denoiser(self, params):
        """
        Get EDM denoiser function for a batch.
        """
        return partial(self.apply_denoiser, params)


def denoiser_to_score(
    denoiser_output: jax.Array, x_noisy: jax.Array, sigma: jax.Array
) -> jax.Array:
    """
    Convert denoiser output D(x; σ) to score function ∇ log p(x; σ).

    Relation: ∇ log p(x; σ) = (D(x; σ) - x) / σ²
    """
    while sigma.ndim < x_noisy.ndim:
        sigma = sigma[..., None]
    return (denoiser_output - x_noisy) / (sigma**2 + 1e-8)


def score_to_denoiser(
    score: jax.Array, x_noisy: jax.Array, sigma: jax.Array
) -> jax.Array:
    """
    Convert score function to denoiser output.

    Relation: D(x; σ) = x + σ² * ∇ log p(x; σ)
    """
    while sigma.ndim < x_noisy.ndim:
        sigma = sigma[..., None]
    return x_noisy + sigma**2 * score
