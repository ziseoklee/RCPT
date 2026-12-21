import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from functools import partial

from .base import BaseStrategy
from models.resnet_score_network import ResNetScoreNetwork
from models.unet_score_network import UNetScoreNetwork


class NeuralControlGuidanceStrategy(BaseStrategy):
    """
    Neural control guidance (NCG): variance-minimizing control where the control field b(x,t)
    is parameterized by a neural network.
    """

    def __init__(
        self,
        input_dim: int,
        network_type: str = "unet",
        network_config: dict = None,
        learning_rate: float = 1e-3,
        regularization: float = 1e-20,
        seed: int = 42,
    ):
        super().__init__()
        self.name = "neural_control_guidance"
        self.abbrev = "NCG"
        self.display_name = "Neural Control Guidance (NCG)"

        self.input_dim = input_dim


        if network_config is None:
            if network_type == "resnet":
                network_config = {"dim": input_dim}
            elif network_type == "unet":
                network_config = {"dim": input_dim}


        if "dim" not in network_config:
            network_config["dim"] = input_dim

        if network_type == "resnet":

            valid_keys = {
                "features",
                "time_embedding_dim",
                "activation",
                "use_normalization",
                "dropout_rate",
                "dim",
            }
            filtered_config = {k: v for k, v in network_config.items() if k in valid_keys}
            self.network = ResNetScoreNetwork(**filtered_config)
        elif network_type == "unet":

            valid_keys = {
                "encoder_features",
                "decoder_features",
                "time_embedding_dim",
                "activation",
                "use_normalization",
                "dim",
            }
            filtered_config = {k: v for k, v in network_config.items() if k in valid_keys}
            self.network = UNetScoreNetwork(**filtered_config)
        else:
            raise ValueError(f"Unknown network_type: {network_type}")

        self.learning_rate = learning_rate

        self.regularization = regularization


        rng = jax.random.PRNGKey(seed)
        init_x = jnp.zeros((1, input_dim))
        init_t = jnp.zeros((1,))
        params = self.network.init(rng, init_t, init_x, training=True)

        tx = optax.adam(learning_rate)
        self.state = train_state.TrainState.create(apply_fn=self.network.apply, params=params, tx=tx)


        self.loss_history = []
        self.step_counter = 0

        self.training = True

    def _compute_divergence(self, apply_fn, params, t, x, training=True):
        """Compute divergence of the network output w.r.t x (robust to extra spatial dims)."""

        x_flat = jnp.reshape(x, (-1,))

        def func(z):
            out = apply_fn(params, t, z, training=training)
            return jnp.reshape(out, (-1,))

        jac = jax.jacfwd(func)(x_flat)
        return jnp.trace(jac)

    def _loss_fn(self, params, t, particles, log_q_gradient, g_t_vals, weights):
        """
        Weighted variance of:
            L = div(b) + grad(log q) · b + g
        with optional L2 regularization on b.
        """
        batch_size = particles.shape[0]

        def net_apply(x):
            x_vec = jnp.reshape(x, (-1,))
            out = self.state.apply_fn(params, t, x_vec, training=True)
            return jnp.reshape(out, (-1,))

        b_flat = jax.vmap(net_apply)(particles)

        def div_single(x):
            return self._compute_divergence(self.state.apply_fn, params, t, x)

        div_b_vals = jax.vmap(div_single)(particles)

        grad_log_q_flat = jnp.reshape(log_q_gradient, (batch_size, -1))
        dot_terms = jnp.sum(grad_log_q_flat * b_flat, axis=-1)

        g_vals = jnp.reshape(g_t_vals, (batch_size,))
        L_vals = dot_terms + div_b_vals + g_vals

        weights = jnp.reshape(weights, (batch_size,))
        L_mean = jnp.sum(weights * L_vals)
        L_var = jnp.sum(weights * (L_vals - L_mean) ** 2)

        b_norm_sq = jnp.sum(b_flat**2, axis=-1)
        reg_term = self.regularization * jnp.sum(weights * b_norm_sq)

        total_loss = L_var + reg_term

        b_vals = b_flat.reshape(particles.shape)
        return total_loss, (b_vals, div_b_vals, L_vals)

    @partial(jax.jit, static_argnums=(0,))
    def _train_step(self, state, t, particles, log_q_gradient, g_t_vals, weights):
        grad_fn = jax.value_and_grad(self._loss_fn, has_aux=True)
        (loss, aux), grads = grad_fn(state.params, t, particles, log_q_gradient, g_t_vals, weights)
        new_state = state.apply_gradients(grads=grads)
        return new_state, loss, aux

    @partial(jax.jit, static_argnums=(0,))
    def _evaluate(self, state, t, particles):
        def net_apply(x):
            x_vec = jnp.reshape(x, (-1,))
            out = state.apply_fn(state.params, t, x_vec, training=False)
            return jnp.reshape(out, x.shape)

        def get_div(x):
            return self._compute_divergence(state.apply_fn, state.params, t, x, training=False)

        b_vals = jax.vmap(net_apply)(particles)
        div_b_vals = jax.vmap(get_div)(particles)
        return b_vals, div_b_vals

    def compute_control(self, loop_state, previous_theta=None, eval_batch_size: int = None):
        t = loop_state["t"]
        particles = loop_state["particles"]
        weights = loop_state["weights"]
        log_q_gradient = loop_state["log_q_gradient"]
        g_t_vals = loop_state["g_t_vals"]


        if self.training:
            self.state, loss, aux = self._train_step(self.state, t, particles, log_q_gradient, g_t_vals, weights)
            self.loss_history.append(float(loss))

            self.step_counter += 1
            if self.step_counter % 10 == 0:
                print(f"Step {self.step_counter} | t={t:.4f} | Loss: {loss:.4e}", flush=True)

            b_vals, div_b_vals, L_vals = aux

            control_drift = b_vals
            control_potential = L_vals - g_t_vals
            return control_drift, control_potential, self.state.params


        batch_size = particles.shape[0]

        def net_apply(x):
            x_vec = jnp.reshape(x, (-1,))
            out = self.state.apply_fn(self.state.params, t, x_vec, training=False)
            return jnp.reshape(out, (-1,))

        b_flat = jax.vmap(net_apply)(particles)

        def div_single(x):
            return self._compute_divergence(self.state.apply_fn, self.state.params, t, x, training=False)

        div_b_vals = jax.vmap(div_single)(particles)

        grad_log_q_flat = jnp.reshape(log_q_gradient, (batch_size, -1))
        dot_terms = jnp.sum(grad_log_q_flat * b_flat, axis=-1)

        control_drift = b_flat.reshape(particles.shape)
        control_potential = dot_terms + div_b_vals
        return control_drift, control_potential, self.state.params
