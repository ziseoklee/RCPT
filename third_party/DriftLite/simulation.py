import jax
import jax.numpy as jnp
from tqdm.auto import tqdm
from examples.utils import sample_langevin
import time

def _format_seconds(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    else:
        return f"{m:02d}:{s:02d}"

def run_uncontrolled_backward_diffusion(
    example,
    schedule,
    simulation_config,
    random_seed=42,
    verbose=True,
    enforce_zero_com=False,
    progress_mode: str = 'tqdm',
    progress_interval: int = 50,
):
    n_samples = simulation_config.n_samples
    n_steps = simulation_config.n_steps

    time_steps = schedule.get_time_steps(n_steps)

    t0 = time_steps[0]
    init_std = schedule.t_to_sigma(t0) * schedule.s(t0)

    key = jax.random.PRNGKey(random_seed)
    key, subkey = jax.random.split(key)

    if example.example_type in ['lj', 'dw', 'aldp']:
        x = jax.random.normal(
            subkey,
            (n_samples, example.n_particles, example.dim)
        ) * init_std

        if enforce_zero_com:
            x = x - jnp.mean(x, axis=1, keepdims=True)
    else:
        x = jax.random.normal(
            subkey,
            (n_samples, example.dim)
        ) * init_std


    progress_desc = f"Uncontrolled Backward ({schedule.schedule_type})" if verbose else None
    tqdm_bar = None
    if verbose and progress_mode == 'tqdm':
        tqdm_bar = tqdm(range(n_steps), desc=progress_desc, disable=not verbose)
        iterator = tqdm_bar
    else:
        iterator = range(n_steps)

    start_time = time.time()
    for step in iterator:
        t, t_next = time_steps[step], time_steps[step + 1]
        dt = t - t_next

        f_t, g_sq_t = schedule.f(t), schedule.g_sq(t)

        score_vals = jax.vmap(example.score, in_axes=(None, 0))(t, x)

        key, subkey = jax.random.split(key)
        noise = jax.random.normal(subkey, x.shape)
        if enforce_zero_com:
            noise = noise - jnp.mean(noise, axis=1, keepdims=True)

        x += (-f_t * x + g_sq_t * score_vals) * dt
        x += jnp.sqrt(g_sq_t * dt) * noise

        if enforce_zero_com:
            x = x - jnp.mean(x, axis=1, keepdims=True)

        if verbose:
            if tqdm_bar is not None:
                tqdm_bar.set_postfix({'s': f'{t:.3f}'})
            elif progress_mode == 'manual':
                if (step % max(1, progress_interval) == 0) or (step == n_steps - 1):
                    steps_done = step + 1
                    elapsed = time.time() - start_time
                    avg_step = elapsed / steps_done if steps_done else 0.0
                    eta_sec = max(0.0, (n_steps - steps_done) * avg_step)
                    eta_str = _format_seconds(eta_sec)
                    print(f"[Uncontrolled] step {steps_done}/{n_steps} s={float(t):.3f} ETA={eta_str}", flush=True)

    return x


def run_controlled_backward_diffusion(
    example,
    strategy,
    schedule,
    simulation_config,
    previous_theta_path=None,
    random_seed=42,
    enforce_zero_com=False,
    ess_threshold = 0.9,
    resampling = True,
    resampling_method = 'systematic',
    resampling_mode: str = 'ess',
    resampling_period: int = 100,
    eval_batch_size = None,
    progress_mode: str = 'tqdm',
    progress_interval: int = 50,
    use_negative_time_descent: bool = False,
    negative_time_descent_steps: int = 0,
    langevin_correction_steps: int = 0,
    langevin_correction_start_frac: float = 0.7,
    correction_gate_step: int = None,
):
    n_particles = simulation_config.n_particles
    n_steps = simulation_config.n_steps
    allow_early_stop = simulation_config.allow_early_stop

    time_steps = schedule.get_time_steps(n_steps)

    t0 = time_steps[0]
    init_std = schedule.t_to_sigma(t0) * schedule.s(t0)


    key = jax.random.PRNGKey(random_seed)
    key, subkey = jax.random.split(key)

    if example.example_type in ['lj', 'dw', 'aldp']:
        particles = jax.random.normal(
            subkey,
            (n_particles, example.n_particles, example.dim)
        ) * init_std

        if enforce_zero_com:
            com = jnp.mean(particles, axis=1, keepdims=True)
            particles = particles - com
    else:
        particles = jax.random.normal(
            subkey,
            (n_particles, example.dim)
        ) * init_std

    weights = jnp.ones(n_particles) / n_particles
    log_weights = jnp.zeros(n_particles)

    start_fraction = float(langevin_correction_start_frac)

    apply_langevin_correction = int(langevin_correction_steps) > 0
    if apply_langevin_correction:
        if start_fraction < 0.0 or start_fraction > 1.0:
            raise ValueError("langevin_correction_start_frac must be within [0, 1].")
        if getattr(example, "example_type", None) != "gmm":
            raise ValueError("G-LD Langevin corrections are currently supported only for GMM examples.")
        if not hasattr(example, "log_q0_density"):
            raise AttributeError(
                "Langevin corrections require the example to define log_q0_density."
            )
        log_q0_fn = example.log_q0_density
        grad_log_q0_fn = jax.grad(log_q0_fn)

        @jax.jit
        def target_potential_fn(x):
            x_eval = x[0] if x.ndim == 2 else x
            return -log_q0_fn(x_eval)

        @jax.jit
        def target_force_fn(x):
            x_eval = x[0] if x.ndim == 2 else x
            grad_val = grad_log_q0_fn(x_eval)
            return grad_val[jnp.newaxis, :] if x.ndim == 2 else grad_val

        langevin_correction_steps = int(langevin_correction_steps)
        langevin_dt = float(getattr(example, "langevin_dt", 1e-3))
        langevin_friction = float(getattr(example, "langevin_friction", 1.0))
        langevin_temperature = float(getattr(example, "temperature", 1.0))
        langevin_characteristic_length = 10.0

        correction_n_particles = 1
        correction_dim = int(getattr(example, "dim", particles.shape[-1]))

        def reshape_to_langevin(state):
            return state[:, None, :]

        def reshape_from_langevin(state):
            return state[:, 0, :]

        def apply_mala_correction(current_particles, rng_key):
            initial_positions = reshape_to_langevin(current_particles)
            _, _, final_positions, _, _ = sample_langevin(
                rng_key=rng_key,
                force_fn=target_force_fn,
                potential_fn=target_potential_fn,
                n_particles=correction_n_particles,
                dim=correction_dim,
                characteristic_length=langevin_characteristic_length,
                n_samples=0,
                dt=langevin_dt,
                friction=langevin_friction,
                temperature=langevin_temperature,
                n_burn_in=langevin_correction_steps,
                n_sample_interval=1,
                return_velocities=False,
                verbose=False,
                n_chains=int(initial_positions.shape[0]),
                integrator='mala',
                initial_positions=initial_positions,
                initial_velocities=None,
            )
            return reshape_from_langevin(final_positions)


    theta_path = {}
    variance_history = []
    ess_history = []
    particle_history = []
    stopped_early = False
    stop_time = 0
    rcpt_diagnostics = []
    gate_resampled = False

    tqdm_bar = None
    iterator = range(n_steps)
    if progress_mode == 'tqdm':
        tqdm_bar = tqdm(range(n_steps), desc=f"Controlled Backward ({schedule.schedule_type}, {strategy.display_name})")
        iterator = tqdm_bar

    start_time = time.time()
    @jax.jit
    def potential_term(
        x,
        reward_val,
        reward_grad_val,
        reward_lap_val,
        score_vals,
        f_t,
        g_sq_t,
        beta_t,
        beta_dot_reverse_t,
        gamma,
    ):
        """Compute potential term G_t(x) for control optimization."""
        grad_rt = beta_t * reward_grad_val
        lap_rt = beta_t * reward_lap_val
        dot_rt = beta_dot_reverse_t * reward_val
        minus_u = -f_t * x
        inner = minus_u + gamma * g_sq_t * score_vals + 0.5 * g_sq_t * grad_rt
        return (
            dot_rt
            + 0.5 * g_sq_t * lap_rt
            + jnp.sum(grad_rt * inner)
            - 0.5 * g_sq_t * gamma * (1.0 - gamma) * jnp.sum(score_vals * score_vals)
        )

    for step in iterator:
        t, t_next = time_steps[step], time_steps[step + 1]
        dt = t - t_next

        # Gate step must be selected on an independent pilot. Resample once
        # from current weights, reset them, and continue the proposal path.
        if correction_gate_step is not None and step == int(correction_gate_step):
            key, subkey = jax.random.split(key)
            cdf = jnp.cumsum(weights).at[-1].set(1.0)
            u0 = jax.random.uniform(subkey, shape=(), minval=0.0, maxval=1.0 / n_particles)
            positions = u0 + jnp.arange(n_particles) / n_particles
            indices = jnp.minimum(jnp.searchsorted(cdf, positions, side='right'), n_particles - 1)
            particles = particles[indices]
            weights = jnp.ones(n_particles) / n_particles
            log_weights = jnp.zeros(n_particles)
            gate_resampled = True
        correction_active = correction_gate_step is None or step < int(correction_gate_step)

        f_t, g_sq_t = schedule.f(t), schedule.g_sq(t)
        beta_t = schedule.get_time_steps_inverse(t)
        beta_dot_reverse_t = -schedule.get_time_steps_inverse_grad(t)


        score_vals = jax.vmap(example.score, in_axes=(None, 0))(t, particles)
        reward_vals = jax.vmap(example.reward_fn)(particles)
        reward_grad_vals = jax.vmap(example.reward_grad)(particles)
        reward_lap_vals = jax.vmap(example.reward_lap)(particles)
        log_q_gradient = example.gamma * score_vals + beta_t * reward_grad_vals

        g_t_vals = jax.vmap(potential_term, in_axes=(0, 0, 0, 0, 0, None, None, None, None, None))(
            particles, reward_vals, reward_grad_vals, reward_lap_vals, score_vals, f_t, g_sq_t, beta_t, beta_dot_reverse_t, example.gamma
        )

        loop_state = {
            "t": t,
            "particles": particles,
            "weights": weights,
            "log_q_gradient": log_q_gradient,
            "g_t_vals": g_t_vals,
            "score_vals": score_vals,
            "reward_vals": reward_vals,
            "reward_grad_vals": reward_grad_vals,
            "reward_lap_vals": reward_lap_vals,
            "f_t": f_t,
            "g_sq_t": g_sq_t,
            "beta_t": beta_t,
            "beta_dot_t": beta_dot_reverse_t,
            "beta_dot_reverse_t": beta_dot_reverse_t,
        }

        previous_theta = previous_theta_path.get(float(t)) if previous_theta_path else None

        control_drift, control_potential, new_coefficients = strategy.compute_control(
            loop_state,
            previous_theta=previous_theta,
            eval_batch_size=eval_batch_size
        )

        if new_coefficients is not None:
            theta_path[float(t)] = new_coefficients

        total_potential = g_t_vals + control_potential
        total_potential_mean = jnp.sum(weights * total_potential)
        total_potential_var = jnp.sum(weights * (total_potential - total_potential_mean)**2)
        variance_history.append(total_potential_var)
        eff_sample_size = 1.0 / jnp.sum(weights**2)
        ess_history.append(eff_sample_size / n_particles)


        particle_history.append(particles.copy())


        if tqdm_bar is not None:
            tqdm_bar.set_postfix({'Var': f'{total_potential_var:.2e}'})

        key, subkey = jax.random.split(key)


        if correction_active:
            log_weights += (total_potential - total_potential_mean) * dt
            log_weights = log_weights - jnp.max(log_weights)
            weights = jax.nn.softmax(log_weights)

        noise = jax.random.normal(subkey, particles.shape)
        if enforce_zero_com:
            noise = noise - jnp.mean(noise, axis=1, keepdims=True)

        particles += (
            -f_t * particles
            + g_sq_t * (example.gamma * score_vals + beta_t * reward_grad_vals)
            + control_drift
        ) * dt
        particles += jnp.sqrt(g_sq_t * dt) * noise

        progress_fraction = (step + 1) / n_steps
        if apply_langevin_correction and progress_fraction >= start_fraction:
            key, subkey = jax.random.split(key)
            particles = apply_mala_correction(particles, subkey)

        if enforce_zero_com:
            particles = particles - jnp.mean(particles, axis=1, keepdims=True)


        if progress_mode == 'manual':
            if (step % max(1, progress_interval) == 0) or (step == n_steps - 1):
                steps_done = step + 1
                elapsed = time.time() - start_time
                avg_step = elapsed / steps_done if steps_done else 0.0
                eta_sec = max(0.0, (n_steps - steps_done) * avg_step)
                eta_str = _format_seconds(eta_sec)
                print(
                    f"[{strategy.display_name}] step {steps_done}/{n_steps} s={float(t):.3f} Var={float(total_potential_var):.2e} ESS={float(eff_sample_size):.1f} ETA={eta_str}",
                    flush=True,
                )
        do_resample = False
        if resampling and correction_active:
            if resampling_mode == 'ess':
                if eff_sample_size < n_particles * ess_threshold:
                    if allow_early_stop:
                        stopped_early = True
                        stop_time = t
                        if progress_mode == 'manual':
                            print(
                                f"[Controlled {strategy.display_name}] Early stop at s={float(t):.3f} due to ESS threshold.",
                                flush=True,
                            )
                        break
                    else:
                        do_resample = True
            elif resampling_mode == 'periodic':
                if resampling_period <= 0:
                    raise ValueError("resampling_period must be a positive integer when resampling_mode='periodic'")

                if ((step + 1) % int(resampling_period)) == 0:
                    do_resample = True
            else:
                raise ValueError(f"Invalid resampling_mode: {resampling_mode}. Use 'ess' or 'periodic'.")


        if step == n_steps - 1:
            do_resample = False

        if do_resample:
            if resampling_method == 'multinomial':
                key, subkey = jax.random.split(key)
                indices = jax.random.choice(subkey, a=n_particles, p=weights, shape=(n_particles,))
            elif resampling_method == 'systematic':
                key, subkey = jax.random.split(key)
                cdf = jnp.cumsum(weights)
                cdf = cdf.at[-1].set(1.0)
                u0 = jax.random.uniform(subkey, shape=(), minval=0.0, maxval=1.0 / n_particles)
                positions = u0 + (jnp.arange(n_particles) / n_particles)
                indices = jnp.searchsorted(cdf, positions, side='right')
                indices = jnp.minimum(indices, n_particles - 1)
            else:
                raise ValueError(f"Invalid resampling method: {resampling_method}")

            particles = particles[indices]
            weights = jnp.ones(n_particles) / n_particles
            log_weights = jnp.zeros(n_particles)

        control_diag = getattr(strategy, "last_control_diagnostics", None) or {}
        rcpt_diagnostics.append({
            "step": int(step), "time": float(t),
            "anchor_residual": float(jnp.sum(weights * (g_t_vals - jnp.sum(weights * g_t_vals)) ** 2)),
            "selected_training_residual": float(total_potential_var),
            "loo_residual": float(control_diag.get("loo_residual", total_potential_var)),
            "H_hat": float(control_diag.get("H_hat", 0.0)), "P_hat": float(control_diag.get("P_hat", 0.0)),
            "alpha": float(control_diag.get("alpha", 1.0)),
            "effective_rank": float(control_diag.get("effective_rank", 0.0)),
            "particle_ess": float(1.0 / jnp.sum(weights ** 2)),
            "regression_effective_count": float(control_diag.get("regression_effective_count", 1.0 / jnp.sum(weights ** 2))),
            "max_leverage": float(control_diag.get("max_leverage", 0.0)),
            "coefficient_norm": float(control_diag.get("coefficient_norm", jnp.linalg.norm(new_coefficients) if new_coefficients is not None else 0.0)),
            "resampling_event": int(do_resample), "correction_active": int(correction_active),
            "clip_event": int(control_diag.get("clip_event", 0)), "fallback_event": int(control_diag.get("fallback_event", 0)),
        })


    if (
        use_negative_time_descent
        and negative_time_descent_steps > 0
        and example.example_type in ['dw', 'lj']
    ):

        if example.example_type == 'dw':
            force_fn = example.dw_force
            potential_fn = example.dw_potential
            characteristic_length = float(example.d_0)
        else:
            force_fn = example.lj_force
            potential_fn = example.lj_potential
            characteristic_length = float(1.12 * example.sigma)


        key, subkey = jax.random.split(key)
        _, _, final_positions, _, _ = sample_langevin(
            rng_key=subkey,
            force_fn=force_fn,
            potential_fn=potential_fn,
            n_particles=int(example.n_particles),
            dim=int(example.dim),
            characteristic_length=characteristic_length,
            n_samples=0,
            dt=float(getattr(example, 'langevin_dt', 2e-4)),
            friction=float(getattr(example, 'langevin_friction', 0.5)),
            temperature=float(example.temperature / example.gamma),
            n_burn_in=int(negative_time_descent_steps),
            n_sample_interval=1,
            return_velocities=False,
            verbose=False,
            n_chains=int(particles.shape[0]),
            integrator='baoab',
            initial_positions=particles,
            initial_velocities=None,
        )
        particles = final_positions
        if enforce_zero_com and example.example_type in ['dw', 'lj']:
            particles = particles - jnp.mean(particles, axis=1, keepdims=True)

    strategy.run_diagnostics = rcpt_diagnostics
    strategy.gate_resampled = gate_resampled
    return particles, weights, variance_history, theta_path, stopped_early, stop_time, ess_history, particle_history
