import argparse
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import optax
import numpy as np
from functools import partial
import os
import pickle
from datetime import datetime


import sys
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import get_config, load_config
from examples import create_example_from_config
from models import (
    save_checkpoint,
    get_parameter_count,
    create_score_network_from_config,
    EDMNetworkWrapper
)
from schedules import create_schedule_from_config
from simulation import run_uncontrolled_backward_diffusion
from examples.utils import (
    _get_distances_for_sample,
    calculate_empirical_wasserstein,
)


print = partial(print, flush=True)

print("JAX devices:", jax.devices())

def set_all_seeds(seed):
    """Set all random seeds for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    print(f"Set all random seeds to {seed}")

def _format_timespan(seconds):
    seconds = max(0, int(round(seconds)))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02}:{minutes:02}:{seconds:02}"
    return f"{hours:02}:{minutes:02}:{seconds:02}"

def main():
    parser = argparse.ArgumentParser(description="Train a score-based diffusion model.")
    parser.add_argument('--example_type', type=str, default='gmm', choices=['gmm', 'lj', 'dw'], help='Type of example to use.')
    parser.add_argument('--schedule_type', type=str, default='ve', choices=['vp', 've', 'edm'], help='Type of schedule to use.')
    parser.add_argument('--network_type', type=str, default='resnet', choices=['simple', 'resnet', 'unet', 'egnn'], help='Type of network architecture to use.')
    parser.add_argument('--num_epochs', type=int, help='Number of training epochs.')
    parser.add_argument('--learning_rate', type=float, help='Learning rate for the optimizer.')
    parser.add_argument('--batch_size', type=int, help='Batch size for training.')
    parser.add_argument('--seed', type=int, help='Random seed.')
    parser.add_argument('--training_mode', type=str, choices=['online', 'batch'], help='Training mode.')
    parser.add_argument('--batch_mode_sample_size', type=int, help='Sample size for batch mode.')
    parser.add_argument('--batch_mode_epochs_per_batch', type=int, help='Number of epochs between resampling the batch in batch mode.')
    parser.add_argument('--resume_from_time', type=str, help='Checkpoint time suffix <TIME> (resume from checkpoints/<example_type>/score_<TIME>/).')
    parser.add_argument('--enable_periodic_eval', action='store_true', help='Enable periodic evaluation during training.')
    parser.add_argument('--eval_period', type=int, default=10000, help='Number of epochs between evaluations when periodic eval is enabled.')
    parser.add_argument('--save_periodic_models', action='store_true', help='Save model checkpoints during periodic evaluations.')

    args = parser.parse_args()

    if args.resume_from_time:
        config_path = os.path.join(
            REPO_ROOT,
            "checkpoints",
            args.example_type,
            f"score_{args.resume_from_time}",
            "config.json",
        )
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                "Could not find resume config at: "
                f"{config_path}\n"
                "Double-check that:\n"
                "  - you passed the correct --example_type for the checkpoint folder\n"
                "  - you passed the correct --resume_from_time value"
            )
        config = load_config(config_path)
        print(f"Resuming training from {args.resume_from_time}. Loaded config from {config_path}")
    else:
        config = get_config(network_type=args.network_type, example_type=args.example_type, schedule_type=args.schedule_type)


    if args.num_epochs is not None:
        config.network_config.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        config.network_config.learning_rate = args.learning_rate
    if args.batch_size is not None:
        config.network_config.batch_size = args.batch_size
    if args.seed is not None:
        config.example_config.seed = args.seed
    if args.training_mode is not None:
        config.network_config.training_mode = args.training_mode
    if args.batch_mode_sample_size is not None:
        config.network_config.batch_mode_sample_size = args.batch_mode_sample_size
    if args.batch_mode_epochs_per_batch is not None:
        config.network_config.batch_mode_epochs_per_batch = args.batch_mode_epochs_per_batch

    enable_periodic_eval = args.enable_periodic_eval
    eval_period = max(1, int(args.eval_period))

    example = create_example_from_config(config.example_config)
    print(example)

    SEED = config.example_config.seed
    set_all_seeds(SEED)

    sampling_kwargs = {}
    if args.example_type in ['lj', 'dw']:
        sampling_kwargs = {
            "dt": config.example_config.dt,
            "friction": config.example_config.friction,
            "n_burn_in": config.example_config.n_burn_in,
            "n_sample_interval": config.example_config.n_sample_interval,
            "integrator": config.example_config.integrator,
            "n_chains": config.example_config.n_chains,
        }


    high_res_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    unique_suffix = slurm_job_id if slurm_job_id else str(os.getpid())
    unique_stamp = f"{high_res_timestamp}_{unique_suffix}"
    print(f"unique_run_id: {unique_stamp}")
    CHECKPOINT_DIR = os.path.join(
        config.path_config.checkpoint_dir,
        config.example_config.example_type,
        f"score_{unique_stamp}"
    )
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    config_path = os.path.join(CHECKPOINT_DIR, "config.json")
    config.save(config_path)
    print(f"Saved initial configuration to {config_path}")

    DIM = example.get_total_dimension()
    BATCH_SIZE = config.network_config.batch_size
    NUM_EPOCHS = config.network_config.num_epochs
    LEARNING_RATE = config.network_config.learning_rate
    TRAINING_MODE = config.network_config.training_mode
    BATCH_MODE_SAMPLE_SIZE = config.network_config.batch_mode_sample_size
    BATCH_MODE_EPOCHS_PER_BATCH = getattr(config.network_config, 'batch_mode_epochs_per_batch', None)
    ENFORCE_ZERO_COM = config.example_config.enforce_zero_com

    network = create_score_network_from_config(config.network_config, config.example_config)
    if args.example_type in ['lj', 'dw']:
        param_count = get_parameter_count(network, (example.n_particles, example.dim))
    else:
        param_count = get_parameter_count(network, (DIM,))
    print(f"Network: {network}\nParameter count: {param_count:,}")

    schedule = create_schedule_from_config(config.simulation_config)
    print(schedule)

    init_key = jax.random.PRNGKey(SEED)
    dummy_s = jnp.array(1.0)
    if args.example_type in ['lj', 'dw']:
        dummy_x = jnp.zeros((example.n_particles, example.dim))
    else:
        dummy_x = jnp.zeros(DIM)

    if args.network_type in ['resnet']:
        params_key, dropout_key = jax.random.split(init_key)
        params = network.init({'params': params_key, 'dropout': dropout_key}, dummy_s, dummy_x, training=True)
    else:
        params = network.init(init_key, dummy_s, dummy_x)

    optimizer = optax.adam(learning_rate=LEARNING_RATE)
    opt_state = optimizer.init(params)

    edm_wrapper = EDMNetworkWrapper(network, schedule, args.network_type, ENFORCE_ZERO_COM)
    train_step = edm_wrapper.create_train_step(optimizer)

    losses = []
    val_losses = []
    evaluated_epochs = []
    total_epochs_trained = 0
    best_loss = float('inf')
    val_losses_at_eval = []
    eval_epochs = []
    training_results = []

    if args.resume_from_time:
        training_state_path = os.path.join(
            REPO_ROOT,
            "checkpoints",
            args.example_type,
            f"score_{args.resume_from_time}",
            "training_state.pkl",
        )
        with open(training_state_path, "rb") as f:
            training_state = pickle.load(f)
        params = training_state['params']
        opt_state = training_state['opt_state']
        total_epochs_trained = training_state['total_epochs_trained']
        losses = training_state['losses']
        val_losses = training_state.get('val_losses', [])
        evaluated_epochs = training_state.get('evaluated_epochs', [])
        val_losses_at_eval = training_state.get('val_losses_at_eval', [])
        eval_epochs = training_state.get('eval_epochs', [])
        training_results = training_state.get('training_results', [])
        if isinstance(training_results, dict):
            training_results = training_results.get('evals', [])
        print(f"Loaded training state from {training_state_path}")
    else:
        val_losses_at_eval = []
        eval_epochs = []


    val_size = 16384
    eval_every = 1000
    val_key = jax.random.PRNGKey(SEED + 42)
    print("Generating validation set...")
    val_sigma, val_x_noisy, val_x_clean = edm_wrapper.generate_training_batch(
        val_key, example,
        batch_size=val_size,
        verbose=True,
        **sampling_kwargs
    )


    config.simulation_config.n_samples = 16384
    N_SAMPLES = config.simulation_config.n_samples

    print(f"Generated validation set of size {val_size}")
    if args.example_type in ['lj', 'dw']:
        print(f"Generating {N_SAMPLES} fresh samples for reference...")
        fresh_samples = example.sample_p0(
            N_SAMPLES,
            seed=SEED,
            verbose=True,
            **sampling_kwargs
        )
        if ENFORCE_ZERO_COM:
            fresh_samples = fresh_samples - jnp.mean(fresh_samples, axis=1, keepdims=True)
        fresh_distances = jax.vmap(_get_distances_for_sample)(fresh_samples).ravel()
        reduced_potential_fn = jax.jit(lambda x: -example.log_p0_density(x))
        fresh_energies = jax.vmap(reduced_potential_fn)(fresh_samples).ravel()
        fresh_potentials = fresh_energies
        r_min, r_max = jnp.min(fresh_distances), jnp.max(fresh_distances)
        r_delta = r_max - r_min
        r_margin = 0.1 * r_delta
        r_bins = jnp.linspace(r_min - r_margin, r_max + r_margin, 201)
        min_e, max_e = jnp.min(fresh_potentials), jnp.max(fresh_potentials)
        delta = max_e - min_e
        e_margin = 0.1 * delta
        e_bins = jnp.linspace(min_e - e_margin, max_e + e_margin, 201)
        fresh_rdf, _ = jnp.histogram(fresh_distances, bins=r_bins, density=True)
        fresh_energy_dist, _ = jnp.histogram(fresh_potentials, bins=e_bins, density=True)
    else:

        print(f"Generating {N_SAMPLES} fresh GMM samples for reference...")
        fresh_samples = example.sample_p0(
            N_SAMPLES,
            seed=SEED,
            verbose=True
        )
        fresh_mean = jnp.mean(fresh_samples, axis=0)
        fresh_std = jnp.std(fresh_samples, axis=0)

    def _evaluate_and_plot(current_params, epoch_idx, random_seed, is_periodic):

        current_val_loss = float(edm_wrapper.loss(current_params, val_sigma, val_x_noisy, val_x_clean, None))
        print(f"Evaluation at epoch {epoch_idx}: val_loss = {current_val_loss:.6f}")

        print(f"Generating {N_SAMPLES} samples for evaluation at epoch {epoch_idx}...")
        current_score = edm_wrapper.get_edm_score(current_params)
        example.score = current_score
        current_samples = run_uncontrolled_backward_diffusion(
            example=example,
            schedule=schedule,
            simulation_config=config.simulation_config,
            random_seed=random_seed,
            verbose=True,
            enforce_zero_com=ENFORCE_ZERO_COM,
            progress_mode='manual',
        )
        original_len = current_samples.shape[0]
        potentials = -jax.vmap(example.log_p0_density)(current_samples)
        valid_mask = jnp.isfinite(potentials) & (potentials < 100)
        current_samples = current_samples[valid_mask]
        print(f"Removed {original_len - jnp.sum(valid_mask)} samples with large energy or NaN")

        result = {'epoch': int(epoch_idx), 'val_loss': current_val_loss}

        if args.example_type in ['lj', 'dw']:
            current_distances = jax.vmap(_get_distances_for_sample)(current_samples).ravel()
            current_energies = jax.vmap(reduced_potential_fn)(current_samples).ravel()
            rdf_w_dist = calculate_empirical_wasserstein(fresh_distances, current_distances)
            energy_w_dist = calculate_empirical_wasserstein(fresh_energies, current_energies)
            print(f"Epoch {epoch_idx} - RDF Wasserstein: {rdf_w_dist:.6f}, Energy Wasserstein: {energy_w_dist:.6f}")
            result.update({
                'rdf_wasserstein_distance': float(rdf_w_dist),
                'energy_wasserstein_distance': float(energy_w_dist),
                'plot_path': None,
            })
        else:

            mean_diff = jnp.linalg.norm(jnp.mean(current_samples, axis=0) - fresh_mean)
            std_diff = jnp.linalg.norm(jnp.std(current_samples, axis=0) - fresh_std)
            print(f"Epoch {epoch_idx} - Mean diff: {float(mean_diff):.6f}, Std diff: {float(std_diff):.6f}")
            result.update({
                'mean_diff': float(mean_diff),
                'std_diff': float(std_diff),
                'plot_path': None,
            })


        training_results.append(result)
        val_losses_at_eval.append(current_val_loss)
        eval_epochs.append(int(epoch_idx))


        if is_periodic and args.save_periodic_models:
            periodic_checkpoint_path = os.path.join(CHECKPOINT_DIR, f"epoch_{int(epoch_idx):06d}_params.pkl")
            save_checkpoint(current_params, periodic_checkpoint_path)
            print(f"Saved periodic checkpoint to {periodic_checkpoint_path}")

        return result

    start_epoch = total_epochs_trained
    end_epoch = start_epoch + NUM_EPOCHS

    print("\n--- Starting EDM Training ---")
    print(f"Mode: {TRAINING_MODE}, Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}, Batch Size: {BATCH_SIZE}")

    eta_start_time = None

    if TRAINING_MODE == 'online':
        for epoch in range(start_epoch, end_epoch):
            epoch_key = jax.random.PRNGKey(SEED + 1000 + epoch)
            subkey, dropout_key = jax.random.split(epoch_key)
            batch_sigma, batch_x_noisy, batch_x_clean = edm_wrapper.generate_training_batch(
                subkey, example,
                batch_size=BATCH_SIZE,
                **sampling_kwargs
            )
            if eta_start_time is None:
                eta_start_time = datetime.now()
            params, opt_state, loss = train_step(params, opt_state, batch_sigma, batch_x_noisy, batch_x_clean, dropout_key)
            losses.append(float(loss))
            if loss < best_loss: best_loss = loss
            if (epoch + 1) % eval_every == 0 or epoch == start_epoch:
                elapsed_sec = (datetime.now() - eta_start_time).total_seconds() if eta_start_time is not None else 0.0
                epochs_done = (epoch - start_epoch + 1)
                avg_time_per_epoch = (elapsed_sec / epochs_done) if epochs_done > 0 else 0.0
                remaining_epochs = (end_epoch - (epoch + 1))
                eta_str = _format_timespan(avg_time_per_epoch * remaining_epochs)
                val_loss = float(edm_wrapper.loss(params, val_sigma, val_x_noisy, val_x_clean, None))
                val_losses.append(val_loss)
                evaluated_epochs.append(epoch + 1)
                print(f"Epoch {epoch+1}/{end_epoch} | loss: {loss:.4f} | best_loss: {best_loss:.4f} | val_loss: {val_loss:.4f} | ETA: {eta_str}")
            if enable_periodic_eval and (epoch + 1) % eval_period == 0:
                _ = _evaluate_and_plot(params, epoch + 1, SEED + epoch, is_periodic=True)

    elif TRAINING_MODE == 'batch':
        large_batch_sigma, large_batch_x_noisy, large_batch_x_clean = None, None, None
        for epoch in range(start_epoch, end_epoch):

            should_resample = (large_batch_sigma is None or
                              (BATCH_MODE_EPOCHS_PER_BATCH is not None and
                               (epoch - start_epoch) % BATCH_MODE_EPOCHS_PER_BATCH == 0 and epoch != start_epoch))

            if should_resample:
                batch_gen_key = jax.random.PRNGKey(SEED + 2000 + (epoch // (BATCH_MODE_EPOCHS_PER_BATCH or NUM_EPOCHS)))
                large_batch_sigma, large_batch_x_noisy, large_batch_x_clean = edm_wrapper.generate_training_batch(
                    batch_gen_key, example,
                    batch_size=BATCH_MODE_SAMPLE_SIZE,
                    verbose=True,
                    **sampling_kwargs
                )
                if BATCH_MODE_EPOCHS_PER_BATCH is not None:
                    print(f"Resampled EDM batch of size {BATCH_MODE_SAMPLE_SIZE} at epoch {epoch+1}")
                else:
                    print(f"Generated EDM batch of size {BATCH_MODE_SAMPLE_SIZE} for all epochs")
                if eta_start_time is None:
                    eta_start_time = datetime.now()

            epoch_key = jax.random.PRNGKey(SEED + 1000 + epoch)
            subkey, dropout_key = jax.random.split(epoch_key)

            indices = jax.random.choice(subkey, large_batch_sigma.shape[0], (BATCH_SIZE,), replace=False)
            batch_sigma, batch_x_noisy, batch_x_clean = large_batch_sigma[indices], large_batch_x_noisy[indices], large_batch_x_clean[indices]

            params, opt_state, loss = train_step(params, opt_state, batch_sigma, batch_x_noisy, batch_x_clean, dropout_key)
            losses.append(float(loss))
            if loss < best_loss: best_loss = loss
            if (epoch + 1) % eval_every == 0 or epoch == start_epoch:
                elapsed_sec = (datetime.now() - eta_start_time).total_seconds() if eta_start_time is not None else 0.0
                epochs_done = (epoch - start_epoch + 1)
                avg_time_per_epoch = (elapsed_sec / epochs_done) if epochs_done > 0 else 0.0
                remaining_epochs = (end_epoch - (epoch + 1))
                eta_str = _format_timespan(avg_time_per_epoch * remaining_epochs)
                val_loss = float(edm_wrapper.loss(params, val_sigma, val_x_noisy, val_x_clean, None))
                val_losses.append(val_loss)
                evaluated_epochs.append(epoch + 1)
                print(f"Epoch {epoch+1}/{end_epoch} | loss: {loss:.4f} | best_loss: {best_loss:.4f} | val_loss: {val_loss:.4f} | ETA: {eta_str}")
            if enable_periodic_eval and (epoch + 1) % eval_period == 0:
                _ = _evaluate_and_plot(params, epoch + 1, SEED + epoch, is_periodic=True)

    total_epochs_trained += NUM_EPOCHS
    print("--- Training Complete ---")
    print(f"Final loss: {losses[-1]:.6f}, Best train loss: {min(losses):.6f}")
    final_val_str = f"{val_losses[-1]:.6f}" if val_losses else 'N/A'
    print(f"Final val loss: {final_val_str}")


    if len(training_results) == 0:
        _ = _evaluate_and_plot(params, end_epoch, SEED, is_periodic=False)

    final_checkpoint_path = os.path.join(CHECKPOINT_DIR, "final_edm_denoiser_params.pkl")
    save_checkpoint(params, final_checkpoint_path)
    print(f"Saved final network parameters to: {final_checkpoint_path}")
    training_state = {
        'params': params,
        'opt_state': opt_state,
        'total_epochs_trained': total_epochs_trained,
        'losses': losses,
        'val_losses': val_losses,
        'evaluated_epochs': evaluated_epochs,
        'best_loss': best_loss,
        'training_results': training_results,
        'val_losses_at_eval': val_losses_at_eval,
        'eval_epochs': eval_epochs,
    }
    training_state_path = os.path.join(CHECKPOINT_DIR, "training_state.pkl")
    with open(training_state_path, "wb") as f:
        pickle.dump(training_state, f)
    print(f"Saved training state to {training_state_path}")

    print("\n--- Finalizing ---")


    config.training_results = training_results
    config.network_config.checkpoint_dir = final_checkpoint_path


    config.save(config_path)
    print(f"Saved final configuration and training results to {config_path}")

if __name__ == "__main__":
    main()
