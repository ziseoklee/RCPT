import argparse
from functools import partial
import os
import json
import sys
from datetime import datetime

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
print = partial(print, flush=True)

JAX_GLOBAL_KEY = None

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import load_config, get_config
from examples import create_example_from_config
from examples.utils import (
    _get_distances_for_sample,
    calculate_empirical_wasserstein,
)
from schedules import create_schedule_from_config, get_schedule
from simulation import run_controlled_backward_diffusion
from methods import get_strategy
from evaluation import EvaluationManager


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    jax_key = jax.random.PRNGKey(seed)
    global JAX_GLOBAL_KEY
    JAX_GLOBAL_KEY = jax_key
    print(f"Set all random seeds to {seed}")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unified diffusion sampling experiments with strategy controls.",
    )


    parser.add_argument(
        "--config_path_time",
        type=str,
        help=(
            "Checkpoint time suffix to load a saved config from "
            "checkpoints/<example_type>/score_<TIME>/config.json. "
            "If omitted, a new config is created from defaults."
        ),
    )
    parser.add_argument(
        "--example_type",
        type=str,
        default="dw",
        choices=["gmm", "lj", "dw"],
        help="Example type when not loading from --config_path_time.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        default="annealing",
        choices=["annealing", "quadratic", "constrained"],
        help="Mode of the experiment.",
    )


    parser.add_argument(
        '--custom_schedule',
        action="store_true",
        help="Use custom schedule.",
    )
    parser.add_argument(
        "--custom_schedule_type",
        type=str,
        default="ve",
        choices=["vp", "ve", "edm"],
        help="Schedule type when not loading from --config_path_time.",
    )


    parser.add_argument(
        "--n_steps",
        type=int,
        help="Override number of diffusion steps (simulation_config.n_steps).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        help="Override experiment_config.gamma (annealing mode).",
    )
    parser.add_argument(
        "--constraint_lmbda",
        type=float,
        help="Override experiment_config.constraint_lmbda (constrained mode).",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=16384,
        help="Number of analytical reference samples (MCMC posterior).",
    )
    parser.add_argument(
        "--n_particles",
        type=int,
        default=8192,
        help="Number of particles for controlled backward diffusion.",
    )


    parser.add_argument(
        "-g",
        "--use_guidance",
        action="store_true",
        help="Include Guidance (G) strategies.",
    )
    parser.add_argument(
        "-vcg",
        "--use_variance_control_guidance",
        action="store_true",
        help="Include Variance Control Guidance (VCG) strategies.",
    )
    parser.add_argument(
        "-ecg",
        "--use_energy_control_guidance",
        action="store_true",
        help="Include Energy Control Guidance (ECG) strategies.",
    )
    parser.add_argument("--use_rcpt", action="store_true", help="Include RCPT proposal calibration.")
    parser.add_argument("--correction_gate_step", type=int, default=None, help="Gate selected by an independent pilot.")
    parser.add_argument(
        "-smc",
        "--use_smc",
        action="store_true",
        help="Also include SMC variants of the selected strategies.",
    )
    parser.add_argument(
        "--ess_threshold",
        type=float,
        default=0.9,
        help="ESS threshold for SMC variants (default: 0.9).",
    )
    parser.add_argument(
        "--resampling_mode",
        type=str,
        choices=["ess", "periodic"],
        default="ess",
        help="Resampling mode for SMC: 'ess' (default) or 'periodic' (every 100 steps).",
    )
    parser.add_argument(
        "--resampling_period",
        type=int,
        default=100,
        help="Period (in steps) for periodic resampling when --resampling_mode=periodic (default: 100).",
    )


    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed to use. Overrides config.example_config.seed if provided.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Chunk size for evaluating basis/score in simulation (reduces memory usage).",
    )
    parser.add_argument(
        "--use_trained_score",
        action="store_true",
        help="Use trained score if available in config; otherwise uses accurate score.",
    )
    parser.add_argument(
        "--use_negative_time_descent",
        action="store_true",
        help=(
            "Run a short Langevin refinement after diffusion (negative-time descent). "
            "Requires --negative_time_descent_steps > 0; otherwise this flag is a no-op."
        ),
    )
    parser.add_argument(
        "--negative_time_descent_steps",
        type=int,
        default=0,
        help="Number of burn-in steps for the post-diffusion Langevin refinement.",
    )
    parser.add_argument(
        "--save_results",
        action="store_true",
        help="Save particle and weight results to an .npz file.",
    )
    parser.add_argument(
        "--progress_interval",
        type=int,
        default=50,
        help="Interval (in steps) for progress logging during simulation (default: 50).",
    )

    return parser.parse_args()


def build_strategies(
    include_guidance: bool,
    include_vcg: bool,
    include_ecg: bool,
    include_rcpt: bool,
    include_smc: bool,
    resampling_mode: str,
    ess_threshold: float,
    resampling_period: int,
    example,
    sim_config,
    exp_config,
):
    strategies = {}

    if include_guidance:
        strategies["G"] = {
            "strategy": get_strategy("guidance", example, sim_config, exp_config),
            "color": "blue",
            "resampling": False,
        }
        if include_smc:
            if resampling_mode == 'ess':
                strategies[f"G-ESS-{ess_threshold}"] = {
                    "strategy": get_strategy("guidance", example, sim_config, exp_config),
                    "color": "aqua",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "ess",
                    "ess_threshold": ess_threshold,
                }
            elif resampling_mode == 'periodic':
                strategies[f"G-Periodic-{resampling_period}"] = {
                    "strategy": get_strategy("guidance", example, sim_config, exp_config),
                    "color": "aqua",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "periodic",
                    "resampling_period": resampling_period,
                }
            else:
                raise ValueError(f"Invalid resampling mode: {resampling_mode}")

    if include_vcg:
        strategies["VCG"] = {
            "strategy": get_strategy("variance_control_guidance", example, sim_config, exp_config),
            "color": "red",
            "resampling": False,
        }
        if include_smc:
            if resampling_mode == 'ess':
                strategies["VCG-SMC"] = {
                    "strategy": get_strategy("variance_control_guidance", example, sim_config, exp_config),
                    "color": "pink",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "ess",
                    "ess_threshold": ess_threshold,
                }
            elif resampling_mode == 'periodic':
                strategies[f"VCG-Periodic-{resampling_period}"] = {
                    "strategy": get_strategy("variance_control_guidance", example, sim_config, exp_config),
                    "color": "pink",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "periodic",
                    "resampling_period": resampling_period,
                }
            else:
                raise ValueError(f"Invalid resampling mode: {resampling_mode}")

    if include_rcpt:
        strategies["RCPT Proposal"] = {
            "strategy": get_strategy("rcpt", example, sim_config, exp_config),
            "color": "#1769AA", "resampling": False,
        }
        if include_smc:
            strategies["RCPT"] = {
                "strategy": get_strategy("rcpt", example, sim_config, exp_config),
                "color": "#1769AA", "resampling": True,
                "resampling_method": "systematic", "resampling_mode": resampling_mode,
                "ess_threshold": ess_threshold, "resampling_period": resampling_period,
            }

    if include_ecg:
        strategies["ECG"] = {
            "strategy": get_strategy("energy_control_guidance", example, sim_config, exp_config),
            "color": "green",
            "resampling": False,
        }
        if include_smc:
            if resampling_mode == "ess":
                strategies[f"ECG-ESS-{ess_threshold}"] = {
                    "strategy": get_strategy("energy_control_guidance", example, sim_config, exp_config),
                    "color": "lime",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "ess",
                    "ess_threshold": ess_threshold,
                }
            elif resampling_mode == "periodic":
                strategies[f"ECG-Periodic-{resampling_period}"] = {
                    "strategy": get_strategy("energy_control_guidance", example, sim_config, exp_config),
                    "color": "lime",
                    "resampling": True,
                    "resampling_method": "systematic",
                    "resampling_mode": "periodic",
                    "resampling_period": resampling_period,
                }
            else:
                raise ValueError(f"Invalid resampling mode: {resampling_mode}")

    return strategies


def generate_unique_run_id() -> str:
    """Generate a unique run identifier.

    Combines a high-resolution timestamp with SLURM job ID when available,
    otherwise falls back to the current process ID. This avoids collisions
    when multiple jobs start within the same second.
    """
    high_res_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    unique_suffix = slurm_job_id if slurm_job_id else str(os.getpid())
    return f"{high_res_timestamp}_{unique_suffix}"

def main() -> None:
    args = parse_args()
    print("JAX devices:", jax.devices())

    if args.config_path_time:
        args.config_path = os.path.join(
            REPO_ROOT,
            "checkpoints",
            args.example_type,
            f"score_{args.config_path_time}",
            "config.json",
        )
        if not os.path.exists(args.config_path):
            raise FileNotFoundError(
                "Could not find config at: "
                f"{args.config_path}\n"
                "Double-check that:\n"
                "  - you trained a checkpoint (see README: training writes under checkpoints/)\n"
                "  - you passed the correct --example_type for the checkpoint folder\n"
                "  - you passed the correct --config_path_time value"
            )
        config = load_config(args.config_path)
        print(f"Loaded config from {args.config_path}")
    else:
        args.config_path = None
        config = get_config(
            example_type=args.example_type,
            schedule_type=args.custom_schedule_type if args.custom_schedule else "ve",
        )
        print("Created new config from defaults")


    config.experiment_config.mode = args.mode

    if args.mode == "annealing":
        if args.gamma is not None:
            config.experiment_config.gamma = args.gamma
    elif args.mode == "quadratic":
        config.experiment_config.reward_mean = 20.0 * jnp.ones(config.example_config.dim)
        config.experiment_config.reward_cov_scale = 400.0
    elif args.mode == "constrained":
        if args.constraint_lmbda is not None:
            config.experiment_config.constraint_lmbda = args.constraint_lmbda
    else:
        raise ValueError(f"Invalid mode: {args.mode}")


    if args.n_steps is not None:
        config.simulation_config.n_steps = args.n_steps
    if args.n_particles is not None:
        config.simulation_config.n_particles = args.n_particles

    if args.use_negative_time_descent and int(args.negative_time_descent_steps) <= 0:
        print(
            "Warning: --use_negative_time_descent was set but "
            "--negative_time_descent_steps is 0; refinement will be skipped."
        )


    config.example_config.seed = args.seed
    seed = int(config.example_config.seed)
    set_all_seeds(seed)


    EXAMPLE_TYPE = config.example_config.example_type
    TIME = generate_unique_run_id()
    print(f"unique_run_id: {TIME}")


    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    run_log_dir = os.environ.get("RUN_LOG_DIR")
    if not run_log_dir:
        run_folder_name = slurm_job_id if slurm_job_id else TIME
        run_log_dir = os.path.join(REPO_ROOT, "logs", args.example_type, run_folder_name)
    ensure_dir(run_log_dir)


    try:
        args_path = os.path.join(run_log_dir, "args.json")
        with open(args_path, "w") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True)
        print(f"Saved args to: {args_path}")
    except Exception as e:
        print(f"Warning: failed to save args.json: {e}")

    example = create_example_from_config(config.example_config)
    print(example)

    if bool(args.custom_schedule):
        schedule = get_schedule(args.custom_schedule_type)
    else:
        schedule = create_schedule_from_config(config.simulation_config)

    if EXAMPLE_TYPE == "gmm":
        if hasattr(schedule, "sigma_min"):
            schedule.sigma_min = 0.005
        if hasattr(schedule, "sigma_max"):
            schedule.sigma_max = 50.0
    print(schedule)

    ENFORCE_ZERO_COM = bool(config.example_config.enforce_zero_com)

    example.setup_reward_function(config.experiment_config)
    USE_TRAINED_SCORE = bool(args.use_trained_score) or EXAMPLE_TYPE in ["dw", "lj"]
    if args.config_path and USE_TRAINED_SCORE:
        example.setup_trained_score(config.network_config, config.example_config, schedule)
        print("Using trained score from config")
    else:
        example.setup_accurate_score(schedule)
        print("Using accurate analytical score")

    selected_any = bool(
        args.use_guidance or args.use_variance_control_guidance or args.use_energy_control_guidance or args.use_rcpt
    )
    include_guidance = bool(args.use_guidance) or (not selected_any)
    include_vcg = bool(args.use_variance_control_guidance) or (not selected_any)
    include_ecg = bool(args.use_energy_control_guidance)
    include_rcpt = bool(args.use_rcpt)
    strategies = build_strategies(
        include_guidance=include_guidance,
        include_vcg=include_vcg,
        include_ecg=include_ecg,
        include_rcpt=include_rcpt,
        include_smc=args.use_smc,
        ess_threshold=args.ess_threshold,
        resampling_mode=args.resampling_mode,
        resampling_period=args.resampling_period,
        example=example,
        sim_config=config.simulation_config,
        exp_config=config.experiment_config,
    )

    for name, strategy in strategies.items():
        if hasattr(strategy["strategy"], "vector_basis"):
            basis_names = [basis["name"] for basis in strategy["strategy"].vector_basis]
            print(f"{name} vector basis: {', '.join(basis_names)}")
        if hasattr(strategy["strategy"], "scalar_basis"):
            basis_names = [basis["name"] for basis in strategy["strategy"].scalar_basis]
            print(f"{name} scalar basis: {', '.join(basis_names)}")
    print(f"Configured {len(strategies)} strategies")

    print("Generating reference samples...")
    sampling_kwargs = {}
    if EXAMPLE_TYPE in ["dw", "lj"]:
        sampling_kwargs = {
            "dt": config.example_config.dt,
            "friction": config.example_config.friction,
            "n_burn_in": config.example_config.n_burn_in,
            "n_sample_interval": config.example_config.n_sample_interval,
            "integrator": config.example_config.integrator,
            "n_chains": config.example_config.n_chains,
        }
    analytical_samples = example.sample_posterior(
        n_samples=int(args.n_samples),
        seed=seed,
        verbose=True,
        **sampling_kwargs,
    )
    if ENFORCE_ZERO_COM:
        analytical_samples = analytical_samples - jnp.mean(analytical_samples, axis=1, keepdims=True)
    print(f"Generated {len(analytical_samples)} reference samples")

    results = {}
    variance_histories = {}

    results["Analytical Reference"] = (
        analytical_samples,
        np.ones(len(analytical_samples)) / len(analytical_samples),
    )

    print("Running simulations...")
    for i, (name, conf) in enumerate(strategies.items(), start=1):
        print(f"  [{i}/{len(strategies)}] Running {name}...")
        particles, weights, variances, _, _, _, _, _ = run_controlled_backward_diffusion(
            example=example,
            strategy=conf["strategy"],
            schedule=schedule,
            simulation_config=config.simulation_config,
            random_seed=seed,
            resampling=conf.get("resampling", args.use_smc),
            resampling_method=conf.get("resampling_method", "systematic"),
            resampling_mode=conf.get("resampling_mode", args.resampling_mode),
            ess_threshold=conf.get("ess_threshold", args.ess_threshold),
            resampling_period=conf.get("resampling_period", args.resampling_period),
            eval_batch_size=conf.get("eval_batch_size", args.eval_batch_size),
            progress_mode="manual",
            progress_interval=args.progress_interval,
            use_negative_time_descent=bool(args.use_negative_time_descent),
            negative_time_descent_steps=int(args.negative_time_descent_steps),
            correction_gate_step=args.correction_gate_step,
        )
        results[name] = (particles, weights)
        variance_histories[name] = variances

    if args.save_results:
        try:
            results_to_save = {}
            sanitized_name_map = {}
            for i, (name, (particles, weights)) in enumerate(results.items()):

                sanitized_name = f"method_{i}"
                sanitized_name_map[sanitized_name] = name
                results_to_save[f"{sanitized_name}_particles"] = np.array(particles)
                results_to_save[f"{sanitized_name}_weights"] = np.array(weights)


            results_path = os.path.join(run_log_dir, f"{EXAMPLE_TYPE}_{TIME}_results.npz")
            np.savez(results_path, **results_to_save)
            print(f"Saved simulation results to: {results_path}")


            meta_path = os.path.join(run_log_dir, f"{EXAMPLE_TYPE}_{TIME}_results_meta.json")
            with open(meta_path, "w") as f:
                json.dump(sanitized_name_map, f, indent=2)
            print(f"Saved simulation metadata to: {meta_path}")

        except Exception as e:
            print(f"Failed to save simulation results: {e}")

    if EXAMPLE_TYPE in ["dw", "lj"]:
        for name, (particles, weights) in list(results.items()):
            if name == "Analytical Reference":
                continue
            potentials = -jax.vmap(example.log_q0_density)(particles)
            valid_mask = potentials < 100
            particles = particles[valid_mask]
            weights = weights[valid_mask]
            results[name] = (particles, weights)
            print(f"{name}: Removed {config.simulation_config.n_particles - len(particles)} particles with large energy")

    evaluator = EvaluationManager(
        example,
        config.experiment_config,
        seed=seed,
    )
    all_metrics, reference_nll = evaluator.evaluate_all_methods(results)

    col_widths = [25, 15, 15, 15]
    total_width = sum(col_widths) + len(col_widths) - 1
    sep_line = "=" * total_width
    dash_line = "-" * total_width
    print(sep_line)
    print("EVALUATION RESULTS")
    print(sep_line)
    print(f"{'Method':<{col_widths[0]}} {'NLL diff':<{col_widths[1]}} {'MMD':<{col_widths[2]}} {'SWD':<{col_widths[3]}}")
    print(dash_line)

    if all_metrics:
        best_nll_diff = min((abs(m["nll_diff"]) for m in all_metrics.values()))
        best_mmd = min(m["mmd"] for m in all_metrics.values())
        best_swd = min(m["swd"] for m in all_metrics.values())
        for method_name, metrics in all_metrics.items():
            nll_diff_str = f"{metrics['nll_diff']:.4f}"
            nll_diff_marker = "*" if np.isclose(abs(metrics["nll_diff"]), best_nll_diff, rtol=1e-10) else ""
            mmd_str = f"{metrics['mmd']:.4e}"
            mmd_marker = "*" if np.isclose(metrics["mmd"], best_mmd, rtol=1e-10) else ""
            swd_str = f"{metrics['swd']:.4e}"
            swd_marker = "*" if np.isclose(metrics["swd"], best_swd, rtol=1e-10) else ""
            print(
                f"{method_name:<{col_widths[0]}} {nll_diff_str + nll_diff_marker:<{col_widths[1]}} "
                f"{mmd_str + mmd_marker:<{col_widths[2]}} {swd_str + swd_marker:<{col_widths[3]}}"
            )

    print("\n" + "=" * (total_width - 10))
    print("MOMENT STATISTICS")
    print("=" * (total_width - 10))
    print(f"{'Method':<{col_widths[0]}} {'Mean L2':<{col_widths[1]}} {'Cov Frobenius':<{col_widths[2]}}")
    print("-" * (col_widths[0] + col_widths[1] + col_widths[2] + 2))

    if all_metrics:
        best_mean_l2 = min(m["mean_l2"] for m in all_metrics.values())
        best_cov_frobenius = min(m["cov_frobenius"] for m in all_metrics.values())
        for method_name, metrics in all_metrics.items():
            mean_str = f"{metrics['mean_l2']:.6f}"
            mean_marker = "*" if np.isclose(metrics["mean_l2"], best_mean_l2, rtol=1e-10) else ""
            cov_str = f"{metrics['cov_frobenius']:.6f}"
            cov_marker = "*" if np.isclose(metrics["cov_frobenius"], best_cov_frobenius, rtol=1e-10) else ""
            print(f"{method_name:<{col_widths[0]}} {mean_str + mean_marker:<{col_widths[1]}} {cov_str + cov_marker:<{col_widths[2]}}")
    print(sep_line)

    if EXAMPLE_TYPE in ["dw", "lj"]:
        try:
            analytical_samples = results["Analytical Reference"][0]
            analytical_potentials = -jax.vmap(example.log_q0_density)(analytical_samples)
            valid_mask = jnp.isfinite(analytical_potentials) & (analytical_potentials < 100)
            analytical_samples = analytical_samples[valid_mask]
            analytical_potentials = analytical_potentials[valid_mask]
            print(
                f"Reference: Removed {len(results['Analytical Reference'][0]) - len(analytical_samples)} invalid particles"
            )

            analytical_distances = jax.vmap(_get_distances_for_sample)(analytical_samples).ravel()

            method_names = [name for name in strategies.keys() if name in results]
            rdf_wdists = {}
            energy_wdists = {}
            for name in method_names:
                particles, _ = results[name]
                particles_distances = jax.vmap(_get_distances_for_sample)(particles).ravel()
                rdf_wdists[name] = float(
                    calculate_empirical_wasserstein(analytical_distances, particles_distances)
                )
                potentials = -jax.vmap(example.log_q0_density)(particles)
                energy_wdists[name] = float(
                    calculate_empirical_wasserstein(analytical_potentials, potentials)
                )

            col_widths = [25, 22, 22]
            total_width = sum(col_widths) + len(col_widths) - 1
            sep_line = "=" * total_width
            dash_line = "-" * total_width
            print(sep_line)
            print("RDF/Energy Wasserstein Distances")
            print(sep_line)
            print(f"{'Method':<{col_widths[0]}} {'RDF W-dist':<{col_widths[1]}} {'Energy W-dist':<{col_widths[2]}}")
            print(dash_line)

            if rdf_wdists and energy_wdists:
                best_rdf = min(rdf_wdists.values())
                best_energy = min(energy_wdists.values())
                for name in method_names:
                    rdf_str = f"{rdf_wdists[name]:.6f}"
                    rdf_mark = "*" if np.isclose(rdf_wdists[name], best_rdf, rtol=1e-10) else ""
                    en_str = f"{energy_wdists[name]:.6f}"
                    en_mark = "*" if np.isclose(energy_wdists[name], best_energy, rtol=1e-10) else ""
                    print(
                        f"{name:<{col_widths[0]}} {rdf_str + rdf_mark:<{col_widths[1]}} {en_str + en_mark:<{col_widths[2]}}"
                    )
            print(sep_line)
        except Exception as e:
            print(f"RDF/energy diagnostics skipped due to error: {e}")


if __name__ == "__main__":
    main()
