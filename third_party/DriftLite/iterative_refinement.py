from tqdm import tqdm
from simulation import run_controlled_backward_diffusion

def run_iterative_refinement(
    example,
    strategy,
    schedule,
    simulation_config,
    iteration_config,
    *,
    random_seed: int = 42,
    resampling=True,
    resampling_mode: str = 'ess',
    ess_threshold: float = 0.9,
    resampling_method: str = 'systematic',
    resampling_period: int = 100,
    eval_batch_size=None,
    progress_mode: str = 'tqdm',
    progress_interval: int = 50,
):
    """
    Runs the iterative refinement procedure with restarts.
    """
    K_outer = iteration_config.K_outer
    momentum = iteration_config.momentum
    
    print(f"Running iterative refinement with {K_outer} outer iterations...")
    print(f"   Strategy: {strategy.display_name}")
    
    cumulative_theta_path = {}
    all_variance_histories = {}
    all_particle_histories = {}
    all_weight_histories = {}
    all_ess_histories = {}
    
    for j_outer in tqdm(range(K_outer), desc="Outer Iteration", position=0):
        is_final_iteration = (j_outer == K_outer - 1)
        simulation_config.allow_early_stop = iteration_config.allow_early_stop and not is_final_iteration
        
        particles, weights, variance_history, theta_path, stopped_early, stop_time, ess_history, _ = run_controlled_backward_diffusion(
            example=example,
            strategy=strategy,
            schedule=schedule,
            simulation_config=simulation_config,
            previous_theta_path=cumulative_theta_path,
            random_seed=random_seed + j_outer,
            ess_threshold=ess_threshold,
            resampling=resampling,
            resampling_method=resampling_method,
            resampling_mode=resampling_mode,
            resampling_period=resampling_period,
            eval_batch_size=eval_batch_size,
            progress_mode=progress_mode,
            progress_interval=progress_interval,
        )
        
        iteration_key = f'Iter. {j_outer + 1}'
        all_variance_histories[iteration_key] = variance_history
        all_particle_histories[iteration_key] = particles
        all_weight_histories[iteration_key] = weights
        all_ess_histories[iteration_key] = ess_history
        
        for t, theta in theta_path.items():
            if t in cumulative_theta_path:
                cumulative_theta_path[t] = cumulative_theta_path[t] + theta * (1.0 - momentum)
            else:
                cumulative_theta_path[t] = theta * (1.0 - momentum)

        if stopped_early and not is_final_iteration:
            print(f"    Early stop at t={stop_time:.2f} due to low ESS. Restarting simulation.")
            print(f"    Learned control refinement up to {len(theta_path)} time steps.")
        elif is_final_iteration:
            print("   Final iteration completed successfully!")
            break
        else:
            print("   Iteration completed. Proceeding to next refinement iteration.")
        print()
            
    print("Iterative refinement completed!")
    return all_particle_histories, all_weight_histories, all_variance_histories, all_ess_histories 