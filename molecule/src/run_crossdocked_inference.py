import copy
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import fields, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import cast

import hydra
import hydra.core.hydra_config
import torch
from omegaconf import DictConfig, OmegaConf
from rdkit import Chem
from rdkit.Chem.rdchem import Mol
from tqdm import tqdm

from configs import config as _config_registry  # Noqa: F401
from configs.config_benchmark import CrossDocked2020BenchConfig
from configs.config_sampler import _BaseSamplerConfig
from configs.config_weight import _BaseWeightConfig
from inference.condition_sampling import SamplingCondition, sample_condition
from inference.sampling_runtime import aggregate_runtime_profiles, load_sampling_runtime, log_exponent_list
from sampling.ace_plus import aggregate_run_summaries
from sampling.resampling_diagnostics import aggregate_resampling_logs

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MAX_EDM_LIGAND_ATOMS = 29


def run_crossdocked_inference(cfg: DictConfig, output_dir: Path) -> None:
    benchmark_cfg = cast(CrossDocked2020BenchConfig, OmegaConf.to_object(cfg.benchmark))
    sampler_cfg = cast(_BaseSamplerConfig, OmegaConf.to_object(cfg.sampler))
    weight_cfg = cast(_BaseWeightConfig, OmegaConf.to_object(cfg.weight))

    data_root = Path(benchmark_cfg.data_root)
    protein_dir = data_root / "crossdocked_pocket10"
    processed_data_dir = data_root / "processed"
    save_root = Path(benchmark_cfg.save_dir)
    run_save_dir = _make_run_save_dir(save_root, sampler_cfg, weight_cfg)
    inference_save_dir = run_save_dir / "inference"

    logger.info("Hydra output directory: %s", output_dir)
    logger.info("CrossDocked2020 data root: %s", data_root)
    logger.info("CrossDocked2020 save root: %s", save_root)
    logger.info("CrossDocked2020 run save directory: %s", run_save_dir)
    logger.info("CrossDocked2020 inference save directory: %s", inference_save_dir)

    runtime = load_sampling_runtime(weight_cfg=weight_cfg, device=sampler_cfg.device)
    log_exponent_list(runtime.exponent_list)

    task_path_list = _load_task_paths(processed_data_dir)
    if benchmark_cfg.task_ids is not None:
        requested_ids = [int(task_id) for task_id in benchmark_cfg.task_ids]
        if not requested_ids:
            raise ValueError("benchmark.task_ids must be null or a non-empty list.")
        by_id = {int(path.stem): path for path in task_path_list}
        missing_ids = [task_id for task_id in requested_ids if task_id not in by_id]
        if missing_ids:
            raise ValueError(
                f"Requested CrossDocked task IDs are unavailable: {missing_ids}. "
                f"Available range contains {len(by_id)} processed tasks."
            )
        task_path_list = [by_id[task_id] for task_id in requested_ids]
    if benchmark_cfg.max_tasks is not None:
        if benchmark_cfg.max_tasks <= 0:
            raise ValueError(f"benchmark.max_tasks must be positive or null, got {benchmark_cfg.max_tasks}.")
        task_path_list = task_path_list[: benchmark_cfg.max_tasks]
    logger.info("Loaded %d CrossDocked2020 tasks from %s", len(task_path_list), processed_data_dir)

    inference_save_dir.mkdir(parents=True, exist_ok=False)
    requested_task_ids = [int(path.stem) for path in task_path_list]
    task_statuses: list[dict[str, object]] = []
    failed_units: list[str] = []
    for task_path in tqdm(task_path_list):
        task_status: dict[str, object] = {
            "task_id": int(task_path.stem),
            "expected_trials": int(benchmark_cfg.num_trials),
            "completed_trials": [],
            "failed_trials": [],
            "expected_particles_per_trial": int(sampler_cfg.batch_size),
        }
        task_statuses.append(task_status)
        logger.info("Start task id %s | total %d", task_path.stem, len(task_path_list))
        try:
            data = torch.load(task_path, weights_only=False)
        except Exception:
            logger.exception("Failed to load task data from %s", task_path)
            task_status["status"] = "task_load_failed"
            failed_units.append(f"task {task_path.stem}: load failed")
            continue

        try:
            pdb_path = protein_dir / data["protein_filename"]
            fragment = cast(Mol, data["scaffold"])
            ligand = cast(Mol, data["mol"])
            condition = SamplingCondition(
                protein_pocket_pdb_path=pdb_path,
                fragment=fragment,
                ref_ligand=ligand,
                condition_id=task_path.stem,
            )
        except Exception:
            logger.exception("Failed to prepare task %s", task_path.stem)
            task_status["status"] = "task_prepare_failed"
            failed_units.append(f"task {task_path.stem}: preparation failed")
            continue

        num_ligand_atoms = condition.ref_ligand.GetNumAtoms()
        if num_ligand_atoms > MAX_EDM_LIGAND_ATOMS:
            logger.warning(
                "Task %s skipped due to ligand having %d atoms, which exceeds the EDM limit of %d.",
                task_path.stem,
                num_ligand_atoms,
                MAX_EDM_LIGAND_ATOMS,
            )
            task_status["status"] = "unsupported_ligand_size"
            failed_units.append(
                f"task {task_path.stem}: ligand has {num_ligand_atoms} atoms "
                f"(limit {MAX_EDM_LIGAND_ATOMS})"
            )
            continue

        task_save_dir = inference_save_dir / task_path.stem
        if task_save_dir.exists():
            shutil.rmtree(task_save_dir)
        task_save_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Running inference for task %s with sampler %s and weight %s",
            task_path.stem,
            sampler_cfg.name,
            weight_cfg.name,
        )
        original_samples: list[Mol | None] = []
        replaced_samples: list[Mol | None] = []
        for trial_idx in range(benchmark_cfg.num_trials):
            logger.info("Trial %d for task %s", trial_idx, task_path.stem)
            trial_sampler_cfg = _sampler_cfg_with_seed(sampler_cfg, benchmark_cfg.seed + trial_idx)
            use_ace_plus = bool(getattr(trial_sampler_cfg, "use_ace_plus", False))
            log_resampling = bool(getattr(trial_sampler_cfg, "resampling_diagnostics", False))
            profile_runtime = bool(getattr(trial_sampler_cfg, "profile_runtime", False))
            trial_diagnostics_dir = task_save_dir / f"trial_{trial_idx:03d}_diagnostics"
            try:
                result = sample_condition(
                    condition=condition,
                    runtime=runtime,
                    sampler_cfg=trial_sampler_cfg,
                    save_dir=(
                        trial_diagnostics_dir
                        if (use_ace_plus or log_resampling or profile_runtime)
                        else None
                    ),
                )
            except Exception:
                logger.exception("Trial %d failed for task %s", trial_idx, task_path.stem)
                cast(list[int], task_status["failed_trials"]).append(trial_idx)
                failed_units.append(f"task {task_path.stem}: trial {trial_idx} failed")
                continue

            if len(result.samples) != sampler_cfg.batch_size:
                logger.error(
                    "Trial %d for task %s returned %d particle slots; expected %d.",
                    trial_idx,
                    task_path.stem,
                    len(result.samples),
                    sampler_cfg.batch_size,
                )
                cast(list[int], task_status["failed_trials"]).append(trial_idx)
                failed_units.append(
                    f"task {task_path.stem}: trial {trial_idx} returned "
                    f"{len(result.samples)}/{sampler_cfg.batch_size} slots"
                )
                continue
            original_samples.extend(result.original_samples)
            replaced_samples.extend(result.samples)
            cast(list[int], task_status["completed_trials"]).append(trial_idx)
            logger.info(
                "Topology-replaced samples in trial %d: %d/%d",
                trial_idx,
                sum(sample is not None for sample in result.samples),
                len(result.samples),
            )

        _write_molecule_samples(replaced_samples, task_save_dir)
        _write_molecule_samples(original_samples, task_save_dir, prefix="original_")
        task_status["num_particle_slots"] = len(replaced_samples)
        task_status["num_written_samples"] = sum(sample is not None for sample in replaced_samples)
        task_status["status"] = (
            "complete"
            if len(cast(list[int], task_status["completed_trials"])) == benchmark_cfg.num_trials
            and not cast(list[int], task_status["failed_trials"])
            else "failed"
        )

    completed_trial_count = sum(
        len(cast(list[int], task.get("completed_trials", [])))
        for task in task_statuses
    )
    if bool(getattr(sampler_cfg, "use_ace_plus", False)):
        condition_summaries = sorted(inference_save_dir.glob("*/trial_*_diagnostics/ace_plus_summary.json"))
        if len(condition_summaries) != completed_trial_count:
            failed_units.append(
                "ACE+ diagnostic summary count mismatch: "
                f"{len(condition_summaries)}/{completed_trial_count}"
            )
        try:
            aggregate_run_summaries(condition_summaries, run_save_dir / "ace_plus_summary.json")
            logger.info("Saved aggregate ACE+ benchmark summary to %s", run_save_dir / "ace_plus_summary.json")
        except Exception:
            logger.exception("Failed to aggregate ACE+ diagnostics.")
            failed_units.append("run-level ACE+ diagnostics aggregation failed")

    if bool(getattr(sampler_cfg, "resampling_diagnostics", False)):
        event_logs = sorted(inference_save_dir.glob("*/trial_*_diagnostics/resampling_events.csv"))
        if len(event_logs) != completed_trial_count:
            failed_units.append(
                "resampling event-log count mismatch: "
                f"{len(event_logs)}/{completed_trial_count}"
            )
        try:
            aggregate_resampling_logs(event_logs, run_save_dir)
            logger.info("Saved aggregate resampling event log and summary to %s", run_save_dir)
        except Exception:
            logger.exception("Failed to aggregate resampling diagnostics.")
            failed_units.append("run-level resampling diagnostics aggregation failed")

    if bool(getattr(sampler_cfg, "profile_runtime", False)):
        runtime_profiles = sorted(inference_save_dir.glob("*/trial_*_diagnostics/runtime_profile.json"))
        if len(runtime_profiles) != completed_trial_count:
            failed_units.append(
                "runtime-profile count mismatch: "
                f"{len(runtime_profiles)}/{completed_trial_count}"
            )
        try:
            aggregate_runtime_profiles(runtime_profiles, run_save_dir / "runtime_profile_summary.json")
            logger.info("Saved aggregate runtime profile to %s", run_save_dir / "runtime_profile_summary.json")
        except Exception:
            logger.exception("Failed to aggregate runtime profiles.")
            failed_units.append("run-level runtime-profile aggregation failed")

    manifest = {
        "schema_version": 1,
        "status": "failed" if failed_units else "complete",
        "requested_task_ids": requested_task_ids,
        "expected_trials_per_task": int(benchmark_cfg.num_trials),
        "expected_particles_per_trial": int(sampler_cfg.batch_size),
        "tasks": task_statuses,
        "failures": failed_units,
    }
    (run_save_dir / "inference_status.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    if failed_units:
        raise RuntimeError(
            "CrossDocked inference was incomplete; see "
            f"{run_save_dir / 'inference_status.json'}. Failures: "
            + "; ".join(failed_units)
        )
    logger.info("Done!")


def _load_task_paths(processed_data_dir: Path) -> list[Path]:
    if not processed_data_dir.exists():
        raise FileNotFoundError(f"CrossDocked2020 processed data directory does not exist: {processed_data_dir}")
    return sorted(processed_data_dir.glob("*.pt"), key=lambda path: int(path.stem))


def _sampler_cfg_with_seed(sampler_cfg: _BaseSamplerConfig, seed: int) -> _BaseSamplerConfig:
    if is_dataclass(sampler_cfg):
        return replace(sampler_cfg, seed=seed)

    sampler_cfg_copy = copy.copy(sampler_cfg)
    sampler_cfg_copy.seed = seed
    return sampler_cfg_copy


def _make_run_save_dir(
    save_root: Path,
    sampler_cfg: _BaseSamplerConfig,
    weight_cfg: _BaseWeightConfig,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{_sampler_slug(sampler_cfg)}__{_weight_slug(weight_cfg)}"
    run_save_dir = save_root / f"{prefix}_{timestamp}"

    suffix = 1
    while run_save_dir.exists():
        run_save_dir = save_root / f"{prefix}_{timestamp}_{suffix:02d}"
        suffix += 1
    return run_save_dir


def _sampler_slug(sampler_cfg: _BaseSamplerConfig) -> str:
    parts = [
        sampler_cfg.name,
        f"steps{_path_token(sampler_cfg.num_sampling_steps)}",
        f"ode{_path_token(sampler_cfg.ode_start_t)}",
        f"batch{_path_token(sampler_cfg.batch_size)}",
        "logq" if sampler_cfg.use_logq else "nologq",
        "resample" if sampler_cfg.do_resample else "noresample",
    ]
    return "_".join(parts)


def _weight_slug(weight_cfg: _BaseWeightConfig) -> str:
    parts = [weight_cfg.name]
    if is_dataclass(weight_cfg):
        for field in fields(weight_cfg):
            if not field.init:
                continue
            parts.append(f"{field.name}{_path_token(getattr(weight_cfg, field.name))}")
    return "_".join(parts)


def _path_token(value: object) -> str:
    if value is None:
        text = "none"
    elif isinstance(value, bool):
        text = str(value).lower()
    elif isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)

    text = text.replace("-", "m").replace(".", "p")
    return "".join(char if char.isalnum() or char in {"_", "-"} else "-" for char in text).strip("-")


def _write_molecule_samples(samples: Sequence[Mol | None], save_dir: Path, prefix: str = "") -> None:
    for idx, sample in enumerate(samples):
        if sample is None:
            continue

        output_path = save_dir / f"{prefix}{idx}.sdf"
        writer = None
        try:
            writer = Chem.SDWriter(str(output_path))
            writer.write(sample)
        except Exception:
            logger.exception("Failed to save molecule sample to %s", output_path)
        finally:
            if writer is not None:
                writer.close()


@hydra.main(config_path="configs", config_name="crossdocked_inference", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.get("output_dir") is not None:
        output_dir = Path(cfg.output_dir)
        logger.info("Using output directory specified in config: %s", output_dir)
    else:
        output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        logger.info("Output directory not specified in config. Using Hydra's default output directory.")

    run_crossdocked_inference(cfg, output_dir=output_dir)


if __name__ == "__main__":
    main()
