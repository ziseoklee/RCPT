from pathlib import Path

import numpy as np
import torch

from configs.config_sampler import ACEPlusSamplerConfig
from inference.condition_sampling import save_terminal_particle_diagnostics


def test_terminal_particle_diagnostics_round_trip(tmp_path: Path) -> None:
    config = ACEPlusSamplerConfig(
        batch_size=4,
        apply_feynman_kac_correction=True,
        final_resample=False,
        resampling_strategy="ess_threshold_interval",
        resampling_step_interval=10,
        resampling_ess_threshold=0.25,
    )
    ligand_xh = torch.randn(4, 5, 7)
    logweight_trajectory = torch.randn(3, 4)
    choices = np.tile(np.arange(4), (2, 1))

    save_terminal_particle_diagnostics(
        tmp_path,
        ligand_xh=ligand_xh,
        logweight_trajectory=logweight_trajectory,
        choices=choices,
        sampler_cfg=config,
        condition_id="12",
    )

    payload = torch.load(
        tmp_path / "terminal_particles.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert payload["condition_id"] == "12"
    assert payload["final_resample"] is False
    assert payload["apply_feynman_kac_correction"] is True
    assert payload["ligand_xh"].shape == (4, 5, 7)
    assert payload["terminal_log_weights"].shape == (4,)
    assert payload["resampling_choices"].dtype == torch.int64
