import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from Bio.PDB.PDBParser import PDBParser
from diffsbdd.lightning_modules import LigandPocketDDPM
from diffsbdd.utils import get_pocket_from_ligand, num_nodes_to_batch_mask
from jaxtyping import Float, Int
from rdkit import Chem
from torch_scatter import scatter_add, scatter_mean

from experts import PRETRAINED_MODEL_DIR
from experts.base_expert import MoEExpertABC
from utils.logging_utils import redirect_output_to_logger

DIFFSBDD_SOURCE_DIR = PRETRAINED_MODEL_DIR / "DiffSBDD"
DIFFSBDD_CKPT_PATH = DIFFSBDD_SOURCE_DIR / "checkpoints" / "crossdocked_fullatom_cond.ckpt"

PathLike = Path | str


logger = logging.getLogger(__name__)


def project_diffsbdd_translation_gauge(
    ddpm,
    x_lig: torch.Tensor,
    x_pocket: torch.Tensor,
    lig_mask: torch.Tensor,
    pocket_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Project decoded coordinates onto DiffSBDD's translation gauge.

    Conditional DiffSBDD defines ligand coordinates on the zero-center
    subspace.  Floating-point integration can leave a small residual that is
    physically only a global translation but used to trip the upstream hard
    assertion.  Applying the model's own projection unconditionally preserves
    ligand-pocket relative geometry and makes the gauge constraint explicit.
    """
    scale = max(float(x_lig.abs().max().item()), torch.finfo(x_lig.dtype).eps)
    residual = float(scatter_add(x_lig, lig_mask, dim=0).abs().max().item())
    relative_error = residual / scale
    projected_lig, projected_pocket = ddpm.remove_mean_batch(
        x_lig,
        x_pocket,
        lig_mask,
        pocket_mask,
    )
    return projected_lig, projected_pocket, relative_error


@dataclass
class DiffSBDDInferenceContext:
    model: LigandPocketDDPM
    num_samples: int
    lig_mask: torch.Tensor
    pocket: dict[str, torch.Tensor]
    pocket_com_before: torch.Tensor
    device: str
    z: Float[torch.Tensor, "B data"]
    xh_pocket: torch.Tensor
    data_shape: tuple[int, ...]


class DiffSBDDExpert(MoEExpertABC):
    """
    Expert class for DiffSBDD (DiffSBDD: Structure-based Drug Design with Equivariant Diffusion Models, Nature Computational Science 2024).

    Reference code: https://github.com/arneschneuing/DiffSBDD
    """

    device: str
    model: LigandPocketDDPM
    model_config: None
    _inference_context: DiffSBDDInferenceContext

    def __init__(self, device: str, model: LigandPocketDDPM, model_config: None = None):
        super().__init__()
        self.device = device
        self.model = model.to(self.device)
        self.model_config = model_config

    @classmethod
    def from_pretrained(cls, device: str):
        logger.info(f"Loading DiffSBDD expert from pretrained model at {DIFFSBDD_CKPT_PATH}")

        with redirect_output_to_logger(logger):
            model = LigandPocketDDPM.load_from_checkpoint(DIFFSBDD_CKPT_PATH, map_location=device, weights_only=False)
        model.to(device)
        model.eval()

        n_params = sum(p.numel() for p in model.parameters())
        logger.info("DiffSBDD model loaded with %d parameters", n_params)

        instance = cls(device=device, model=model)
        return instance

    def prepare_data(
        self,
        batch_size: int,
        num_nodes: int,
        protein_pocket_pdb_path: PathLike,
        reference_ligand_mol: Chem.Mol,
    ):
        # Implementation for preparing data specific to DiffSBDD
        protein_pocket_pdb_path = Path(protein_pocket_pdb_path)
        parser = PDBParser(QUIET=True)
        protein_pocket_structure = parser.get_structure("", str(protein_pocket_pdb_path))[0]  # type: ignore
        residues = get_pocket_from_ligand(protein_pocket_structure, reference_ligand_mol)

        pocket = self.model.prepare_pocket(residues, repeats=batch_size)
        pocket: dict[str, torch.Tensor] = self.model.ddpm.normalize(pocket=pocket)[1]  # type: ignore
        pocket_com_before = scatter_mean(pocket["x"], pocket["mask"], dim=0)
        xh0_pocket = torch.cat([pocket["x"], pocket["one_hot"]], dim=1)
        mu_lig_x = scatter_mean(pocket["x"], pocket["mask"], dim=0)
        mu_lig_h = torch.zeros((batch_size, self.model.ddpm.atom_nf), device=self.device)

        lig_mask = num_nodes_to_batch_mask(batch_size, num_nodes, device=self.device)
        mu_lig = torch.cat([mu_lig_x, mu_lig_h], dim=1)[lig_mask]
        sigma = torch.ones_like(pocket["size"]).unsqueeze(1)

        z_lig, xh_pocket = self.model.ddpm.sample_normal_zero_com(mu_lig, xh0_pocket, sigma, lig_mask, pocket["mask"])
        data_shape = z_lig.shape
        z_lig = z_lig.reshape(batch_size, -1)

        prepared_data = {
            "model": self.model,  # todo; remove this later
            "num_samples": batch_size,  # todo; remove this later
            "lig_mask": lig_mask,
            "pocket": pocket,
            "pocket_com_before": pocket_com_before,
            "device": self.device,  # todo; remove this later
            "z": z_lig,
            "xh_pocket": xh_pocket,
            "data_shape": data_shape,
        }
        # Store the prepared data for inference
        self._inference_context = DiffSBDDInferenceContext(**prepared_data)  # type: ignore
        return prepared_data

    def score(
        self,
        t: Float[torch.Tensor, "B 1"],
        x: Float[torch.Tensor, "B data"],
    ) -> Float[torch.Tensor, "B data"]:
        # Implementation for scoring using the DiffSBDD expert
        model = self.model
        lig_mask = self._inference_context.lig_mask
        pocket = self._inference_context.pocket
        xh_pocket = self._inference_context.xh_pocket
        data_shape = self._inference_context.data_shape
        batch_size = x.shape[0]
        curr_shape = x.shape

        x = x.reshape(data_shape)
        num_timesteps = model.T

        i = (num_timesteps * t).int().clamp(1, num_timesteps - 1)[0].item()

        t_array = torch.full((batch_size, 1), fill_value=i, device=self.device)
        t_array = t_array / num_timesteps

        gamma_t = model.ddpm.gamma(t_array)
        sigma_t = model.ddpm.sigma(gamma_t, target_tensor=x)

        eps_t_lig, _ = model.ddpm.dynamics(x, xh_pocket, t_array, lig_mask, pocket["mask"])
        score = -eps_t_lig / sigma_t[lig_mask]

        return score.reshape(curr_shape)

    def interleave(
        self,
        x: Float[torch.Tensor, "B data"],
        choices: Int[np.ndarray, "B"],  # noqa: F821
        mask: torch.Tensor,
    ) -> Float[torch.Tensor, "B data"]:
        """
        Keep DiffSBDD conditioning in the ligand-centered frame after resampling.

        This updates the pocket context to follow the resampled ligand particles
        and re-centers the DiffSBDD ligand coordinates so each ligand COM stays
        at zero, with the pocket shifted by the same translation.
        """
        lig_mask = self._inference_context.lig_mask
        pocket = self._inference_context.pocket
        xh_pocket = self._inference_context.xh_pocket
        data_shape = self._inference_context.data_shape
        batch_size = x.shape[0]

        xh_pocket = xh_pocket.view(batch_size, -1, xh_pocket.shape[-1])[choices].reshape(xh_pocket.shape)
        self._inference_context.xh_pocket = xh_pocket

        x_clone = x.clone().detach()
        x = x[..., mask]
        curr_shape = x.shape
        x = x.reshape(data_shape)

        x[..., : self.model.ddpm.n_dims], xh_pocket[..., : self.model.ddpm.n_dims] = self.model.ddpm.remove_mean_batch(
            x[..., : self.model.ddpm.n_dims],
            xh_pocket[..., : self.model.ddpm.n_dims],
            lig_mask,  # type: ignore
            pocket["mask"],
        )
        self.model.ddpm.assert_mean_zero_with_mask(x[:, : self.model.ddpm.n_dims], lig_mask)

        x_clone[..., mask] = x.reshape(curr_shape)
        return x_clone

    def decode_mu_xh_given_z0(
        self,
        z0_lig: Float[torch.Tensor, "B data"],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode z0 with the DiffSBDD posterior mean, without final Gaussian sampling."""
        model = self.model
        lig_mask = self._inference_context.lig_mask
        pocket = self._inference_context.pocket
        xh_pocket = self._inference_context.xh_pocket
        batch_size = self._inference_context.num_samples

        t_zeros = torch.zeros(size=(batch_size, 1), device=z0_lig.device)
        gamma_0 = model.ddpm.gamma(t_zeros)
        net_out_lig, _ = model.ddpm.dynamics(z0_lig, xh_pocket, t_zeros, lig_mask, pocket["mask"])
        mu_xh_lig = model.ddpm.compute_x_pred(net_out_lig, z0_lig, gamma_0, lig_mask)

        x_lig, h_lig = model.ddpm.unnormalize(mu_xh_lig[..., : model.ddpm.n_dims], z0_lig[..., model.ddpm.n_dims :])
        x_pocket, h_pocket = model.ddpm.unnormalize(
            xh_pocket[..., : model.ddpm.n_dims],
            xh_pocket[..., model.ddpm.n_dims :],
        )

        return x_lig, h_lig, x_pocket, h_pocket

    def postprocess(
        self,
        x: Float[torch.Tensor, "B data"],
        mask: torch.Tensor,
    ) -> Float[torch.Tensor, "B data"]:
        """Decode and restore the DiffSBDD portion while preserving the full MoE tensor shape."""
        model = self.model
        lig_mask = self._inference_context.lig_mask
        pocket = self._inference_context.pocket
        pocket_com_before = self._inference_context.pocket_com_before
        data_shape = self._inference_context.data_shape

        x_clone = x.clone().detach()
        curr_shape = x_clone[..., mask].shape
        z0_lig = x_clone[..., mask].reshape(data_shape)
        x_lig, h_lig, x_pocket, h_pocket = self.decode_mu_xh_given_z0(z0_lig)

        x_lig, x_pocket, relative_cog_error = project_diffsbdd_translation_gauge(
            model.ddpm,
            x_lig,
            x_pocket,
            lig_mask,  # type: ignore[arg-type]
            pocket["mask"],
        )
        if relative_cog_error > 1e-3:
            logger.warning(
                "Decoded DiffSBDD translation-gauge residual %.6g was projected out.",
                relative_cog_error,
            )
        model.ddpm.assert_mean_zero_with_mask(x_lig, lig_mask)

        xh_lig = torch.cat([x_lig, h_lig], dim=1)
        xh_pocket = torch.cat([x_pocket, h_pocket], dim=1)

        pocket_com_after = scatter_mean(xh_pocket[:, : model.x_dims], pocket["mask"], dim=0)
        xh_pocket[:, : model.x_dims] += (pocket_com_before - pocket_com_after)[pocket["mask"]]
        xh_lig[:, : model.x_dims] += (pocket_com_before - pocket_com_after)[lig_mask]

        x_clone[..., mask] = xh_lig.detach().reshape(curr_shape).to(x_clone.device)
        return x_clone
