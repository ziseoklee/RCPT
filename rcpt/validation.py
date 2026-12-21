"""Out-of-fit diagnostics used by RCPT calibration rules."""

from .controller import (
    weighted_deletion_loo_diagnostics,
    weighted_deletion_loo_residuals,
    weighted_deletion_loo_scalar_predictions,
    weighted_loo_sandwich_penalty,
)

__all__ = [
    "weighted_deletion_loo_diagnostics",
    "weighted_deletion_loo_residuals",
    "weighted_deletion_loo_scalar_predictions",
    "weighted_loo_sandwich_penalty",
]
