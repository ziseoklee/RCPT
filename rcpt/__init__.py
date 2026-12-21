"""Shared, repository-level RCPT controller, registry, and I/O helpers."""

from .controller import (
    AnchorProposal,
    DirectCVCalibration,
    FixedShrinkage,
    HardSelector,
    NoCalibration,
    RCPTRiskCalibration,
    RegularizedDirectCalibration,
    VCGProposal,
    apply_common_ancestry,
    fit_weighted_vcg,
    weighted_deletion_loo_diagnostics,
    weighted_deletion_loo_residuals,
    weighted_deletion_loo_scalar_predictions,
    weighted_loo_sandwich_penalty,
)
from .methods import METHOD_ORDER, METHOD_REGISTRY, MethodSpec, canonical_display_name, get_method

__all__ = [
    "AnchorProposal",
    "DirectCVCalibration",
    "FixedShrinkage",
    "HardSelector",
    "METHOD_ORDER",
    "METHOD_REGISTRY",
    "MethodSpec",
    "NoCalibration",
    "RCPTRiskCalibration",
    "RegularizedDirectCalibration",
    "VCGProposal",
    "apply_common_ancestry",
    "canonical_display_name",
    "fit_weighted_vcg",
    "get_method",
    "weighted_deletion_loo_diagnostics",
    "weighted_deletion_loo_residuals",
    "weighted_deletion_loo_scalar_predictions",
    "weighted_loo_sandwich_penalty",
]
