"""Frozen candidate proposals and optimizer-agnostic scalar authorization."""

from .authorization import (
    ALPHA_GRID,
    AuthorizationDecision,
    direct_deletion_loo_alpha,
    paired_excess_risk,
    split_point_authorization,
    split_studentized_authorization,
)
from .candidates import (
    ECGCandidate,
    SVGDCandidate,
    VCGCandidate,
    fit_ecg_candidate,
    fit_svgd_candidate,
    fit_vcg_candidate,
)

__all__ = [
    "ALPHA_GRID",
    "AuthorizationDecision",
    "ECGCandidate",
    "SVGDCandidate",
    "VCGCandidate",
    "direct_deletion_loo_alpha",
    "fit_ecg_candidate",
    "fit_svgd_candidate",
    "fit_vcg_candidate",
    "paired_excess_risk",
    "split_point_authorization",
    "split_studentized_authorization",
]
