"""Stable public interface for weighted VCG proposal fitting.

The numerical implementation remains in :mod:`rcpt.controller` so the paper
reproduction path and historical imports execute identical code.
"""

from .controller import ProposalFit, fit_weighted_vcg, weighted_residual_variance

__all__ = [
    "ProposalFit",
    "fit_weighted_vcg",
    "weighted_residual_variance",
]
