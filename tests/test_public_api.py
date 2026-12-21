from rcpt import controller
from rcpt import calibration, fitting, proposals, validation


def test_organized_imports_are_identity_preserving() -> None:
    assert fitting.ProposalFit is controller.ProposalFit
    assert fitting.fit_weighted_vcg is controller.fit_weighted_vcg
    assert fitting.weighted_residual_variance is controller.weighted_residual_variance
    assert calibration.ControlDecision is controller.ControlDecision
    assert calibration.RCPTRiskCalibration is controller.RCPTRiskCalibration
    assert calibration.DirectCVCalibration is controller.DirectCVCalibration
    assert validation.weighted_deletion_loo_diagnostics is controller.weighted_deletion_loo_diagnostics
    assert validation.weighted_deletion_loo_residuals is controller.weighted_deletion_loo_residuals
    assert proposals.AnchorProposal is controller.AnchorProposal
    assert proposals.VCGProposal is controller.VCGProposal
    assert proposals.apply_common_ancestry is controller.apply_common_ancestry
