"""Exact binary restriction of the existing structured RCPT surrogate.

Experimental comparator only; does not replace RCPTRiskCalibration.
"""
from .controller import RCPTRiskCalibration, _decision


class StructuredBinaryCalibration(RCPTRiskCalibration):
    def apply(self, fit, *, coefficient_clip=None):
        continuous = super().apply(fit, coefficient_clip=None)
        alpha = (continuous.empirical_gain > 2*continuous.P_hat + self.alpha_epsilon).to(fit.coefficients)
        self.last_continuous = continuous
        return _decision(fit, alpha*fit.coefficients, alpha=alpha,
            H_hat=continuous.H_hat, P_hat=continuous.P_hat,
            empirical_gain=continuous.empirical_gain, loo_residual=continuous.loo_residual,
            max_leverage=continuous.max_leverage, coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance, loo_method='structured_binary_eq11',
            force_fallback='numerical_fallback' in continuous.loo_method)
