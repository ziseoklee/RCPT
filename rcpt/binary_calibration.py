"""Endpoint-only deletion-CV ablation; not an H/P hard selector or MH move."""
import torch
from .controller import DirectCVCalibration, _decision


class BinaryLOOCalibration(DirectCVCalibration):
    """Accept the full fitted direction iff its deletion loss beats Anchor.

    The parent computes the same renormalized, recentered deletion fits as
    continuous Direct LOO. Ties reject. Deployment retains the common guards.
    """

    def apply(self, fit, *, coefficient_clip=None):
        self.last_quadratic = None
        continuous = super().apply(fit, coefficient_clip=None)
        if self.last_quadratic is None:
            return continuous  # Parent's explicit numerical Anchor fallback.
        q = self.last_quadratic
        alpha = (q['loss_alpha_1'] < q['loss_alpha_0']).to(fit.coefficients)
        loss = torch.where(alpha.bool(), q['loss_alpha_1'], q['loss_alpha_0'])
        q['binary_alpha'] = alpha.detach()
        q['binary_loss_selected'] = loss.detach()
        return _decision(
            fit, alpha * fit.coefficients, alpha=alpha,
            H_hat=torch.clamp(q['loss_alpha_0']-loss, min=0),
            P_hat=loss, empirical_gain=continuous.empirical_gain,
            loo_residual=loss, max_leverage=continuous.max_leverage,
            coefficient_clip=coefficient_clip,
            tolerance=self.residual_tolerance, loo_method='binary_deletion_cv',
        )
