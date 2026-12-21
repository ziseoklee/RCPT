from .distribution_distances import eot
from .mmd import linear_mmd2, mix_rbf_mmd2, poly_mmd2
from .optimal_transport import wasserstein
import ot as pot
import numpy as np

def compute_sample_based_metrics(a, b):
    w1 = wasserstein(a.double(), b.double(), power=1)
    w2 = wasserstein(a.double(), b.double(), power=2)
    mmd_rbf = mix_rbf_mmd2(a, b, sigma_list=10 ** np.linspace(-2, 0, 10)).item()

    # Both distributions must use bounds defined from their union.  Using
    # generated-sample-only bounds can exclude every target point at small N,
    # producing a divide-by-zero and a misleading null TV estimate.
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    joined = np.concatenate([a_np, b_np], axis=0)
    low = joined.min(axis=0)
    high = joined.max(axis=0)
    span = np.maximum(high - low, 1e-8)
    low = low - 1e-6 * span
    high = high + 1e-6 * span
    x_edges = np.linspace(low[0], high[0], 201)
    y_edges = np.linspace(low[1], high[1], 201)
    H_a, _, _ = np.histogram2d(a_np[:, 0], a_np[:, 1], bins=(x_edges, y_edges))
    H_b, _, _ = np.histogram2d(b_np[:, 0], b_np[:, 1], bins=(x_edges, y_edges))
    total_var = 0.5 * np.abs(H_a / H_a.sum() - H_b / H_b.sum()).sum()

    return w1, w2, mmd_rbf, total_var
    
def compute_sample_based_metrics_1d(a, b):
    w1 = wasserstein(a.double(), b.double(), power=1)
    w2 = wasserstein(a.double(), b.double(), power=2)
    mmd_rbf = mix_rbf_mmd2(a, b, sigma_list=10 ** np.linspace(-2, 0, 10)).item()

    return w1, w2, mmd_rbf
    
