
import numpy as np
from scipy.stats import norm

def compute_sample_size(baseline_rate, mde, alpha=0.05, power=0.8):
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)

    pooled_std = np.sqrt(2 * baseline_rate * (1 - baseline_rate))
    n = ((z_alpha + z_beta) * pooled_std / mde) ** 2

    return int(np.ceil(n))
