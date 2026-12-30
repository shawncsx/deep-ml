import torch
import math

def descriptive_statistics(data) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset using PyTorch.
    """
    x = torch.as_tensor(data, dtype=torch.float64).flatten()
    n = x.numel()
    xs = torch.sort(x).values

    mean_val = x.mean().item()
    median_val = xs[n // 2].item() if n % 2 == 1 else ((xs[n // 2 - 1] + xs[n // 2]) / 2).item()

    vals, counts = torch.unique(x, return_counts=True)
    mode_val = int(vals[counts == counts.max()].min().item())

    var_val = x.var(unbiased=False).item()
    std_val = math.sqrt(var_val)

    def percentile(q):
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return (xs[lo] * (1 - frac) + xs[hi] * frac).item()

    p25 = percentile(0.25)
    p50 = percentile(0.50)
    p75 = percentile(0.75)

    return {
        'mean': float(mean_val),
        'median': float(median_val),
        'mode': mode_val,
        'variance': float(var_val),
        'standard_deviation': float(std_val),
        '25th_percentile': float(p25),
        '50th_percentile': float(p50),
        '75th_percentile': float(p75),
        'interquartile_range': float(p75 - p25),
    }