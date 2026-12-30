import torch

def empirical_pmf(samples: torch.Tensor) -> list:
    """
    Given a 1D tensor of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    values = samples.tolist() if isinstance(samples, torch.Tensor) else list(samples)
    if not values:
        return []
    counts = {}
    for v in values:
        v = int(v)
        counts[v] = counts.get(v, 0) + 1
    n = len(values)
    return [(v, counts[v] / n) for v in sorted(counts)]
