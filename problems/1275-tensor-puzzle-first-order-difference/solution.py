import torch

def diff(a: torch.Tensor) -> torch.Tensor:
    """First-order difference; out[0]=a[0], out[i]=a[i]-a[i-1] (no torch.diff)."""
    return torch.cat((a[:1], a[1:] - a[:-1]))
