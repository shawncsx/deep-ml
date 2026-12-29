import torch

def compute_norm(arr: torch.Tensor, norm_type: str) -> float:
    if norm_type == "frobenius":
        if arr.ndim != 2:
            raise ValueError("Frobenius norm requires a 2D array")
        return float(torch.sqrt(torch.sum(arr * arr)).item())
    elif norm_type == "l1":
        return float(torch.sum(torch.abs(arr)).item())
    elif norm_type == "l2":
        return float(torch.sqrt(torch.sum(arr * arr)).item())
    elif norm_type == "linf":
        return float(torch.max(torch.abs(arr)).item())
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")
