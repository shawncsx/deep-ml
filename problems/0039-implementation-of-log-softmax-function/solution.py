import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    scores = torch.tensor(scores)
    max_val = torch.max(scores)
    cut = scores - max_val
    cut = torch.exp(cut)
    sum = torch.log(torch.sum(cut))
    return scores - max_val - sum
