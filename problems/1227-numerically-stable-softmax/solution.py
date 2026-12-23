import torch

def softmax(t, dim):
    """Numerically stable softmax along dim."""
    m = t.max(dim=dim, keepdim=True).values
    e = (t - m).exp()
    return e / e.sum(dim=dim, keepdim=True)
