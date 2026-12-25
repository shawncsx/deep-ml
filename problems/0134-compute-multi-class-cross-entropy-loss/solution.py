import torch

def compute_cross_entropy_loss(predicted_probs: torch.Tensor, true_labels: torch.Tensor, epsilon: float = 1e-15) -> float:
    probs = torch.clamp(predicted_probs, min=epsilon, max=1.0 - epsilon)
    labels = true_labels.to(probs.dtype)
    loss = -(labels * torch.log(probs)).sum() / labels.shape[0]
    return float(loss.item())