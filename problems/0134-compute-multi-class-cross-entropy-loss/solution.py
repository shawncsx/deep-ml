import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    probs = np.clip(np.asarray(predicted_probs, dtype=float), epsilon, 1.0 - epsilon)
    labels = np.asarray(true_labels)
    return float(-np.sum(labels * np.log(probs)) / labels.shape[0])