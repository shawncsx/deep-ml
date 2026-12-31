import numpy as np


def dense_backward(a_prev: np.ndarray, W: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    a_prev = np.asarray(a_prev, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.asarray(y, dtype=float)

    z = W @ a_prev + b
    a = 1.0 / (1.0 + np.exp(-z))

    dC_dz = 2.0 * (a - y) * a * (1.0 - a)
    dW = np.outer(dC_dz, a_prev)
    db = dC_dz
    da_prev = W.T @ dC_dz

    return {
        'dW': dW.tolist(),
        'db': db.tolist(),
        'da_prev': da_prev.tolist(),
    }
