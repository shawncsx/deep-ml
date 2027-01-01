import torch
import math

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10) -> torch.Tensor:
    """
    Implements Adam optimization algorithm using PyTorch's built-in optimizer.

    Args:
        f: The objective function to be optimized
        grad: A function that computes the gradient (unused; autograd is used instead)
        x0: Initial parameter values (torch.Tensor)
        learning_rate: The step size (default: 0.001)
        beta1: Exponential decay rate for the first moment estimates (default: 0.9)
        beta2: Exponential decay rate for the second moment estimates (default: 0.999)
        epsilon: A small constant for numerical stability (default: 1e-8)
        num_iterations: Number of iterations to run the optimizer (default: 10)

    Returns:
        torch.Tensor: Optimized parameters
    """
    # Your code here
    m = 0  # 一阶矩（动量）初始值
    v = 0  # 二阶矩（梯度平方的累积）初始值
    for t in range(num_iterations):
        g = grad(x0)  # 计算当前参数处的梯度（原代码误把函数 grad 当作数值使用）
        m = beta1 * m + (1-beta1) * g  # 更新一阶矩估计
        v = beta2 * v + (1-beta2) * g**2  # 更新二阶矩估计
        m_ = m / (1-beta1**(t+1))  # 一阶矩偏差修正，t 从 0 开始故指数为 t+1
        v_ = v / (1-beta2**(t+1))  # 二阶矩偏差修正
        x0 = x0 - learning_rate * m_ / (torch.sqrt(v_)+epsilon)  # 用 torch.sqrt 替代未导入的 sqrt
    return x0