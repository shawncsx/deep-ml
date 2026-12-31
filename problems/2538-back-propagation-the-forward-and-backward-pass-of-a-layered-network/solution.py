import numpy as np


def backprop_gradients(W, n_inputs, n_outputs, X, D):
    """计算所有样本（case）上的总误差 E，以及 E 对每个权重的总梯度 grad。"""
    W = np.asarray(W, dtype=float)           # 只读取 W，不做任何修改
    X = np.asarray(X, dtype=float)
    D = np.asarray(D, dtype=float)

    N = W.shape[0]                           # 单元总数，编号 0 ~ N-1
    first_hidden = n_inputs + 1              # 第一个非 bias、非输入的单元编号
    output_start = N - n_outputs             # 最后 n_outputs 个单元是输出单元

    E_total = 0.0                            # 跨样本累加的总误差
    G_total = np.zeros((N, N), dtype=float)  # 跨样本累加的总梯度矩阵

    for c in range(X.shape[0]):              # 逐样本前向传播 + 反向传播
        y = np.zeros(N, dtype=float)         # y[j] 表示单元 j 的状态（激活后的输出）
        y[0] = 1.0                           # 单元 0 是 bias 单元，状态恒为 1
        y[1:n_inputs + 1] = X[c]             # 单元 1 ~ n_inputs 是输入单元，由 X[c] 赋值

        # 1) 前向传播：按下标递增顺序计算其余每个单元（隐藏单元和输出单元）
        for j in range(first_hidden, N):
            x_j = np.dot(y[:j], W[j, :j])    # 总输入 x_j = sum_{i<j} y_i * w_ji
            y[j] = 1.0 / (1.0 + np.exp(-x_j))  # logistic 激活：y_j = 1 / (1 + e^{-x_j})

        # 2) 累加总误差：E = sum_c sum_outputs 0.5 * (y - d)^2
        targets = D[c]                       # 本样本的目标输出（按输出单元顺序）
        E_total += 0.5 * np.sum((y[output_start:] - targets) ** 2)

        # 3) 反向传播：dEdx[j] 存 ∂E/∂x_j（误差对单元 j 总输入的导数）
        dEdx = np.zeros(N, dtype=float)
        # 下标递减遍历所有非 bias、非输入单元（下游单元的下标一定大于上游单元）
        for j in range(N - 1, first_hidden - 1, -1):
            if j >= output_start:
                # 输出单元：∂E/∂y_j = y_j - d_j，再乘 logistic 导数 y_j*(1-y_j)
                d_j = targets[j - output_start]
                dEdx[j] = (y[j] - d_j) * y[j] * (1.0 - y[j])
            else:
                # 隐藏单元：先把所有下游单元传来的梯度按权重汇总：∂E/∂y_j = sum_k (∂E/∂x_k) * w_kj
                dEdy = np.dot(dEdx[j + 1:], W[j + 1:, j])
                # 再乘自己的 logistic 导数：∂E/∂x_j = (∂E/∂y_j) * y_j*(1-y_j)
                dEdx[j] = dEdy * y[j] * (1.0 - y[j])

        # 4) 本样本对每条入边权重的梯度贡献：∂E/∂w_ji = (∂E/∂x_j) * y_i
        #    只填非 bias、非输入单元 j 的 i < j 位置（包括权重本身为 0 的位置），其余保持 0.0
        for j in range(first_hidden, N):
            G_total[j, :j] += dEdx[j] * y[:j]

    # 不 round，返回 Python 原生 float 和嵌套 list
    return {"E": float(E_total), "grad": G_total.tolist()}
