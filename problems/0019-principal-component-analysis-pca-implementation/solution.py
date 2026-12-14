import numpy as np


def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.

    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return

    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    # 1. 标准化数据（Z-score）
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std == 0, 1.0, std)  # 防止除零
    standardized_data = (data - mean) / std

    # 2. 计算协方差矩阵
    cov_matrix = np.cov(standardized_data, rowvar=False)
    cov_matrix = np.atleast_2d(cov_matrix)

    # 3. 特征值分解（对称矩阵推荐使用 eigh）
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # 4. 按特征值从大到小排序
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]

    # 5. 取前 k 个主成分 (形状为 n_features x k)
    principal_components = eigenvectors[:, :k]

    # 6. 符号固定：找到每个特征向量中绝对值 > 1e-10 的第一个元素，若为负则整体乘 -1
    for i in range(k):
        vec = principal_components[:, i]
        for val in vec:
            if abs(val) > 1e-10:
                if val < 0:
                    principal_components[:, i] *= -1
                break

    # 7. 保留 4 位小数返回
    return np.round(principal_components, 4)