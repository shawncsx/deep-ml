import torch
import torch.nn.functional as F

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """
    使用 PyTorch 计算两个向量的余弦相似度。
    参数：
        v1 (torch.Tensor): 第一个一维向量。
        v2 (torch.Tensor): 第二个一维向量。
    返回：
        float: 两个向量的余弦相似度。
    """
    # 整数类型的张量不能直接计算范数，先转换为浮点类型
    v1 = v1.float()
    v2 = v2.float()

    # 计算点积以及两个向量 L2 范数的乘积
    dot_product = torch.dot(v1, v2)
    norm_product = torch.norm(v1, p=2) * torch.norm(v2, p=2)

    # 将结果从标量张量转换为 Python float
    return (dot_product / norm_product).item()