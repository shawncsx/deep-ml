def mp_fires(fired, exc, inh, theta):
    """根据 McCulloch-Pitts 神经元的规则，判断神经元是否发放（1 表示发放，0 表示静默）。"""
    # 抑制是“绝对否决”：只要有抑制性突触的输入发生了发放，神经元就一定不发放
    for f, inhibitory in zip(fired, inh):
        if f and inhibitory:
            return 0

    # 否则累加所有已发放输入所带来的兴奋性突触数量（一个输入可对应多个突触）
    total_exc = sum(e for f, e in zip(fired, exc) if f)

    # 兴奋性突触总数达到阈值 theta 时发放，否则静默；无输入时总和为 0，自然返回 0
    return int(total_exc >= theta)
