"""Speculative sampling: verify a draft chain against the target distribution.

两种草稿走两条不同的验证路径，选错不会报错、只会让输出悄悄有偏。

**单分布（:func:`sample_chain`）** —— 草稿来自确定性提议器（n-gram 索引、
规则合成）。此时 $q = \\delta_d$，接受概率退化成 $p_d$；被拒时从
$\\mathrm{clamp}(p - \\delta_d)$ 归一化后重采样。

**双分布（:func:`sample_chain_two_dist`）** —— 草稿来自真草稿模型（形态 C）。
草稿给出的是整条 $q$，不是点质量，接受概率是 $\\min(1, p_d / q_d)$，
被拒时从 $\\mathrm{clamp}(p - q)$ 归一化后重采样。

把双分布当成单分布用（即"草稿 token 就是 $q$ 的全部"）不会崩，
但接受率会掉到 $p_d$——真草稿模型的高质量 $q$ 白给了。反过来把单分布
当成双分布用更糟：$q$ 是编的，残差分布 $p - q$ 不是 $p$ 的无偏修正，
输出会有偏且**不报错**。这是本模块唯一需要严防的事故。

链式验证的语义（两条路径一致）：逐位置验证，首个不匹配处停下，在该处
从修正分布采一个 token 作为 bonus，然后结束。所以返回长度 ≤ ``budget``，
接受数 ``accepted`` 只数"原样采纳的草稿位"，不含 bonus。
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import torch


@runtime_checkable
class UniformRng(Protocol):
    """随机源需要提供的两件事。

    生产路径用 :class:`TorchRng`（GPU 上 ``torch.multinomial``，O(V) 在核里做），
    测试路径用 :class:`SeededRng`（纯 Python，可复现，O(V) 在主机侧做）。
    """

    def uniform(self) -> float:
        """均匀分布于 [0, 1)。"""
        ...

    def categorical(self, probs: torch.Tensor) -> int:
        """从已归一化的 ``probs`` 采一个下标。"""
        ...


class TorchRng:
    """生产随机源：``torch`` 的 multinomial，可以留在 GPU 上。

    ``seed=None`` 时用全局默认生成器（各请求共享、由 torch 自己推进）。
    ``seed`` 非 ``None`` 时**必须**显式播种——``torch.Generator`` 构造出来是
    未播种的，直接拿去 ``multinomial`` 会共用常数种子 67280421310721，每个实例
    吐同一串数，验证统计量会因为样本不独立而失真。注意是 ``manual_seed(seed)``，
    无参的 ``generator.seed()`` 只是读当前种子，播不了。
    """

    def __init__(self, device: torch.device | str | None = None, *, seed: int | None = None):
        self._device = torch.device(device) if device is not None else None
        self._generator: torch.Generator | None = None
        if seed is not None:
            generator = torch.Generator(device=self._device or "cpu")
            generator.manual_seed(int(seed))
            self._generator = generator

    @property
    def generator(self) -> torch.Generator | None:
        return self._generator

    def uniform(self) -> float:
        sample = torch.rand((), generator=self._generator, device=self._device or "cpu")
        return float(sample.item())

    def categorical(self, probs: torch.Tensor) -> int:
        weights = probs.reshape(-1)
        if not torch.is_floating_point(weights):
            weights = weights.float()
        drawn = torch.multinomial(weights, 1, generator=self._generator)
        return int(drawn.item())


class SeededRng:
    """测试随机源：xorshift32 + 主机侧累积和，完全可复现。

    比 :class:`TorchRng` 慢（``tolist()`` 把整条分布搬到主机再 Python 循环），
    但同 seed 下跨进程、跨 torch 版本结果一致，统计检验才敢拿来当基线。
    """

    _MASK = 0xFFFFFFFF

    def __init__(self, seed: int = 0x2545F491):
        self._state = int(seed) & self._MASK or 0x9E3779B9

    def _next(self) -> int:
        x = self._state
        x ^= (x << 13) & self._MASK
        x ^= x >> 17
        x ^= (x << 5) & self._MASK
        self._state = x & self._MASK
        return self._state

    def uniform(self) -> float:
        return self._next() / 4294967296.0

    def categorical(self, probs: torch.Tensor) -> int:
        values = probs.reshape(-1).detach().float().tolist()
        target = self.uniform()
        cumulative = 0.0
        for index, value in enumerate(values):
            if value <= 0.0:
                continue
            cumulative += value
            if target < cumulative:
                return index
        # 末位吸收浮点残差；全零分布时退回 argmax，绝不返回 -1。
        best_index = 0
        best_value = float("-inf")
        for index, value in enumerate(values):
            if value > best_value:
                best_value = value
                best_index = index
        return best_index


def filtered_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    """把一行 logits 变成 target 的**采样分布** $p$。

    必须与 ``apps.runtime.QwenSm86Runtime._sample`` 逐行等价，否则验证用的
    $p$ 与实际落盘的 token 不是同一个分布，接受率统计会系统性偏移。
    两处的分工是：本函数给出整条 $p$，``_sample`` 用同一个 $p$ 抽一个下标。

    $\\text{temperature} \\le 0$ 返回 one-hot(argmax)，并**忽略** top_k / top_p
    ——贪心解码下先截断再取 argmax 是恒等的，先返回能让调用方省一次判断。
    """

    flat = logits.float().reshape(-1)
    if temperature <= 0:
        one_hot = torch.zeros_like(flat)
        one_hot[int(flat.argmax(dim=-1).item())] = 1.0
        return one_hot
    flat = flat / float(temperature)
    if top_k > 0:
        values, indices = torch.topk(flat, min(int(top_k), flat.numel()))
        filtered = torch.full_like(flat, float("-inf"))
        filtered[indices] = values
        flat = filtered
    if 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(flat, descending=True)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        keep = cumulative <= float(top_p)
        keep[0] = True
        filtered = torch.full_like(flat, float("-inf"))
        filtered[sorted_indices[keep]] = sorted_logits[keep]
        flat = filtered
    return torch.softmax(flat, dim=-1)


def accepted_and_bonus(
    draft: Sequence[int],
    picks: Sequence[int],
    *,
    budget: int,
) -> tuple[list[int], int]:
    """贪心模式下的链式验证：逐位比对 argmax，首个不符处取 bonus。

    用于 ``temperature <= 0`` 或关闭概率验证时为省一次 softmax 走快路径。
    这里**不做**任何分布修正——greedy 的 target 分布就是 one-hot，
    与草稿逐位相等即等价于双分布的接受概率 1。
    """

    limit = max(0, int(budget))
    tokens: list[int] = []
    accepted = 0
    for position, token in enumerate(draft[:limit]):
        if position >= len(picks):
            break
        if int(picks[position]) != int(token):
            break
        tokens.append(int(token))
        accepted += 1
    if accepted < limit and len(picks) > accepted:
        tokens.append(int(picks[accepted]))
    return tokens, accepted


def sample_chain(
    draft: Sequence[int],
    probs: Sequence[torch.Tensor],
    *,
    budget: int,
    rng: UniformRng,
) -> tuple[list[int], int]:
    """单分布链式采样：草稿是点质量，$q = \\delta_d$。

    ``probs[i]`` 是 target 在第 ``i`` 个草稿位上的整条分布 $p$。接受概率
    $\\min(1, p_d / 1) = p_d$；被拒后从 $\\mathrm{clamp}(p - \\delta_d)$ 归一化重采样
    （即 $p$ 去掉 $d$ 这一位之后重归一化）。全部接受则补一个 bonus。

    ``len(probs)`` 比 ``len(draft)`` 短时按可用的验证位截断——少一位就少验一位，
    不猜。返回 ``(tokens, accepted)``。
    """

    limit = max(0, int(budget))
    tokens: list[int] = []
    accepted = 0
    verified = min(len(draft), len(probs), limit)
    for position in range(verified):
        token = int(draft[position])
        p = probs[position]
        size = p.numel()
        if token < 0 or token >= size:
            break
        accept_probability = float(p[token].item())
        if accept_probability > 1.0:
            accept_probability = 1.0
        if rng.uniform() < accept_probability:
            tokens.append(token)
            accepted += 1
            continue
        residual = p.clone()
        residual[token] = 0.0
        total = float(residual.sum().item())
        tokens.append(int(rng.categorical(residual / total if total > 0.0 else p)))
        return tokens, accepted
    else:
        # 走完 else 才补 bonus：break 意味着"还有草稿位但验不了"，
        # 此时补 token 等于凭空多给一位，调用方的 accepted 统计会对不上。
        if accepted < limit and len(probs) > accepted:
            tokens.append(int(rng.categorical(probs[accepted])))
    return tokens, accepted


def sample_chain_two_dist(
    draft: Sequence[int],
    draft_probs: Sequence[torch.Tensor],
    target_probs: Sequence[torch.Tensor],
    *,
    budget: int,
    rng: UniformRng,
) -> tuple[list[int], int]:
    """双分布链式采样：草稿模型给出 $q$，目标模型给出 $p$。

    第 ``i`` 位：以 $\\min(1, p_{d_i}/q_{d_i})$ 接受草稿 token；被拒则从
    $\\mathrm{clamp}(p - q, 0)$ 归一化后重采样，并**结束**本次链（后面的草稿位
    已经失去意义）。全部接受且预算未满，从 ``target_probs[len(tokens)]``
    采一个 bonus——那是验证通过的草稿之后、target 的第一位。

    ``budget`` 是**返回长度的上限（含 bonus）**，不是草稿位数。想要"4 位草稿
    全接受再加 1 位 bonus"，得传 ``budget=5``；传 4 只会回 4 位，bonus 被上限
    挡掉——这不是 bug，但接调度器时差一位就是从这儿来的。

    ``draft_probs`` 缺位时**停手**，不能退化成 $\\delta$：没有 $q$ 就无法计算
    $p/q$，硬用 $p_d$ 当接受概率等于悄悄把双分布换成单分布，输出仍有偏。
    停手让调用方自己决定是重发草稿还是走普通解码。
    """

    limit = max(0, int(budget))
    tokens: list[int] = []
    accepted = 0
    verified = min(len(draft), limit)
    for position in range(verified):
        if position >= len(draft_probs):
            # 没有 q 就无法做双分布判定。这里**不能**退化成 δ（那是另一种算法），
            # 停手让调用方自己决定。
            break
        if position >= len(target_probs):
            break
        token = int(draft[position])
        q = draft_probs[position]
        p = target_probs[position]
        size = min(q.numel(), p.numel())
        if token < 0 or token >= size:
            break
        q_token = float(q[token].item())
        if q_token <= 0.0:
            accept_probability = 0.0
        else:
            accept_probability = float(p[token].item()) / q_token
            if accept_probability > 1.0:
                accept_probability = 1.0
        if rng.uniform() < accept_probability:
            tokens.append(token)
            accepted += 1
            continue
        residual = torch.clamp(p - q, min=0.0)
        total = float(residual.sum().item())
        if total > 0.0:
            tokens.append(int(rng.categorical(residual / total)))
        else:
            tokens.append(int(rng.categorical(p)))
        return tokens, accepted
    else:
        # 同 sample_chain：只有循环正常走完（全部接受）才补 bonus。
        # 上面的 break 分支是"q 或 p 不够用"，停手时多给一位会让调用方
        # 把没验证过的 token 当成已验证的，接受率统计虚高。
        if accepted < limit and len(target_probs) > accepted:
            tokens.append(int(rng.categorical(target_probs[accepted])))
    return tokens, accepted


def acceptance_probability(p: torch.Tensor, q: torch.Tensor) -> float:
    """两位分布之间的理论接受率 $\\sum_i \\min(p_i, q_i) = 1 - \\mathrm{TVD}(p, q)$。

    这是 :func:`sample_chain_two_dist` 接受率的期望值，用来做用例的
    解析对拍——实测接受数偏离这个期望超过若干倍标准差，就说明采样器写错了。
    """

    if p.numel() != q.numel():
        raise ValueError("acceptance_probability needs matching vocabularies")
    both = torch.minimum(p.float(), q.float())
    return float(both.sum().item())


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """被拒时应采的修正分布 $\\mathrm{clamp}(p - q, 0)$ 归一化。

    全零残差（$p$ 与 $q$ 在该位完全一致却仍被拒，只可能来自浮点噪声）时退回 $p$。
    """

    residual = torch.clamp(p.float() - q.float(), min=0.0)
    total = float(residual.sum().item())
    if total <= 0.0:
        total = float(p.float().sum().item())
        if total <= 0.0:
            raise ValueError("residual_distribution needs a non-empty distribution")
        return p.float() / total
    return residual / total
