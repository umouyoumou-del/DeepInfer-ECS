"""形态 C：真草稿模型（draft model）的前向封装。

分工边界
--------
:mod:`deepinfer.engine.spec_sample` 只回答"给定 $p$ 与 $q$ 怎么验证"，不认识
模型；本模块只回答"给定已确认前缀，怎么产出一串 $(d_i, q_i)$"，不认识接受
逻辑。把两者接起来的是一个不变量：

    返回的 ``probs[i]`` 必须**就是**采样 ``tokens[i]`` 时用的那条分布。

破坏它不会抛任何异常。草稿侧用温度 1.0 采样、验证侧却拿温度 0.7 算 $q$，
接受率会落在"看起来正常"的区间，输出则系统性偏离 $p$。所以本模块只在一处
计算 $q$ 并立刻从它采样，并把采样参数作为唯一事实来源暴露出去
（:attr:`DraftModel.sampling_kwargs`）——验证侧必须用同一份参数算 $p$。

之所以必须与验证侧**完全同参**：双分布的接受概率是 $\\min(1, p_d/q_d)$，
其中的 $q_d$ 是"草稿真的按这条分布抽出 $d$"的概率。$q$ 用了别的参数，这个
比值就不再是接受概率，残差 $\\mathrm{clamp}(p-q)$ 也不再是 $p$ 的无偏修正。

KV cache 的语义
---------------
草稿模型自带 KV cache，其长度必须始终等于**已确认前缀长度**。但 ``propose``
期间缓存已经吃进了若干草稿位，而验证之后前缀只前进 ``accepted + 1`` 位，
所以每轮都要截断。截断之所以安全，是因为 K/V 是前缀的纯函数：砍掉尾部再
续写，与把整段前缀重算一遍逐位相等（``tests/engine/test_draft_model.py`` 里
有对拍）。靠这一点，本模块不做无谓重算，只补算草稿还没见过的那几位。

两个已知的取舍
--------------
1. **cache 用 ``torch.cat`` 增长**，长序列下是 $O(n^2)$ 拷贝。窄验证够用；
   接进 300 TPS 的生产路径时应换成预分配的静态 cache（``Qwen2StaticLayerKVCache``
   已支持按 ``cache_positions`` 写入）。
2. **$q$ 是整条词表分布**（151936 × fp32 ≈ 600 KB/位）。这是双分布验证的
   固有成本，不是实现浪费；想省内存只能退回单分布的 n-gram 路径。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import torch

from deepinfer.engine.spec_sample import TorchRng, filtered_probs

__all__ = ["DraftCausalLM", "DraftModel", "DraftProposal"]


class DraftCausalLM(Protocol):
    """``DraftModel`` 依赖的最小模型接口。

    ``Qwen2ForCausalLM`` 直接满足；测试里的小号同构模型也一样。之所以不写死
    具体类，是为了让"同一份代码跑在随机权重小模型上"这件事不需要打桩。
    """

    def new_kv_cache(self) -> list[Any]:
        ...

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        kv_cache: list[Any] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ...


@dataclass
class DraftProposal:
    """一轮草稿：token 链 + 每位对应的整条 $q$。

    ``tokens`` 与 ``probs`` 等长且一一对应，``probs[i]`` 是抽出 ``tokens[i]``
    的那条分布。验证侧拿它调 ``sample_chain_two_dist(draft_tokens, probs, ...)``。
    """

    tokens: list[int]
    probs: list[torch.Tensor]

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.probs):
            raise ValueError(
                f"tokens 与 probs 必须等长，收到 {len(self.tokens)} vs {len(self.probs)}"
            )

    def __len__(self) -> int:
        return len(self.tokens)


class DraftModel:
    """把因果 LM 包成"给前缀、还回草稿链和 $q$"的提议器。

    典型用法（调度器里的一轮）::

        prop = draft.propose(committed)          # 内部自动把 cache 对齐到 committed
        tokens, accepted = sample_chain_two_dist(
            prop.tokens, prop.probs, target_probs, budget=len(prop), rng=rng
        )
        committed.extend(tokens)                 # 下一轮 propose 自动截断多余草稿位

    注意 ``propose`` 已经隐含了 ``sync``，调用方不需要（也不应该）手工维护
    cache 长度——把它交给 :meth:`_align` 是唯一正确的做法。
    """

    def __init__(
        self,
        model: DraftCausalLM,
        *,
        num_speculative_tokens: int = 4,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if num_speculative_tokens < 1:
            raise ValueError(
                f"num_speculative_tokens 至少为 1，收到 {num_speculative_tokens}"
                "——0 位草稿意味着每轮白白多跑一次草稿前向"
            )
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p 必须落在 (0, 1]，收到 {top_p}")
        if top_k < 0:
            raise ValueError(f"top_k 不能为负，收到 {top_k}")

        self._model = model
        self._num_speculative_tokens = int(num_speculative_tokens)
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._top_k = int(top_k)

        if device is None:
            try:
                device = next(model.parameters()).device  # type: ignore[attr-defined]
            except (AttributeError, StopIteration, TypeError):
                device = torch.device("cpu")
        self._device = torch.device(device)

        self._rng = TorchRng(self._device, seed=seed)
        self._kv_cache: list[Any] = model.new_kv_cache()

        # 缓存最后一位的 logits：只要它对应的位置还在 cache 里就仍然有效
        # （logits 只依赖位置 <= p 的 K/V，截断尾部不会让它失效）。
        # 有了它，"截断后恰好停在目标位"的情况就不必再跑一次前向。
        self._last_logits: torch.Tensor | None = None
        self._last_logits_pos: int | None = None

    # -- 只读属性 ---------------------------------------------------------

    @property
    def num_speculative_tokens(self) -> int:
        return self._num_speculative_tokens

    @property
    def sampling_kwargs(self) -> dict[str, float | int]:
        """验证侧算 $p$ 时必须用的同一份参数。

        这是模块级不变量（见文件头）的落地点：``DraftModel`` 与 ``filtered_probs``
        共用一个来源，调用方没有机会把两侧参数写成不一样。
        """

        return {
            "temperature": self._temperature,
            "top_p": self._top_p,
            "top_k": self._top_k,
        }

    @property
    def cache_length(self) -> int:
        return self._cache_length()

    # -- 状态维护 ---------------------------------------------------------

    def reset(self) -> None:
        """丢弃全部 KV cache 与缓存 logits，回到"没见过任何 token"的状态。"""

        for cache in self._kv_cache:
            if cache is None:
                continue
            cache.key = None
            cache.value = None
        self._last_logits = None
        self._last_logits_pos = None

    def sync(self, tokens: Sequence[int]) -> None:
        """把 cache 对齐到已确认前缀 ``tokens``（可能截断，也可能补算）。

        只对齐、不返回 logits；``propose`` 会复用同一个内部路径。单独暴露是
        为了调度器在抢占/回滚之后主动收敛状态，而不是等到下一轮 ``propose``。
        """

        self._align(list(tokens))

    # -- 主入口 -----------------------------------------------------------

    def propose(
        self,
        tokens: Sequence[int],
        *,
        budget: int | None = None,
    ) -> DraftProposal:
        """从已确认前缀 ``tokens`` 续写 ``budget`` 位草稿。

        返回的 ``probs[i]`` 就是抽出 ``tokens[i]`` 的分布，直接交给
        ``sample_chain_two_dist`` 即可，不需要也不允许重算 $q$。

        前缀为空时无法起草（没有"下一位"的起点），直接报错而不是返回空提议——
        空提议会让验证侧白跑一轮，且很难在上层看出是配置错了。
        """

        prefix = list(tokens)
        if not prefix:
            raise ValueError("propose 需要至少一个 token 作为起点")

        steps = self._num_speculative_tokens if budget is None else int(budget)
        if steps < 1:
            raise ValueError(f"budget 至少为 1，收到 {steps}")

        logits = self._align(prefix)

        draft_tokens: list[int] = []
        draft_probs: list[torch.Tensor] = []

        with torch.inference_mode():
            for step in range(steps):
                q = filtered_probs(logits, **self.sampling_kwargs)  # type: ignore[arg-type]
                token = int(self._rng.categorical(q))
                draft_tokens.append(token)
                draft_probs.append(q)
                if step + 1 < steps:
                    # 喂掉刚采的草稿位，取它下一位的 logits。
                    # 最后一位不喂：若它被拒，这次前向纯属浪费。
                    logits = self._append([token])

        return DraftProposal(tokens=draft_tokens, probs=draft_probs)

    # -- 内部：cache 对齐 -------------------------------------------------

    def _align(self, tokens: list[int]) -> torch.Tensor:
        """保证 cache 长度 == ``len(tokens)``，返回最后一位的 logits。

        "最后一位的 logits" 指位置 ``len(tokens) - 1`` 的输出，也就是预测
        **下一位**的那一行。做法只有两步：

        1. 缓存的 logits 恰好就是目标位 → 直接返回，**零前向**；
        2. 否则把 cache 退到 ``target - 1``，再补喂缺的那几位。

        第 2 步的"退到 target-1"是统一写法，不分支：无论 cache 里堆了多少
        多余的草稿位、还是短了一截，退干净再按 delta 补，永远不会重复喂。
        **重复喂是必须避免的**——``torch.cat`` 是追加不是覆写，同一个 token
        喂两遍不会报错，只会让位置 ``target-1`` 上装着别的 token 的 K/V，
        输出看起来"差不多但不对"。
        """

        target = len(tokens)
        if target == 0:
            raise ValueError("空前缀没有可用的 logits")

        if self._cache_length() > target:
            self._truncate(target)

        if self._last_logits is not None and self._last_logits_pos == target - 1:
            return self._last_logits

        # 需要重算最后一位：先退到 target-1（截断是幂等的，短了就什么都不做）
        self._truncate(target - 1)
        start = self._cache_length()
        delta = tokens[start:target]
        if not delta:  # pragma: no cover - 上面的截断已保证 delta 非空
            raise RuntimeError(
                f"cache 对齐失败：cache={start} target={target} "
                f"last_logits_pos={self._last_logits_pos}"
            )
        return self._append(delta)

    def _cache_length(self) -> int:
        lengths = {cache.sequence_length for cache in self._kv_cache if cache is not None}
        if not lengths:
            return 0
        if len(lengths) > 1:
            # 各层长度不一致只可能来自"喂到一半崩了"，此时继续跑会静默错位。
            raise RuntimeError(f"各层 KV cache 长度不一致：{sorted(lengths)}")
        return int(next(iter(lengths)))

    def _truncate(self, length: int) -> None:
        """把每层 cache 砍到 ``length`` 位；已经不长于 ``length`` 时什么都不做。

        幂等、只减不增。K/V 是前缀的纯函数，砍尾部不会污染前面的位置，
        所以"砍了再续"与"整段重算"逐位相等。
        """

        if length >= self._cache_length():
            return
        for cache in self._kv_cache:
            if cache is None:
                continue
            if length <= 0:
                cache.key = None
                cache.value = None
                continue
            cache.key = cache.key[:, :, :length, :].contiguous()
            cache.value = cache.value[:, :, :length, :].contiguous()
        # 缓存的 logits 一旦超出 length-1 就作废；位置更靠前的仍然有效。
        if self._last_logits_pos is not None and self._last_logits_pos > length - 1:
            self._last_logits = None
            self._last_logits_pos = None

    def _append(self, token_ids: Sequence[int]) -> torch.Tensor:
        """喂一段 token 并**同步更新 logits 指针**，返回最后一位的 logits。

        指针必须跟着 cache 走：``propose`` 里每喂一位都要经过这里。绕过它直接
        调 ``_forward`` 会让 ``_last_logits_pos`` 变旧，下一次 ``_align`` 就会
        把已在 cache 里的 token 再喂一遍。
        """

        logits = self._forward(token_ids)
        self._last_logits = logits[0, -1].clone()
        self._last_logits_pos = self._cache_length() - 1
        return self._last_logits

    def _forward(self, token_ids: Sequence[int]) -> torch.Tensor:
        """喂一段连续 token，返回形状 ``[1, len, vocab]`` 的 logits。

        ``positions`` 交给模型自己按 ``cache.sequence_length`` 推导——手写
        ``arange(offset, ...)`` 也能跑，但一旦两处对 offset 的理解不一致，
        错位是静默的（RoPE 用错位置只会让输出慢慢变差）。
        """

        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self._device)
        with torch.inference_mode():
            return self._model.forward_logits(ids, kv_cache=self._kv_cache)
