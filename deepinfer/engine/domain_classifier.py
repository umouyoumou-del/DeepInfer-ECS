"""轻量级、零依赖的提示词域分类器（供 300 TPS 三级门控策略使用）。

对应《单用户 300 TPS 融合方案》§4.5.5：
- DOMAIN_MATH (0)：数学 / 推理链（域上限 k=3，低可预测性）
- DOMAIN_GENERAL (1)：通用对话（域上限 k=6）
- DOMAIN_CODE (2)：代码 / JSON / 结构化输出（域上限 k=8，高可预测性）

纯 Python 实现，不导入 torch，单次分类耗时 < 0.05 ms。
"""

from __future__ import annotations

import re

from deepinfer.engine.draft_policy import DOMAIN_CODE, DOMAIN_GENERAL, DOMAIN_MATH

__all__ = ["classify_domain"]

_CODE_PATTERNS = (
    re.compile(r"```"),
    re.compile(r"\b(def|class|import|from|return|async|await|func|struct|interface|const|let|var|public|private)\b"),
    re.compile(r"(->|=>|::|!=|==|<=|>=|\{\s*\"[^\"]+\"\s*:)"),
    re.compile(r"(写一段|实现一个|重构|调试|修复.*bug|代码|函数|脚本|SQL|JSON|YAML|HTML|CSS|Python|Rust|Go|C\+\+|TypeScript)", re.I),
)

_MATH_PATTERNS = (
    re.compile(r"(\\frac|\\sum|\\int|\\sqrt|\\alpha|\\beta|\\theta|\\leq|\\geq|\\forall|\\exists|\$\$)"),
    re.compile(r"\b(theorem|lemma|proof|integral|derivative|eigenvalue|matrix|polynomial|equation|probability|combinatorics)\b", re.I),
    re.compile(r"(证明|定理|引理|微积分|导数|积分|方程|不等式|概率|排列组合|求最大值|求最小值|计算.*值|数学题)"),
)


def classify_domain(prompt: str | None) -> int:
    """根据输入文本启发式判断所属域，返回 DOMAIN_CODE / DOMAIN_MATH / DOMAIN_GENERAL。"""
    if not prompt:
        return DOMAIN_GENERAL
    text = prompt[-2048:]  # 只看尾部 2K 字符，保证长上下文下 O(1) 延迟
    code_hits = sum(1 for pat in _CODE_PATTERNS if pat.search(text))
    math_hits = sum(1 for pat in _MATH_PATTERNS if pat.search(text))
    if code_hits >= 2 and code_hits >= math_hits:
        return DOMAIN_CODE
    if math_hits >= 1 and math_hits > code_hits:
        return DOMAIN_MATH
    if code_hits >= 1:
        return DOMAIN_CODE
    return DOMAIN_GENERAL
