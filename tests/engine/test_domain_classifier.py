"""Pure-Python tests for deepinfer/engine/domain_classifier.py and draft_policy.py."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dp = _load_module("deepinfer.engine.draft_policy", "deepinfer/engine/draft_policy.py")
dc = _load_module("deepinfer.engine.domain_classifier", "deepinfer/engine/domain_classifier.py")


class TestDomainClassifier(unittest.TestCase):
    def test_code_prompts(self) -> None:
        self.assertEqual(dc.classify_domain("请用 Python 写一段快速排序函数：\n```python\ndef qsort(a):"), dp.DOMAIN_CODE)
        self.assertEqual(dc.classify_domain('Return JSON: {"status": "ok", "tps": 320}'), dp.DOMAIN_CODE)
        self.assertEqual(dc.classify_domain("帮我重构这个 Go struct 并修复 bug"), dp.DOMAIN_CODE)

    def test_math_prompts(self) -> None:
        self.assertEqual(dc.classify_domain(r"证明不等式 \frac{a+b}{2} \geq \sqrt{ab}"), dp.DOMAIN_MATH)
        self.assertEqual(dc.classify_domain("Prove the theorem about eigenvalue bounds of a symmetric matrix."), dp.DOMAIN_MATH)
        self.assertEqual(dc.classify_domain("求解方程 x^2 - 5x + 6 = 0 并计算最小值"), dp.DOMAIN_MATH)

    def test_general_prompts(self) -> None:
        self.assertEqual(dc.classify_domain("你好，今天天气怎么样？"), dp.DOMAIN_GENERAL)
        self.assertEqual(dc.classify_domain("Summarize the history of the Silk Road in three paragraphs."), dp.DOMAIN_GENERAL)
        self.assertEqual(dc.classify_domain(""), dp.DOMAIN_GENERAL)
        self.assertEqual(dc.classify_domain(None), dp.DOMAIN_GENERAL)

    def test_draft_policy_300tps_targets(self) -> None:
        # Verify §4.5.2 table targets at T_base=4.5ms
        self.assertGreater(dp.tps(0.70, dp.best_k(0.70, dp.DOMAIN_CAP[dp.DOMAIN_GENERAL])), 470.0)
        self.assertGreater(dp.tps(0.85, dp.best_k(0.85, dp.DOMAIN_CAP[dp.DOMAIN_CODE])), 690.0)
        self.assertEqual(dp.best_k(0.50, dp.DOMAIN_CAP[dp.DOMAIN_MATH]), 3)


if __name__ == "__main__":
    unittest.main()
