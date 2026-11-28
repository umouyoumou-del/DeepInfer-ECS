"""pyrepr 的对照基准：用 CPython 生成每个用例的 ``repr()`` 文本。

用法::

    python oracle_pyrepr.py

产物 ``expected_pyrepr.json`` 被 ``test_pyrepr.ae`` 读取并逐串比对。
"""

from __future__ import annotations

import json
from pathlib import Path

CASES: dict[str, object] = {
    "null": None,
    "true": True,
    "false": False,
    "int_zero": 0,
    "int_three": 3,
    "int_neg": -3,
    "int_255": 255,
    "int_min32": -2147483648,
    "float_zero": 0.0,
    "float_one": 1.0,
    "float_four": 4.0,
    "float_neg_one": -1.0,
    "float_point1": 0.1,
    "float_1e8": 1e8,
    "float_1e_5": 1e-5,
    "float_third": 1.0 / 3.0,
    "float_1e15": 1e15,
    "float_1e16": 1e16,
    "float_1e17": 1e17,
    "float_1e_4": 1e-4,
    "float_1e_7": 1e-7,
    "float_1234567": 1234567.0,
    "float_1p234e12": 1234567890123.0,
    "float_0p3_eps": 0.30000000000000004,
    "str_empty": "",
    "str_gptq": "gptq",
    "str_auto_gptq": "auto-gptq",
    "str_single_quote": "it's",
    "str_tab": "a\tb",
    "str_newline": "a\nb",
    "str_backslash": "a\\b",
    "str_missing": "<missing>",
    "str_per_channel": "per-channel group_size=0",
}


def build() -> dict[str, str]:
    return {name: repr(value) for name, value in CASES.items()}


def main() -> None:
    data = build()
    out = Path(__file__).with_name("expected_pyrepr.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {out} ({len(data)} cases)")
    for name in data:
        print(f"  {name:20s} {data[name]}")


if __name__ == "__main__":
    main()