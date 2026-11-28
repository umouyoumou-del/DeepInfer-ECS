"""engine/engine_type.py 的对照基准（纯标准库）。

直接 exec 原版 ``deepinfer/engine/engine_type.py``（它只 import 标准库 enum），
把 ``enum.Enum`` 的全部可观测语义导成 JSON，供 ``engine/test_engine_type.ae``
逐条比对。基准本身来自 Python 的 ``enum`` 实现，因此是「事实标准」。

采集的语义面（Aether 侧必须逐条复刻）：
  * 成员 ``name`` / ``value``
  * ``str(e)`` / ``repr(e)``
  * ``@property default_zero_overhead_scheduling``
  * 按值查表 ``EngineType(v)``，以及非法值 ``ValueError`` 的原文
  * 按名查表 ``EngineType['X']``，以及缺失键 ``KeyError`` 的原文
  * 迭代顺序
  * ``e == 0`` （Enum 不等于其 value，这是容易被写错的断言）
  * 同一性：``EngineType(1) is EngineType.PROMPT``
"""

from __future__ import annotations

import json
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 不能 ``from deepinfer.engine.engine_type import EngineType``：那会先执行
# ``deepinfer/__init__.py``（依赖未安装的第三方包）。engine_type.py 本身只
# import enum，直接把源码 exec 进干净命名空间即可，被测对象仍是原版逐字实现。
_SRC = ROOT / "deepinfer" / "engine" / "engine_type.py"
_mod = types.ModuleType("deepinfer.engine.engine_type")
_mod.__file__ = str(_SRC)
exec(compile(_SRC.read_text(encoding="utf-8"), str(_SRC), "exec"), _mod.__dict__)
EngineType = _mod.EngineType


def _val_error_message(fn) -> str:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - 就是要抓原文
        return f"{type(exc).__name__}: {exc}"
    return "<no error raised>"


def main() -> None:
    data: dict = {}

    # 1. 成员逐个采集
    members = []
    for e in EngineType:
        members.append(
            {
                "name": e.name,
                "value": e.value,
                "str": str(e),
                "repr": repr(e),
                "zero_overhead": bool(e.default_zero_overhead_scheduling),
            }
        )
    data["members"] = members

    # 2. 迭代顺序
    data["order"] = [e.name for e in EngineType]

    # 3. 按值查表
    data["value_of_0"] = str(EngineType(0))
    data["value_of_1"] = str(EngineType(1))
    data["value_of_2"] = str(EngineType(2))

    # 4. 非法值 → ValueError 原文
    data["invalid_value"] = _val_error_message(lambda: EngineType(5))

    # 5. 按名查表 + 缺失键 → KeyError 原文
    data["name_of_prompt"] = str(EngineType["PROMPT"])
    data["missing_name"] = _val_error_message(lambda: EngineType["NOPE"])

    # 6. Enum 不等于其 value（关键陷阱：两个方向都必须为 false）
    data["eq_normal_int_false"] = bool(EngineType.NORMAL == 0)
    data["eq_prompt_int_false"] = bool(EngineType.PROMPT == 1)
    data["eq_self_true"] = bool(EngineType.NORMAL == EngineType.NORMAL)

    # 7. 同一性：按值查表返回的就是缓存成员
    data["identity_1"] = bool(EngineType(1) is EngineType.PROMPT)
    data["identity_2"] = bool(EngineType(2) is EngineType.COMPLETION)

    # 8. 成员在元组里（@property 的判定方式）
    data["in_tuple_normal"] = bool(EngineType.NORMAL in (EngineType.NORMAL, EngineType.COMPLETION))
    data["in_tuple_prompt"] = bool(EngineType.PROMPT in (EngineType.NORMAL, EngineType.COMPLETION))

    # 9. 哈希稳定（同成员同 hash，可做 dict 键）
    data["hash_stable"] = bool(hash(EngineType.NORMAL) == hash(EngineType(0)))

    out = Path(__file__).with_name("expected_engine_type.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
