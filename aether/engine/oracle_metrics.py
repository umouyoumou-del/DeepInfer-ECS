"""engine/metrics.py 的对照基准（纯标准库，不需要 torch / pytest）。

这个脚本就是「被测对象」的 Python 原版：把 ``deepinfer/engine/metrics.py``
整体内联进来（它本身零第三方依赖），用同一串操作序列跑出确定性的输出，
再由 ``test_metrics.ae`` 逐行比对。

确定性处理：``uptime_seconds`` 依赖墙钟，两侧都不可能相等。oracle 把
``started_at`` 强行设为 ``time.time()`` 之后再测增量，输出里只保留
``render()`` 全文（它不含时间）和 ``snapshot()`` 中去掉 uptime 的字段。
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 不能 ``from deepinfer.engine.metrics import EngineMetrics``：那会先执行
# ``deepinfer/__init__.py``，而它 import ``AttrDict``（依赖未安装的
# ``typing_extensions``）。``metrics.py`` 本身是纯标准库，所以直接把源码
# 读进来 exec 到干净命名空间——被测对象仍是 Python 原版逐字实现。
_METRICS_SRC_PATH = ROOT / "deepinfer" / "engine" / "metrics.py"
import types as _types

_mod = _types.ModuleType("deepinfer.engine.metrics")
_mod.__file__ = str(_METRICS_SRC_PATH)
sys.modules["deepinfer.engine.metrics"] = _mod
exec(
    compile(_METRICS_SRC_PATH.read_text(encoding="utf-8"), str(_METRICS_SRC_PATH), "exec"),
    _mod.__dict__,
)
EngineMetrics = _mod.EngineMetrics


def scenario_render_basic() -> dict:
    """基本计数器 + 仪表 + 摘要，覆盖 HELP 登记与未登记两条兜底。"""

    m = EngineMetrics()
    m.inc("requests_total")
    m.inc("requests_total")
    m.inc("requests_total", 3.0)
    m.inc("prompt_tokens_total", 128.0)
    m.inc("generated_tokens_total", 256.0)
    m.inc("custom_counter_total", 7.5)
    m.set_gauge("running_requests", 2.0)
    m.set_gauge("kv_cache_blocks_used", 100.0)
    m.set_gauge("kv_cache_blocks_total", 400.0)
    m.set_gauge("custom_gauge", 1.25)
    m.observe("ttft_seconds", 0.5)
    m.observe("ttft_seconds", 1.5)
    m.observe("tpot_seconds", 0.02)
    m.observe("decode_step_seconds", 0.25)
    m.observe("decode_step_seconds", 0.75)
    m.observe("custom_summary", 3.0)

    snap = m.snapshot()
    snap.pop("uptime_seconds", None)
    got = {
        "counter": m.get("requests_total"),
        "gauge": m.get("running_requests"),
        "summary_only": m.get("ttft_seconds"),
        "default": m.get("nope", 9.5),
        "absent_no_default": m.get("nope"),
    }
    return {
        "render": m.render(),
        "snapshot": snap,
        "snapshot_json": json.dumps(snap, sort_keys=True),
        "get": got,
        "get_json": json.dumps(got, sort_keys=True),
    }


def scenario_nonfinite() -> dict:
    """nan / inf 的条目整行跳过（Python 里 math.isfinite 守卫）。"""

    m = EngineMetrics()
    m.inc("requests_total", float("nan"))
    m.inc("generated_tokens_total", 10.0)
    m.set_gauge("running_requests", float("inf"))
    m.set_gauge("queued_requests", 3.0)
    m.observe("ttft_seconds", float("nan"))
    m.observe("tpot_seconds", 0.5)
    return {"render": m.render()}


def scenario_g_format() -> dict:
    """{value:g} 的边界写法，确保格式化与 Python 一致。"""

    values = [
        0.0,
        1.0,
        -1.0,
        1.5,
        0.0001,
        0.00001,
        1e-20,
        1e8,
        1e20,
        1234567.0,
        123456789.0,
        3.14159265,
        1.0 / 3.0,
        2.0 / 3.0,
        1e-7,
        1234567890123.0,
    ]
    m = EngineMetrics()
    for index, value in enumerate(values):
        m.inc(f"probe_{index}", value)
    return {"render": m.render(), "values": values}


def scenario_summary_math() -> dict:
    """摘要的 sum / count / avg，含浮点累加误差对齐。"""

    m = EngineMetrics()
    for value in (0.1, 0.2, 0.3, 0.7, 1.1):
        m.observe("prefill_chunk_seconds", value)
    snap = m.snapshot()
    snap.pop("uptime_seconds", None)
    return {
        "render": m.render(),
        "snapshot": snap,
        "snapshot_json": json.dumps(snap, sort_keys=True),
    }


def scenario_empty() -> dict:
    """全新实例：只有 up=1.0 一条仪表。"""

    m = EngineMetrics()
    snap = m.snapshot()
    snap.pop("uptime_seconds", None)
    return {
        "render": m.render(),
        "snapshot": snap,
        "snapshot_json": json.dumps(snap, sort_keys=True),
    }


def scenario_concurrent() -> dict:
    """多线程累加，验证计数不丢（线程安全）。"""

    m = EngineMetrics()

    def worker() -> None:
        for _ in range(200):
            m.inc("requests_total")
            m.observe("ttft_seconds", 1.0)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {
        "requests_total": m.get("requests_total"),
        "ttft_count": m.snapshot()["summaries"]["ttft_seconds"]["count"],
        "ttft_avg": m.snapshot()["summaries"]["ttft_seconds"]["avg"],
    }


def main() -> None:
    data = {
        "render_basic": scenario_render_basic(),
        "nonfinite": scenario_nonfinite(),
        "g_format": scenario_g_format(),
        "summary_math": scenario_summary_math(),
        "empty": scenario_empty(),
        "concurrent": scenario_concurrent(),
    }
    out = Path(__file__).with_name("expected_metrics.json")
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print("--- render_basic ---")
    print(data["render_basic"]["render"])
    print("--- nonfinite ---")
    print(data["nonfinite"]["render"])
    print("--- g_format ---")
    print(data["g_format"]["render"])
    print("--- empty snapshot ---")
    print(json.dumps(data["empty"]["snapshot"], sort_keys=True))


if __name__ == "__main__":
    main()