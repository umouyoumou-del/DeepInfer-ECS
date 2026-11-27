"""Dump SASS of one fast-path kernel and count instruction classes in it.

    python scripts/dump_qwen35_sass.py gemv_t1_r8 [--full]
"""

from __future__ import annotations

import collections
import os
import re
import subprocess
import sys


from deepinfer.qwen35 import kernels as K


def main() -> None:
    name = sys.argv[1]
    # cuobjdump from the system toolkit cannot read NVRTC-13 cubins: rebuild with nvcc
    src = "/tmp/qwen35_fast.cu"
    path = "/tmp/qwen35_fast.cubin"
    with open(src, "w") as fh:
        fh.write(K._SRC)
    subprocess.run(["nvcc", "-cubin", "-arch=sm_86", "-std=c++17", "-o", path, src], check=True)
    sass = subprocess.run(["cuobjdump", "-sass", "-fun", name, path], capture_output=True, text=True).stdout
    ops = collections.Counter()
    lines = []
    for line in sass.splitlines():
        m = re.match(r"\s+/\*[0-9a-f]+\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_.]+)", line)
        if m:
            op = m.group(2).split(".")[0]
            ops[op] += 1
            lines.append(line.strip())
    print(f"{name}: {sum(ops.values())} instructions")
    for op, n in ops.most_common(40):
        print(f"  {op:<10} {n}")
    fn = K.func(name)
    print("regs:", fn.num_regs, "local bytes:", fn.local_size_bytes, "static smem:", fn.shared_size_bytes)
    if "--full" in sys.argv:
        print("\n".join(lines))


if __name__ == "__main__":
    main()
