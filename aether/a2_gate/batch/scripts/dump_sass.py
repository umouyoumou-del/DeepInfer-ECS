"""Compile batch_kernels.SRC with NVRTC for sm_86 and write the cubin (for cuobjdump -sass)."""

from __future__ import annotations

import sys

from cuda.bindings import nvrtc

from deepinfer.qwen35 import batch_kernels as BK

src = ("#ifndef INFINITY\n#define INFINITY __int_as_float(0x7f800000)\n#endif\n" + BK.SRC).encode()
err, prog = nvrtc.nvrtcCreateProgram(src, b"bk.cu", 0, [], [])
assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
opts = [b"--std=c++17", b"--gpu-architecture=sm_86", b"-I/opt/diq/venv/lib/python3.12/site-packages/nvidia/cu13/include"]
(err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    print(log.decode(errors="replace"))
    sys.exit(1)
_, n = nvrtc.nvrtcGetCUBINSize(prog)
buf = b" " * n
nvrtc.nvrtcGetCUBIN(prog, buf)
with open(sys.argv[1], "wb") as handle:
    handle.write(buf)
print("cubin", n, "bytes")
