"""O_DIRECT sequential write then read on the A2 disk, random (incompressible) data, timed per phase."""
import mmap, os, sys, time, threading
import numpy as np

path, gib = sys.argv[1], int(sys.argv[2])
blk = 64 << 20
n = gib * 16
src = mmap.mmap(-1, 256 << 20)
src[:] = np.random.default_rng(1).bytes(256 << 20)
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
t = time.perf_counter()
mv = memoryview(src)
for i in range(n):
    j = (i % 4) * blk
    os.pwrite(fd, mv[j:j + blk], i * blk)
os.fsync(fd); os.close(fd)
dt = time.perf_counter() - t
print(f"write {gib} GiB O_DIRECT 64M: {dt:.1f} s = {gib * 1073.741824 / dt:.0f} MB/s", flush=True)
for req in (64 << 20, 256 << 20):
    buf = mmap.mmap(-1, req)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    t = time.perf_counter()
    for off in range(0, gib << 30, req):
        os.preadv(fd, [buf], off)
    dt = time.perf_counter() - t
    os.close(fd)
    print(f"read  {gib} GiB O_DIRECT {req >> 20}M x1: {dt:.1f} s = {gib * 1073.741824 / dt:.0f} MB/s", flush=True)
# two requests in flight on one sequential stream (thread pair, adjacent chunks)
fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
lock = threading.Lock(); nxt = [0]
def worker():
    b = mmap.mmap(-1, blk)
    while True:
        with lock:
            off = nxt[0]; nxt[0] += blk
        if off >= (gib << 30): return
        os.preadv(fd, [b], off)
t = time.perf_counter()
ts = [threading.Thread(target=worker) for _ in range(2)]
[x.start() for x in ts]; [x.join() for x in ts]
dt = time.perf_counter() - t
os.close(fd)
print(f"read  {gib} GiB O_DIRECT 64M x2 in flight: {dt:.1f} s = {gib * 1073.741824 / dt:.0f} MB/s", flush=True)
os.remove(path)
