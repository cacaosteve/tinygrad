# Compile real tinygrad kernels (elementwise, reduce, gemm, LDS) on the isolated snapshot under the mock AMD device and record
# each launch: name, code object, global/local size, buffer sizes and kernarg layout. Output: real_kernels.pkl in the cwd.
import os, pickle, sys
os.environ.setdefault("DEV", "MOCK+AMD:AMD")
from tinygrad import Tensor, dtypes
from tinygrad.runtime import ops_amd

LAUNCHES: list[dict] = []
_call = ops_amd.AMDProgram.__call__
def _record(self, *bufs, global_size=(1, 1, 1), local_size=(1, 1, 1), vals=(), wait=False, timeout=None):
  LAUNCHES.append({"name": self.name, "lib": bytes(self.lib), "global_size": tuple(global_size), "local_size": tuple(local_size),
                   "buf_sizes": [b.size for b in bufs], "vals": tuple(vals), "rsrc1": self.rsrc1, "rsrc2": self.rsrc2,
                   "kernarg_size": self.kernargs_segment_size})
  return _call(self, *bufs, global_size=global_size, local_size=local_size, vals=vals, wait=wait, timeout=timeout)
ops_amd.AMDProgram.__call__ = _record

N = 512
def realize(tag:str, fn):
  a, b = Tensor.ones(N, N, dtype=dtypes.float).contiguous().realize(), Tensor.ones(N, N, dtype=dtypes.float).contiguous().realize()
  start = len(LAUNCHES)
  fn(a, b).realize()
  for l in LAUNCHES[start:]: l["tag"] = tag

if os.getenv("HELDOUT"):
  # held-out reduce shapes and sizes, never used to derive cycle-model rules
  def shaped(tag:str, shape:tuple[int, ...], fn):
    x = Tensor.ones(*shape, dtype=dtypes.float).contiguous().realize()
    start = len(LAUNCHES)
    fn(x).realize()
    for l in LAUNCHES[start:]: l["tag"] = tag
  shaped("reduce", (256, 1024), lambda x: x.sum(axis=1))
  shaped("reduce", (1024, 256), lambda x: x.sum(axis=1))
  shaped("reduce", (300, 700), lambda x: x.sum(axis=1))
  shaped("reduce", (512, 512), lambda x: x.max(axis=1))
  shaped("reduce", (512, 512), lambda x: x.sum(axis=0))
  shaped("lds_reduce", (1024 * 1024,), lambda x: x.sum())
  shaped("lds_reduce", (65536,), lambda x: x.sum())
  shaped("lds_reduce", (100000,), lambda x: x.max())
  shaped("lds_reduce", (4096, 64), lambda x: x.mean())
else:
  realize("elementwise", lambda a, b: (a * 2 + b).exp2())
  realize("reduce", lambda a, b: a.sum(axis=1))
  realize("gemm", lambda a, b: a @ b)
  realize("lds_reduce", lambda a, b: a.reshape(N * N).sum())
LAUNCHES = [l for l in LAUNCHES if "tag" in l]
for l in LAUNCHES: print(l["tag"], l["name"], l["global_size"], l["local_size"], l["buf_sizes"], l["vals"], len(l["lib"]))
with open(sys.argv[1] if len(sys.argv) > 1 else "real_kernels.pkl", "wb") as f: pickle.dump(LAUNCHES, f)
