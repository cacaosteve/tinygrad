# Run one SQTT timing model on every exported case and save decoded per-wave issue times.
# Run from inside the model's own worktree so its emulator, encoder and decoder are used:
#   cd <tree> && PYTHONPATH=. python <this dir>/run_model.py <model> <cases.pkl> <out.pkl>
# models: ours (codex/rdna3-sqtt-emulator or 227c06c34), pr19670, pr19862, pr19627
import ctypes, os, pathlib, pickle, sys, time, traceback
os.environ.update(SQTT_SIMD_SEL="0", SQTT_SA_SEL="0", SQTT_WGP_SEL="0")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sqtt_waves import blob_waves

ARG_BUFS = [ctypes.create_string_buffer(1 << 22) for _ in range(8)]
ARGS_RAW = ctypes.create_string_buffer(256)
ARGS = (ctypes.c_uint64 * 16).from_address((ctypes.addressof(ARGS_RAW) + 63) & ~63)
for i, b in enumerate(ARG_BUFS): ARGS[i] = ctypes.addressof(b)

def ceildiv(a:int, b:int) -> int: return -(-a // b)
def prod(xs) -> int: return xs[0] * xs[1] * xs[2]
def dims(x) -> tuple: return tuple(x) if isinstance(x, (tuple, list)) else (x, 1, 1)

def run_ours(code:bytes, gl:tuple, lc:tuple, rsrc1:int, rsrc2:int) -> bytes:
  from tinygrad.helpers import Context
  from test.mockgpu.amd.emu import run_asm, sqtt_traces
  buf = ctypes.create_string_buffer(code, len(code))
  sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), *gl, *lc, ctypes.addressof(ARGS), rsrc2=rsrc2)
  return sqtt_traces.pop()

def run_pr19670(code:bytes, gl:tuple, lc:tuple, rsrc1:int, rsrc2:int) -> bytes:
  from test.mockgpu.amd.emu import run_asm
  from test.mockgpu.amd.sqtt import trace_dispatch, CUS
  buf, steps = ctypes.create_string_buffer(code, len(code)), []
  assert run_asm(ctypes.addressof(buf), len(code), *gl, *lc, ctypes.addressof(ARGS), rsrc2, 0, "rdna3", "asm",
                 trace=steps, trace_every=CUS, trace_ses=1) == 0
  return trace_dispatch(steps, list(lc), rsrc2, 1)[0]

def run_pr19862(code:bytes, gl:tuple, lc:tuple, rsrc1:int, rsrc2:int) -> bytes:
  from test.mockgpu.amd.emu import run_asm
  from test.mockgpu.amd.sqtt import simulate_dispatch, encode_sqtt, cu_schedule
  buf, trace_out = ctypes.create_string_buffer(code, len(code)), []
  n_wg, wg_waves, wg_stride = prod(gl), ceildiv(prod(lc), 32), len(cu_schedule([0xffffffff] * 6))
  max_wgs = min(max(1, (n_wg - 1) // wg_stride + 1), max(1, 4096 // wg_waves))
  assert run_asm(ctypes.addressof(buf), len(code), *gl, *lc, ctypes.addressof(ARGS), rsrc2, 0, "rdna3", "asm",
                 trace_out=trace_out, trace_wg_stride=wg_stride, trace_max_wgs=max_wgs, trace_wg_offsets=[0]) == 0
  evs = simulate_dispatch(code, list(gl), list(lc), trace_out, wg_stride, simd_sel=0, base_t=200, cu=0, wg_offset=0, rsrc1=rsrc1, rsrc2=rsrc2)
  return encode_sqtt(evs, simd_sel=0)

def run_pr19627(code:bytes, gl:tuple, lc:tuple, rsrc1:int, rsrc2:int) -> bytes:
  from test.mockgpu.amd.emu import run_asm
  from test.mockgpu.amd.sqtt import build_se_sqtt
  n_wg, n_se, n_waves, trace_words = prod(gl), 6, ceildiv(prod(lc), 32), 65536
  trace_wgs = min(n_wg, n_se)
  trace_mv = memoryview(bytearray((trace_wgs + 1) * n_waves * trace_words * 4)).cast("I")
  buf = ctypes.create_string_buffer(code, len(code))
  assert run_asm(ctypes.addressof(buf), len(code), *gl, *lc, ctypes.addressof(ARGS), rsrc2, 0, "rdna3", "asm",
                 trace_mv, trace_words, trace_wgs) == 0
  wtraces = [trace_mv[w * trace_words:(w + 1) * trace_words] for w in range(n_waves)]
  return build_se_sqtt(code, wtraces, ceildiv(n_wg, n_se), n_waves, True, 0)

MODELS = {"ours": run_ours, "pr19670": run_pr19670, "pr19862": run_pr19862, "pr19627": run_pr19627}

def main():
  model, cases_path, out_path = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
  only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
  fn, cases = MODELS[model], pickle.loads(cases_path.read_bytes())["cases"]
  out, t0, errors = {}, time.time(), 0
  for name, c in cases.items():
    if only is not None and name.split(":")[0] not in only: continue
    rsrc1 = c.get("rsrc1", (ceildiv(c["vgpr_count"], 8) - 1) & 0x3f)
    try:
      blob = fn(c["code"], dims(c["global_size"]), dims(c["local_size"]), rsrc1, c["rsrc2"])
      out[name] = {"waves": blob_waves(blob), "blob": blob}
    except Exception as e:
      errors += 1
      out[name] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=4)}
  out_path.write_bytes(pickle.dumps(out))
  print(f"{model}: {len(out)} cases, {errors} errors, {time.time() - t0:.1f}s -> {out_path}")

if __name__ == "__main__": main()
