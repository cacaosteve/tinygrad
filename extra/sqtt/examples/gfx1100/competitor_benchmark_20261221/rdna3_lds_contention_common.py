# Held-out LDS contention controls: every wave of a 2/3/4/8-wave workgroup issues the same LDS op, so SIMD0 and SIMD1 overlap.
from test.amd.test_sqtt_cycle import TraceCase
from tinygrad.runtime.autogen.amd.rdna3.ins import v_lshlrev_b32_e32, ds_store_b32, ds_load_b32, ds_store_b64, ds_load_b64, s_waitcnt, \
  s_barrier, s_endpgm, s_getpc_b64, s_load_b64, s_mov_b32
from tinygrad.renderer.amd.dsl import v, s

import os
WAVES = tuple(int(x) for x in os.getenv("LDS_WAVES", "2,3,4,8").split(","))
KINDS = tuple(os.getenv("LDS_KINDS", "store_b32,load_b32,store_b64,load_b64,sync_b32").split(","))

def body(kind:str) -> list:
  # smem_<kind>: <kind> after a completed scalar load (custom_lds_sync starts with s_load_b64 + s_waitcnt lgkmcnt(0))
  # smemspace_<kind>: two SMEM loads separated by an unrelated SALU; smemfree_<kind>: an unrelated SALU between s_getpc and s_load
  if kind.startswith("smemspace_"):
    return [s_getpc_b64(s[2:3]), s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0), s_mov_b32(s[8], 0),
            s_load_b64(sdata=s[6:7], sbase=s[2:3], offset=8), s_waitcnt(simm16=0)] + body(kind[10:])
  if kind.startswith("smemfree_"):
    return [s_getpc_b64(s[2:3]), s_mov_b32(s[8], 0), s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0), s_waitcnt(simm16=0)] + body(kind[9:])
  if kind.startswith("smem_"): return [s_getpc_b64(s[2:3]), s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0), s_waitcnt(simm16=0)] + body(kind[5:])
  if kind == "store_b32": return [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0)]
  if kind == "load_b32": return [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0)]
  if kind == "store_b64": return [v_lshlrev_b32_e32(v[1], 3, v[0]), ds_store_b64(addr=v[1], data0=v[2:3]), s_waitcnt(simm16=0)]
  if kind == "load_b64": return [v_lshlrev_b32_e32(v[1], 3, v[0]), ds_load_b64(vdst=v[2:3], addr=v[1]), s_waitcnt(simm16=0)]
  if kind == "sync_b32":
    return [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0), s_barrier(),
            ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0)]
  raise ValueError(kind)

def build_case(kind:str, waves:int) -> TraceCase:
  return TraceCase(f"lds_contention_{kind}_w{waves}", body(kind) + [s_endpgm()], local_size=32 * waves)

def all_cases() -> list[TraceCase]: return [build_case(k, w) for k in KINDS for w in WAVES]
