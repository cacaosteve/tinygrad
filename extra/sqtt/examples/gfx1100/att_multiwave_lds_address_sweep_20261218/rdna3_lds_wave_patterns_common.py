from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v

_STORE = {
  32: lambda: ds_store_b32(addr=v[8], data0=v[4]),
  64: lambda: ds_store_b64(addr=v[8], data0=v[4:5]),
  96: lambda: ds_store_b96(addr=v[8], data0=v[4:6]),
  128: lambda: ds_store_b128(addr=v[8], data0=v[4:7]),
}

def build_case(width: int, wave0_stride: int, wave1_stride: int, label: str) -> TraceCase:
  """Build a 96-thread kernel selecting lane stride by HW_ID1.WAVE_ID on SIMD0."""
  body = [
    s_getreg_b32(s[0], (4 << 11) | 23),
    s_getreg_b32(s[1], (1 << 11) | (8 << 6) | 23),
    s_lshl_b32(s[1], s[1], 2),
    s_or_b32(s[0], s[0], s[1]),
    s_lshl_b32(s[0], s[0], 12),
    *[v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)],
    s_getreg_b32(s[3], (4 << 11) | 23),
    s_cmpk_eq_i32(s[3], 0),
    s_mov_b32(s[4], wave0_stride),
    s_mov_b32(s[5], wave1_stride),
    s_cselect_b32(s[6], s[4], s[5]),
    v_mul_lo_u32(v[8], v[0], s[6]),
    v_add_nc_u32_e32(v[8], s[0], v[8]),
    _STORE[width](),
    s_waitcnt(simm16=0),
    s_endpgm(),
  ]
  # Keep SIMD1 out of the LDS instruction while retaining both SIMD0 wave slots.
  simd_field = (1 << 11) | (8 << 6) | 23
  guard = [s_getreg_b32(s[2], simd_field), s_cmpk_eq_i32(s[2], 0)]
  branch_words = sum(inst.size() for inst in body[:-1]) // 4
  return TraceCase(f"lds_store_b{width}_{label}", guard + [s_cbranch_scc0(simm16=branch_words)] + body,
                   local_size=96, vgpr_count=10)
