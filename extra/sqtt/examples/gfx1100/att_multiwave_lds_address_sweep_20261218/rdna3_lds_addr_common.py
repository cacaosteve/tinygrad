from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v

_STORE = {
  32: (4, lambda: ds_store_b32(addr=v[8], data0=v[4])),
  64: (8, lambda: ds_store_b64(addr=v[8], data0=v[4:5])),
  96: (12, lambda: ds_store_b96(addr=v[8], data0=v[4:6])),
  128: (16, lambda: ds_store_b128(addr=v[8], data0=v[4:7])),
}
_PATTERN = {"broadcast": 0, "contiguous": None, "bank_stride": 128}

def build_case(width: int, pattern: str, local_size: int) -> TraceCase:
  store_width, make_store = _STORE[width]
  stride = _PATTERN[pattern]
  stride = store_width if stride is None else stride
  # HW_ID1.WAVE_ID and SIMD_ID give each wave a 4KiB region. V0 is the X work-item ID.
  body = [
    s_getreg_b32(s[0], (4 << 11) | 23),
    s_getreg_b32(s[1], (1 << 11) | (8 << 6) | 23),
    s_lshl_b32(s[1], s[1], 2),
    s_or_b32(s[0], s[0], s[1]),
    s_lshl_b32(s[0], s[0], 12),
    *[v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)],
    v_mul_lo_u32(v[8], v[0], stride),
    v_add_nc_u32_e32(v[8], s[0], v[8]),
    make_store(),
    s_waitcnt(simm16=0),
    s_endpgm(),
  ]
  # A 96-thread workgroup places one wave on SIMD1. Skip its LDS operation so only SIMD0
  # contributes LDS traffic while the two selected-SIMD0 slots are being compared.
  simd_field = (1 << 11) | (8 << 6) | 23
  guard = [s_getreg_b32(s[2], simd_field), s_cmpk_eq_i32(s[2], 0)]
  branch_words = sum(inst.size() for inst in body[:-1]) // 4
  instructions = guard + [s_cbranch_scc0(simm16=branch_words)] + body
  return TraceCase(f"lds_store_b{width}_{pattern}", instructions, local_size=local_size, vgpr_count=10)
