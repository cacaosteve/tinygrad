from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v

WAVE_ID = (4 << 11) | 23
SIMD_ID = (1 << 11) | (8 << 6) | 23

def build_case(valu_count: int, salu_count: int, salu_kind: str) -> TraceCase:
  body = [s_getreg_b32(s[0], WAVE_ID), s_getreg_b32(s[1], SIMD_ID)]
  if salu_kind == 'chain': body += [s_lshl_b32(s[1], s[1], 2) for _ in range(salu_count)]
  elif salu_kind == 'move': body += [s_mov_b32(s[10 + i], i + 7) for i in range(salu_count)]
  else: raise ValueError(f'unknown SALU control: {salu_kind}')
  body += [s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)]
  body += [v_mov_b32_e32(v[i], i + 1) for i in range(4, 4 + valu_count)]
  body += [s_getreg_b32(s[3], WAVE_ID), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
          s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
          s_endpgm()]
  simd_guard = [s_getreg_b32(s[2], SIMD_ID), s_cmpk_eq_i32(s[2], 0),
                s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
  return TraceCase(f"multwave_getreg_{salu_kind}{salu_count}_valu{valu_count}", simd_guard + body, local_size=96, vgpr_count=16)
