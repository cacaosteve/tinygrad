from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s

WAVE_ID = (4 << 11) | 23
SIMD_ID = (1 << 11) | (8 << 6) | 23

def build_multwave_wave0_scalar_phase_case(prefix_nops: int, active_count: int=8, work_count: int=16) -> TraceCase:
  if not 0 <= prefix_nops <= work_count - active_count:
    raise ValueError(f'prefix NOP count {prefix_nops} outside 0..{work_count-active_count}')
  region = [s_nop(0) for _ in range(prefix_nops)] + [s_lshl_b32(s[3], s[3], 2) for _ in range(active_count)]
  region += [s_nop(0) for _ in range(work_count - len(region))]
  body = [s_getreg_b32(s[0], WAVE_ID), s_cmpk_eq_i32(s[0], 0), s_cbranch_scc0(simm16=work_count), *region,
          s_getreg_b32(s[1], WAVE_ID), *[s_mov_b32(s[10 + i], i + 7) for i in range(5)], s_getreg_b32(s[4], WAVE_ID), s_endpgm()]
  body_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], SIMD_ID), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words)]
  return TraceCase(f'multwave_wave0_scalar_phase_salu{active_count}_prefixnop{prefix_nops}_work{work_count}', guard + body,
                   local_size=96, vgpr_count=16)
