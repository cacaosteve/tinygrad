from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v

WAVE_ID = (4 << 11) | 23
SIMD_ID = (1 << 11) | (8 << 6) | 23

def build_case(mode: str) -> TraceCase:
  if mode.startswith("salu_chain"):
    count = int(mode.removeprefix("salu_chain"))
    instructions = [s_getreg_b32(s[0], WAVE_ID)]
    instructions += [s_lshl_b32(s[0], s[0], 2) for _ in range(count)]
    instructions += [s_getreg_b32(s[1], SIMD_ID), s_endpgm()]
    return TraceCase(f"getreg_{mode}", instructions, local_size=32)
  if mode.startswith("wave_valu"):
    count = int(mode.removeprefix("wave_valu").removesuffix("_simd"))
    instructions = [s_getreg_b32(s[0], WAVE_ID)]
    instructions += [v_mov_b32_e32(v[i], i + 1) for i in range(4, 4 + count)]
    instructions += [s_getreg_b32(s[1], SIMD_ID)]
    instructions += [s_mov_b32(s[2], 7), s_endpgm()]
    return TraceCase(f"getreg_{mode}", instructions, local_size=32)
  if mode.startswith("mixed_salu3_valu"):
    count = int(mode.removeprefix("mixed_salu3_valu"))
    instructions = [s_getreg_b32(s[0], WAVE_ID), s_getreg_b32(s[1], SIMD_ID), s_lshl_b32(s[1], s[1], 2),
                    s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)]
    instructions += [v_mov_b32_e32(v[i], i + 1) for i in range(4, 4 + count)]
    instructions += [s_getreg_b32(s[3], WAVE_ID), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
                    s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
                    ds_store_b32(addr=v[8], data0=v[4]), s_waitcnt(simm16=0), s_endpgm()]
    return TraceCase(f"getreg_{mode}", instructions, local_size=32, vgpr_count=10)
  instructions = {
    "wave_then_simd": [s_getreg_b32(s[0], WAVE_ID), s_getreg_b32(s[1], SIMD_ID)],
    "simd_then_wave": [s_getreg_b32(s[0], SIMD_ID), s_getreg_b32(s[1], WAVE_ID)],
    "wave_then_wave": [s_getreg_b32(s[0], WAVE_ID), s_getreg_b32(s[1], WAVE_ID)],
    "simd_then_simd": [s_getreg_b32(s[0], SIMD_ID), s_getreg_b32(s[1], SIMD_ID)],
    "wave_then_mov": [s_getreg_b32(s[0], WAVE_ID), s_mov_b32(s[1], 3)],
    "simd_then_mov": [s_getreg_b32(s[0], SIMD_ID), s_mov_b32(s[1], 3)],
    "wave_mov_simd": [s_getreg_b32(s[0], WAVE_ID), s_mov_b32(s[1], 3), s_getreg_b32(s[2], SIMD_ID)],
    "simd_mov_wave": [s_getreg_b32(s[0], SIMD_ID), s_mov_b32(s[1], 3), s_getreg_b32(s[2], WAVE_ID)],
    "wave_mov2_simd": [s_getreg_b32(s[0], WAVE_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_getreg_b32(s[3], SIMD_ID)],
    "simd_mov2_wave": [s_getreg_b32(s[0], SIMD_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_getreg_b32(s[3], WAVE_ID)],
    "wave_mov3_simd": [s_getreg_b32(s[0], WAVE_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_mov_b32(s[3], 9), s_getreg_b32(s[4], SIMD_ID)],
    "simd_mov3_wave": [s_getreg_b32(s[0], SIMD_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_mov_b32(s[3], 9), s_getreg_b32(s[4], WAVE_ID)],
    "wave_mov4_simd": [s_getreg_b32(s[0], WAVE_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_mov_b32(s[3], 9), s_mov_b32(s[4], 11), s_getreg_b32(s[5], SIMD_ID)],
    "simd_mov4_wave": [s_getreg_b32(s[0], SIMD_ID), s_mov_b32(s[1], 3), s_mov_b32(s[2], 5), s_mov_b32(s[3], 9), s_mov_b32(s[4], 11), s_getreg_b32(s[5], WAVE_ID)],
  }[mode]
  instructions += [s_mov_b32(s[2], 7), s_endpgm()]
  return TraceCase(f"getreg_{mode}", instructions, local_size=32)
