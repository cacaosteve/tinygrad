from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v

WAVE_ID = (4 << 11) | 23
SIMD_ID = (1 << 11) | (8 << 6) | 23

def build_case(order: str, salu_kind: str, salu_count: int, valu_count: int, sequence: str = 'salu_valu', guard_nops: int = 0) -> TraceCase:
  fields = {'wave': WAVE_ID, 'simd': SIMD_ID}
  if order not in ('wave_simd', 'simd_wave', 'wave_wave', 'simd_simd'):
    raise ValueError(f'unknown GETREG field order: {order}')
  body = [s_getreg_b32(s[i], fields[field]) for i, field in enumerate(order.split('_'))]
  if salu_kind == 'chain': salus = [s_lshl_b32(s[1], s[1], 2) for _ in range(salu_count)]
  elif salu_kind == 'move': salus = [s_mov_b32(s[10 + i], i + 7) for i in range(salu_count)]
  else: raise ValueError(f'unknown SALU control: {salu_kind}')
  valus = [v_mov_b32_e32(v[i], i + 1) for i in range(4, 4 + valu_count)]
  if sequence == 'salu_valu': body += salus + valus
  elif sequence == 'valu_salu': body += valus + salus
  elif sequence == 'salu_valu_interleave':
    for i in range(max(salu_count, valu_count)):
      if i < salu_count: body.append(salus[i])
      if i < valu_count: body.append(valus[i])
  elif sequence == 'valu_salu_interleave':
    for i in range(max(salu_count, valu_count)):
      if i < valu_count: body.append(valus[i])
      if i < salu_count: body.append(salus[i])
  else: raise ValueError(f'unknown instruction sequence: {sequence}')
  body += [s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)]
  body += [s_getreg_b32(s[3], WAVE_ID), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
          s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
          s_endpgm()]
  name = f'multwave_getreg_{order}_{salu_kind}{salu_count}_valu{valu_count}_{sequence}_guardnop{guard_nops}'
  simd_guard = [s_getreg_b32(s[2], SIMD_ID), s_cmpk_eq_i32(s[2], 0),
                s_cbranch_scc0(simm16=(sum(inst.size() for inst in body[:-1]) // 4) + guard_nops)]
  if guard_nops: simd_guard += [s_nop(0) for _ in range(guard_nops)]
  return TraceCase(name, simd_guard + body, local_size=96, vgpr_count=16)

def build_pair_gap_case(gap_kind: str, gap_count: int) -> TraceCase:
  wave_id, simd_id = WAVE_ID, SIMD_ID
  if gap_kind == 'nop': gap = [s_nop(0) for _ in range(gap_count)]
  elif gap_kind == 'move': gap = [s_mov_b32(s[10 + i], i + 7) for i in range(gap_count)]
  elif gap_kind == 'dependent': gap = [s_lshl_b32(s[0], s[0], 2) for _ in range(gap_count)]
  elif gap_kind == 'valu': gap = [v_mov_b32_e32(v[4 + i], i + 1) for i in range(gap_count)]
  else: raise ValueError(f'unknown GETREG gap kind: {gap_kind}')
  body = [s_getreg_b32(s[0], wave_id), *gap, s_getreg_b32(s[1], simd_id), s_endpgm()]
  name = f'multwave_getreg_pair_gap_{gap_kind}{gap_count}'
  branch_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=branch_words)]
  return TraceCase(name, guard + body, local_size=96, vgpr_count=16)

def build_wave_pad_case(target_wave_id: int, pad_kind: str, pad_count: int) -> TraceCase:
  wave_id, simd_id = WAVE_ID, SIMD_ID
  if pad_kind == 'nop': pad = [s_nop(0) for _ in range(pad_count)]
  elif pad_kind == 'delay': pad = [s_delay_alu(0) for _ in range(pad_count)]
  elif pad_kind == 'move': pad = [s_mov_b32(s[10 + i], i + 7) for i in range(pad_count)]
  elif pad_kind in ('dependent', 'dependent_s10'):
    reg = 0 if pad_kind == 'dependent' else 10
    pad = [s_lshl_b32(s[reg], s[reg], 2) for _ in range(pad_count)]
  elif pad_kind == 'valu': pad = [v_mov_b32_e32(v[12 + i], i + 1) for i in range(pad_count)]
  else: raise ValueError(f'unknown wave padding kind: {pad_kind}')
  body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target_wave_id),
          s_cbranch_scc0(simm16=len(pad)), *pad,
          s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
  name = f'multwave_getreg_wavepad_{target_wave_id}_{pad_kind}{pad_count}'
  outer_branch_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0), s_cbranch_scc0(simm16=outer_branch_words)]
  return TraceCase(name, guard + body, local_size=96, vgpr_count=24)

def build_wave_pad_tail_case(target_wave_id: int, pad_kind: str, pad_count: int, tail_nops: int) -> TraceCase:
  case = build_wave_pad_case(target_wave_id, pad_kind, pad_count)
  instructions = case.instructions[:-3] + [s_nop(0) for _ in range(tail_nops)] + case.instructions[-3:]
  return TraceCase(f'{case.name}_tailnop{tail_nops}', instructions, case.local_size, case.vgpr_count, case.normalize_exec_start)

def build_multwave_branch_target_case(skip_count: int, taken: bool) -> TraceCase:
  simd_id, wave_id = (1 << 11) | (8 << 6) | 23, (4 << 11) | 23
  target = 1 if taken else 0
  instructions = [s_getreg_b32(s[0], simd_id), s_cmpk_eq_i32(s[0], target), s_cbranch_scc0(simm16=skip_count),
                  *[s_nop(0) for _ in range(skip_count)], s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
  return TraceCase(f'multwave_branch_target_{"taken" if taken else "fallthrough"}_{skip_count}', instructions,
                   local_size=96, vgpr_count=16)

def build_multwave_minimal_branch_pad_case(target_wave_id: int, pad_kind: str, pad_count: int) -> TraceCase:
  wave_id, simd_id = WAVE_ID, SIMD_ID
  if pad_kind == 'nop': pad = [s_nop(0) for _ in range(pad_count)]
  elif pad_kind == 'move': pad = [s_mov_b32(s[10 + i], i + 7) for i in range(pad_count)]
  elif pad_kind == 'dependent': pad = [s_lshl_b32(s[0], s[0], 2) for _ in range(pad_count)]
  else: raise ValueError(f'unknown padding kind: {pad_kind}')
  body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target_wave_id), s_cbranch_scc0(simm16=len(pad)),
          *pad, s_getreg_b32(s[1], wave_id), s_endpgm()]
  body_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words)]
  return TraceCase(f'multwave_minimal_branchpad_{target_wave_id}_{pad_kind}{pad_count}', guard + body,
                   local_size=96, vgpr_count=16)

def build_multwave_uniform_branch_pad_case(pad_kind: str, pad_count: int) -> TraceCase:
  wave_id, simd_id = WAVE_ID, SIMD_ID
  if pad_kind == 'dependent': pad = [s_lshl_b32(s[2], s[2], 2) for _ in range(pad_count)]
  elif pad_kind == 'move': pad = [s_mov_b32(s[10 + i], i + 7) for i in range(pad_count)]
  elif pad_kind == 'nop': pad = [s_nop(0) for _ in range(pad_count)]
  elif pad_kind == 'valu': pad = [v_mov_b32_e32(v[12 + i], i + 1) for i in range(pad_count)]
  else: raise ValueError(f'unknown uniform padding kind: {pad_kind}')
  body = [*pad, s_getreg_b32(s[1], wave_id), s_endpgm()]
  body_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words)]
  return TraceCase(f'multwave_uniform_branchpad_{pad_kind}{pad_count}', guard + body,
                   local_size=96, vgpr_count=24)

def build_multwave_branch_phase_salu_case(target_wave_id: int, phase_nops: int, salu_kind: str, nop_position: str = 'before', extra_getreg: bool = False) -> TraceCase:
  wave_id, simd_id = WAVE_ID, SIMD_ID
  if salu_kind == 'move': salus = [s_mov_b32(s[10 + i], i + 7) for i in range(5)]
  elif salu_kind == 'dependent':
    reg = 0 if nop_position == 'before' else 3
    salus = [s_lshl_b32(s[reg], s[reg], 2) for _ in range(5)]
  else: raise ValueError(f'unknown SALU kind: {salu_kind}')
  nops = [s_nop(0) for _ in range(phase_nops)]
  if nop_position == 'before':
    body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target_wave_id), s_cbranch_scc0(simm16=phase_nops), *nops, *salus]
  elif nop_position == 'after':
    second_getreg = [s_getreg_b32(s[1], simd_id)] if extra_getreg else []
    body = [s_getreg_b32(s[0], wave_id), *second_getreg, *salus, s_cmpk_eq_i32(s[0], target_wave_id), s_cbranch_scc0(simm16=phase_nops), *nops]
  else: raise ValueError(f'unknown NOP position: {nop_position}')
  body += [s_getreg_b32(s[1], wave_id), s_endpgm()]
  body_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words)]
  return TraceCase(f'multwave_branch_phase_salu_{target_wave_id}_nop{phase_nops}_{salu_kind}5_{nop_position}_getreg{int(extra_getreg)}', guard + body,
                   local_size=96, vgpr_count=16)

def build_multwave_wave0_scalar_liveness_case(active_scalar: bool) -> TraceCase:
  return build_multwave_wave0_scalar_count_case(16 if active_scalar else 0)

def build_multwave_wave0_scalar_count_case(active_count: int, work_count: int = 16) -> TraceCase:
  if not 0 <= active_count <= work_count: raise ValueError(f'active scalar count {active_count} outside 0..{work_count}')
  wave_id, simd_id = WAVE_ID, SIMD_ID
  # Fixed-size region keeps wave 1's static and executed instruction stream identical as wave 0's live SALU work varies.
  wave0_work = [s_lshl_b32(s[3], s[3], 2) for _ in range(active_count)] + [s_nop(0) for _ in range(work_count - active_count)]
  body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 0), s_cbranch_scc0(simm16=work_count), *wave0_work,
          s_getreg_b32(s[1], wave_id), *[s_mov_b32(s[10 + i], i + 7) for i in range(5)], s_getreg_b32(s[4], wave_id), s_endpgm()]
  body_words = sum(inst.size() for inst in body[:-1]) // 4
  guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words)]
  return TraceCase(f'multwave_wave0_scalar_liveness_salu{active_count}_nop{work_count-active_count}', guard + body, local_size=96, vgpr_count=16)

