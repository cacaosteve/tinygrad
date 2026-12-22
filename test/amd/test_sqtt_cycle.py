#!/usr/bin/env python3
import ctypes, os, random, re, unittest
from dataclasses import dataclass
from typing import Iterable

from tinygrad.helpers import Context, Target, getenv
from tinygrad.renderer.amd.sqtt import (ALUEXEC, IMMEDIATE, IMMEDIATE_MASK, INST, INST_RDNA4, TS_DELTA_OR_MARK, VALUINST, VMEMEXEC, WAVEEND,
  WAVEEND_RDNA4, WAVERDY, WAVESTART, WAVESTART_RDNA4, AluSrc, InstOp, decode)
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from tinygrad.runtime.autogen.amd.rdna3.enum import HWREG as HWREG_RDNA3, VOPDOp
from test.mockgpu.amd.emu import PC_INSTS, run_asm, sqtt_traces
from test.mockgpu.amd.sqtt_enc import RDNA3SQTTTraceBuilder, _op_name

# Keep enough LDS for multiwave traces that derive per-wave bases in 4 KiB steps.
_RSRC2_WITH_LDS = 0x19c | (128 << 15)

@dataclass(frozen=True)
class TraceCase:
  name: str
  instructions: list
  local_size: int = 1
  vgpr_count: int = 16
  normalize_exec_start: bool = False

def _arithmetic_corpus_case(seed: int) -> TraceCase:
  rng, instructions = random.Random(seed), []
  for _ in range(10):
    op = rng.randrange(7)
    if op == 0: instructions.append(s_mov_b32(s[rng.randrange(4)], rng.randrange(1, 32)))
    elif op == 1: instructions.append(s_add_u32(s[rng.randrange(4)], s[rng.randrange(4)], rng.randrange(1, 4)))
    elif op == 2: instructions.append(s_mul_i32(s[rng.randrange(4)], s[rng.randrange(4)], s[rng.randrange(4)]))
    elif op == 3: instructions.append(v_mov_b32_e32(v[rng.randrange(8)], rng.randrange(1, 32)))
    elif op == 4: instructions.append(v_add_f32_e32(v[rng.randrange(8)], v[rng.randrange(8)], v[rng.randrange(8)]))
    elif op == 5: instructions.append(v_lshlrev_b64(v[8:9], rng.randrange(1, 8), v[0:1]))
    else: instructions.append(v_rcp_f32_e32(v[rng.randrange(8)], v[rng.randrange(8)]))
  return TraceCase(f"arithmetic_corpus_{seed}", instructions + [s_endpgm()], local_size=32)

def _initialized_salu_corpus_case(seed: int) -> TraceCase:
  rng = random.Random(seed)
  instructions = [s_mov_b32(s[i], i+1) for i in range(4)]
  for _ in range(8):
    op = rng.randrange(3)
    if op == 0: instructions.append(s_mov_b32(s[rng.randrange(4)], rng.randrange(1, 32)))
    elif op == 1: instructions.append(s_add_u32(s[rng.randrange(4)], s[rng.randrange(4)], rng.randrange(1, 4)))
    else: instructions.append(s_mul_i32(s[rng.randrange(4)], s[rng.randrange(4)], s[rng.randrange(4)]))
  return TraceCase(f"initialized_salu_corpus_{seed}", instructions + [s_endpgm()], local_size=32)

def _initialized_mixed_corpus_case(seed: int) -> TraceCase:
  rng = random.Random(seed)
  instructions = [s_mov_b32(s[i], i+1) for i in range(4)] + [v_mov_b32_e32(v[i], i+1) for i in range(10)]
  for _ in range(10):
    op = rng.randrange(7)
    if op == 0: instructions.append(s_mov_b32(s[rng.randrange(4)], rng.randrange(1, 32)))
    elif op == 1: instructions.append(s_add_u32(s[rng.randrange(4)], s[rng.randrange(4)], rng.randrange(1, 4)))
    elif op == 2: instructions.append(s_mul_i32(s[rng.randrange(4)], s[rng.randrange(4)], s[rng.randrange(4)]))
    elif op == 3: instructions.append(v_mov_b32_e32(v[rng.randrange(8)], rng.randrange(1, 32)))
    elif op == 4: instructions.append(v_add_f32_e32(v[rng.randrange(8)], v[rng.randrange(8)], v[rng.randrange(8)]))
    elif op == 5: instructions.append(v_lshlrev_b64(v[8:9], rng.randrange(1, 8), v[0:1]))
    else: instructions.append(v_rcp_f32_e32(v[rng.randrange(8)], v[rng.randrange(8)]))
  return TraceCase(f"initialized_mixed_corpus_{seed}", instructions + [s_endpgm()], local_size=32)

def _salu_refill_forward_case(name: str, second_src: int) -> TraceCase:
  instructions = [s_mov_b32(s[i], i+1) for i in range(4)] + [v_mov_b32_e32(v[i], i+1) for i in range(10)] + [
    v_add_f32_e32(v[6], v[1], v[5]), v_rcp_f32_e32(v[7], v[0]), s_add_u32(s[1], s[0], 1), s_add_u32(s[1], s[1], 1),
    s_add_u32(s[3], s[3], 1), v_rcp_f32_e32(v[0], v[1]), s_add_u32(s[3], s[1], 1), v_mov_b32_e32(v[7], 1),
    v_rcp_f32_e32(v[4], v[3]), s_mul_i32(s[0], s[3], s[second_src]), s_endpgm()]
  return TraceCase(name, instructions, local_size=32)

@dataclass(frozen=True)
class NormalizedSQTTEvent:
  time: int
  kind: str
  wave: int|None
  pc: int|None
  op: str|None

  def without_time(self) -> tuple[str, int|None, int|None, str|None]:
    return (self.kind, self.wave, self.pc, self.op)

def _emulated(case: TraceCase) -> bool: return not any(_op_name(i).startswith(PC_INSTS) for i in case.instructions)

def _run_mock_blob(case: TraceCase, args_ptr: int=0) -> bytes:
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1):
    run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, args_ptr, rsrc2=_RSRC2_WITH_LDS)
  assert len(sqtt_traces) == 1
  return sqtt_traces.pop()

def _run_mock_trace(case: TraceCase, args_ptr: int=0) -> list[NormalizedSQTTEvent]:
  return normalize_mock_trace(_run_mock_blob(case, args_ptr), case.instructions)

def _pc_map(instructions: list) -> dict[int, object]:
  pc, ret = 0, {}
  for inst in instructions:
    ret[pc] = inst
    pc += inst.size()
  return ret

def _trace_silent_inst(inst) -> bool:
  return isinstance(inst, SOPP) and inst.op == SOPPOp.S_DELAY_ALU

def _next_trace_pc(pc: int, pc_map: dict[int, object]) -> int:
  while pc in pc_map and _trace_silent_inst(pc_map[pc]): pc += pc_map[pc].size()
  return pc

def _advance_pc(pc: int, inst, pkt: INST|VALUINST|IMMEDIATE, returns: list[int]) -> int:
  if isinstance(pkt, INST) and pkt.op == InstOp.JUMP:
    x = getattr(inst, "simm16") & 0xffff
    return pc + inst.size() + (x - 0x10000 if x & 0x8000 else x) * 4
  if isinstance(pkt, INST) and pkt.op == InstOp.CALL:
    if getattr(getattr(inst, "op", None), "name", "") == "S_CALL_B64":
      returns.append(pc + inst.size())
      x = getattr(inst, "simm16") & 0xffff
      return pc + inst.size() + (x - 0x10000 if x & 0x8000 else x) * 4
    if returns: return returns.pop()
  return pc + inst.size()

def _rebase(events: Iterable[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  ret = list(events)
  base = min((e.time for e in ret), default=0)
  return [NormalizedSQTTEvent(e.time - base, e.kind, e.wave, e.pc, e.op) for e in ret]

def _selected_trace_slot(pkt) -> bool:
  return pkt.simd == getenv("SQTT_SIMD_SEL", 0) and pkt.sa == getenv("SQTT_SA_SEL", 0) and pkt.wgp == getenv("SQTT_WGP_SEL", 0)

def _filter_exec_to_wave_lifetimes(events: list[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  starts, lifetimes = {}, []
  for event in events:
    if event.kind == "WAVESTART" and event.wave is not None: starts[event.wave] = event.time
    elif event.kind == "WAVEEND" and event.wave is not None and event.wave in starts:
      lifetimes.append((starts.pop(event.wave), event.time))
  if not lifetimes: return events
  return [event for event in events if event.kind not in {"ALUEXEC", "VMEMEXEC"} or
          any(start <= event.time <= end for start, end in lifetimes)]

def normalize_controlled_hardware_trace(blob: bytes, instructions: list) -> list[NormalizedSQTTEvent]:
  pc_map, wave_pc, wave_returns, events = _pc_map(instructions), {}, {}, []
  for pkt in decode(blob):
    if isinstance(pkt, (WAVESTART, WAVESTART_RDNA4)):
      if not _selected_trace_slot(pkt): continue
      wave_pc[pkt.wave] = 0
      wave_returns[pkt.wave] = []
      events.append(NormalizedSQTTEvent(pkt._time, "WAVESTART", pkt.wave, None, None))
    elif isinstance(pkt, (WAVEEND, WAVEEND_RDNA4)):
      if not _selected_trace_slot(pkt): continue
      events.append(NormalizedSQTTEvent(pkt._time, "WAVEEND", pkt.wave, wave_pc.pop(pkt.wave, None), None))
      wave_returns.pop(pkt.wave, None)
    elif isinstance(pkt, WAVERDY):
      for wave in range(16):
        if pkt.mask & (1 << wave): events.append(NormalizedSQTTEvent(pkt._time, "WAVERDY", wave, None, None))
    elif isinstance(pkt, (INST, INST_RDNA4)) and pkt.wave in wave_pc:
      try: op = pkt.op
      except ValueError: continue
      if op.name.startswith("OTHER_"): continue
      pc = _next_trace_pc(wave_pc[pkt.wave], pc_map)
      events.append(NormalizedSQTTEvent(pkt._time, "INST", pkt.wave, pc, op.name))
      wave_pc[pkt.wave] = _advance_pc(pc, pc_map[pc], pkt, wave_returns[pkt.wave])
    elif isinstance(pkt, (VALUINST, IMMEDIATE)) and pkt.wave in wave_pc:
      pc = _next_trace_pc(wave_pc[pkt.wave], pc_map)
      events.append(NormalizedSQTTEvent(pkt._time, type(pkt).__name__.removesuffix("_MASK"), pkt.wave, pc, None))
      wave_pc[pkt.wave] = _advance_pc(pc, pc_map[pc], pkt, wave_returns[pkt.wave])
    elif isinstance(pkt, IMMEDIATE_MASK):
      for wave in range(16):
        if (pkt.mask & (1 << wave)) and wave in wave_pc:
          pc = _next_trace_pc(wave_pc[wave], pc_map)
          events.append(NormalizedSQTTEvent(pkt._time, "IMMEDIATE", wave, pc, None))
          wave_pc[wave] = _advance_pc(pc, pc_map[pc], pkt, wave_returns[wave])
    elif isinstance(pkt, ALUEXEC):
      events.append(NormalizedSQTTEvent(pkt._time, "ALUEXEC", None, None, pkt.src.name))
    elif isinstance(pkt, VMEMEXEC):
      events.append(NormalizedSQTTEvent(pkt._time, "VMEMEXEC", None, None, pkt.src.name))
  return _rebase(_filter_exec_to_wave_lifetimes(events))

def normalize_mock_trace(blob: bytes, instructions: list) -> list[NormalizedSQTTEvent]:
  pc_map, wave_pc, wave_returns, events = _pc_map(instructions), {}, {}, []
  for pkt in decode(blob):
    if isinstance(pkt, WAVESTART):
      if not _selected_trace_slot(pkt): continue
      wave_pc[pkt.wave] = 0
      wave_returns[pkt.wave] = []
      events.append(NormalizedSQTTEvent(pkt._time, "WAVESTART", pkt.wave, None, None))
    elif isinstance(pkt, WAVEEND):
      if not _selected_trace_slot(pkt): continue
      events.append(NormalizedSQTTEvent(pkt._time, "WAVEEND", pkt.wave, wave_pc.pop(pkt.wave), None))
      wave_returns.pop(pkt.wave)
    elif isinstance(pkt, WAVERDY):
      for wave in range(16):
        if pkt.mask & (1 << wave): events.append(NormalizedSQTTEvent(pkt._time, "WAVERDY", wave, None, None))
    elif isinstance(pkt, INST) and not pkt.op.name.startswith("OTHER_"):
      pc = _next_trace_pc(wave_pc[pkt.wave], pc_map)
      events.append(NormalizedSQTTEvent(pkt._time, "INST", pkt.wave, pc, pkt.op.name))
      wave_pc[pkt.wave] = _advance_pc(pc, pc_map[pc], pkt, wave_returns[pkt.wave])
    elif isinstance(pkt, (VALUINST, IMMEDIATE)):
      pc = _next_trace_pc(wave_pc[pkt.wave], pc_map)
      events.append(NormalizedSQTTEvent(pkt._time, type(pkt).__name__, pkt.wave, pc, None))
      wave_pc[pkt.wave] = _advance_pc(pc, pc_map[pc], pkt, wave_returns[pkt.wave])
    elif isinstance(pkt, ALUEXEC):
      events.append(NormalizedSQTTEvent(pkt._time, "ALUEXEC", None, None, pkt.src.name))
    elif isinstance(pkt, VMEMEXEC):
      events.append(NormalizedSQTTEvent(pkt._time, "VMEMEXEC", None, None, pkt.src.name))
  return _rebase(events)

def _asm_source(case: TraceCase) -> str:
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  byte_str = ', '.join(f'0x{x:02x}' for x in code)
  name = "sqtt_" + re.sub(r"[^0-9A-Za-z_]", "_", case.name)
  return f""".text
.globl {name}
.p2align 8
.type {name},@function
{name}:
.byte {byte_str}

.rodata
.p2align 6
.amdhsa_kernel {name}
  .amdhsa_next_free_vgpr {case.vgpr_count}
  .amdhsa_next_free_sgpr 16
  .amdhsa_wavefront_size32 1
  .amdhsa_workgroup_processor_mode 0
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_kernarg_size 0
  .amdhsa_group_segment_fixed_size 65536
  .amdhsa_private_segment_fixed_size 0
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 0
amdhsa.kernels:
  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: 0
    .group_segment_fixed_size: 65536
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 32
    .sgpr_count: 16
    .vgpr_count: {case.vgpr_count}
    .max_flat_workgroup_size: 1024
...
.end_amdgpu_metadata
"""

def _run_hardware_trace(case: TraceCase, require_instructions: bool=True, min_instructions: int=1) -> list[NormalizedSQTTEvent]:
  from tinygrad import Device
  from tinygrad.device import Compiled, ProfileDeviceEvent, ProfileProgramEvent, TinyELF
  from tinygrad.runtime.support.compiler_amd import HIPCompiler

  dev = Device["AMD"]
  dev.synchronize()
  Compiled.profile_events[:] = [e for e in Compiled.profile_events if isinstance(e, ProfileDeviceEvent)]

  compiler = HIPCompiler(dev.arch)  # type: ignore[attr-defined]
  name = "sqtt_" + re.sub(r"[^0-9A-Za-z_]", "_", case.name)
  lib = compiler.compile(_asm_source(case))
  prg = dev.runtime(TinyELF(lib, name, Target("AMD", arch=dev.arch), ()))

  for _ in range(getenv("SQTT_CYCLE_HW_WARMUP", 5)):
    Compiled.profile_events[:] = [e for e in Compiled.profile_events if isinstance(e, (ProfileDeviceEvent, ProfileProgramEvent))]
    prg(global_size=(1, 1, 1), local_size=(case.local_size, 1, 1), wait=True)
    dev.synchronize()

  best: list[NormalizedSQTTEvent] = []
  for _ in range(max(1, getenv("SQTT_CYCLE_HW_RETRIES", 4))):
    Compiled.profile_events[:] = [e for e in Compiled.profile_events if isinstance(e, (ProfileDeviceEvent, ProfileProgramEvent))]
    prg(global_size=(1, 1, 1), local_size=(case.local_size, 1, 1), wait=True)
    dev.synchronize()
    programs = {e.tag: e for e in Compiled.profile_events if isinstance(e, ProfileProgramEvent) and e.tag is not None}
    sqtt_events = [e for e in Compiled.profile_events if type(e).__name__ == "ProfileSQTTEvent" and e.itrace and e.kern in programs]
    traces = [normalize_controlled_hardware_trace(e.blob, case.instructions) for e in sqtt_events]
    traces = [t for t in traces if any(e.kind == "WAVESTART" for e in t)]
    if not traces: continue
    ret = max(traces, key=len)
    if len(ret) > len(best): best = ret
    if not require_instructions or sum(e.kind in {"INST", "VALUINST", "IMMEDIATE"} for e in ret) >= min_instructions: return ret
  if not best:
    raise unittest.SkipTest("hardware SQTT produced no wave lifecycle trace; run single-process with DEV=AMD VIZ=2 and SQTT_LIMIT_SE=1")
  raise unittest.SkipTest("hardware SQTT captured wave lifecycle but no instruction packets on this driver/interface")

def _first_mismatch(got: list[NormalizedSQTTEvent], expected: list[NormalizedSQTTEvent], *, check_time: bool, case: TraceCase) -> str|None:
  pc_map = _pc_map(case.instructions)
  for i, (g, e) in enumerate(zip(got, expected)):
    if (g != e if check_time else g.without_time() != e.without_time()):
      inst = pc_map.get(e.pc if e.pc is not None else g.pc)
      return f"event {i}\n  hardware: {g}\n  expected: {e}\n  decoded: {inst}"
  if len(got) != len(expected): return f"event count mismatch: hardware={len(got)} expected={len(expected)}\n  hardware={got}\n  expected={expected}"
  return None

def _instruction_events(events: Iterable[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  return [e for e in events if e.kind in {"INST", "VALUINST", "IMMEDIATE"}]

def _timed_events(events: Iterable[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  ret = [e for e in events if e.kind in {"INST", "VALUINST", "IMMEDIATE", "ALUEXEC", "VMEMEXEC"}]
  return _rebase(ret)

def _wave_issue_gaps(case: TraceCase, args_ptr: int=0) -> dict[int, list[int]]:
  issues: dict[int, list[int]] = {}
  for e in _instruction_events(_run_mock_trace(case, args_ptr)):
    if e.wave is not None: issues.setdefault(e.wave, []).append(e.time)
  return {w: [b - a for a, b in zip(t, t[1:])] for w, t in issues.items()}

def _normalize_exec_start(events: list[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  base = next((e.time for e in events if e.kind in {"ALUEXEC", "VMEMEXEC"}), 0)
  return [NormalizedSQTTEvent(e.time - base if e.kind in {"ALUEXEC", "VMEMEXEC"} else e.time, e.kind, e.wave, e.pc, e.op) for e in events]

def _structural_events(events: Iterable[NormalizedSQTTEvent]) -> list[NormalizedSQTTEvent]:
  return [e for e in events if e.kind not in {"ALUEXEC", "VMEMEXEC", "WAVEEND"}]

CASES: dict[str, tuple[TraceCase, list[NormalizedSQTTEvent]]] = {
  "salu_chain": (TraceCase("salu_chain", [s_mov_b32(s[0], 1), s_add_u32(s[1], s[0], 2), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(2, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(4, "WAVEEND", 0, 8, None),
  ]),
  "salu_mul_i32": (TraceCase("salu_mul_i32", [
    s_mul_i32(s[0], s[1], s[2]), s_delay_alu(11), s_add_u32(s[3], s[0], 1), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(4, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(6, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(7, "WAVEEND", 0, 12, None),
  ]),
  "salu_mul_hi": (TraceCase("salu_mul_hi", [
    s_mul_hi_u32(s[0], s[1], s[2]), s_delay_alu(11), s_add_u32(s[3], s[0], 1), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(4, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(6, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(7, "WAVEEND", 0, 12, None),
  ]),
  "salu_saveexec": (TraceCase("salu_saveexec", [
    s_mov_b32(s[2], -1), s_and_saveexec_b32(s[0], s[2]), s_mov_b32(s[1], 1), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 4, "SALU_WR_EXEC"), NormalizedSQTTEvent(2, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(3, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(5, "WAVEEND", 0, 12, None),
  ]),
  "branch_unconditional": (TraceCase("branch_unconditional", [
    s_branch(simm16=1), s_mov_b32(s[0], 2), s_mov_b32(s[1], 1), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "JUMP"),
    NormalizedSQTTEvent(11, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(11, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(13, "WAVEEND", 0, 12, None),
  ]),
  "branch_loop": (TraceCase("branch_loop", [
    s_mov_b32(s[0], 2), s_sub_u32(s[0], s[0], 1), s_cmp_lg_u32(s[0], 0), s_cbranch_scc1(simm16=-3), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(2, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(3, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(12, "INST", 0, 12, "JUMP"),
    NormalizedSQTTEvent(22, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(22, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(23, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(23, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(33, "INST", 0, 12, "JUMP_NO"),
    NormalizedSQTTEvent(35, "WAVEEND", 0, 16, None),
  ]),
  "call_return": (TraceCase("call_return", [
    s_call_b64(s[0:1], 1), s_endpgm(), s_mov_b32(s[2], 1), s_setpc_b64(s[0:1]),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "CALL"),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(29, "INST", 0, 8, "SALU"),
    NormalizedSQTTEvent(30, "INST", 0, 12, "CALL"), NormalizedSQTTEvent(31, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(58, "WAVEEND", 0, 4, None),
  ]),
  "branch_vccz_taken": (TraceCase("branch_vccz_taken", [
    s_mov_b32(VCC_LO, 0), s_cbranch_vccz(simm16=1), s_mov_b32(s[1], 9), s_mov_b32(s[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(8, "INST", 0, 4, "JUMP"),
    NormalizedSQTTEvent(18, "INST", 0, 12, "SALU"), NormalizedSQTTEvent(18, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(20, "WAVEEND", 0, 16, None),
  ]),
  "branch_vccnz_not_taken": (TraceCase("branch_vccnz_not_taken", [
    s_mov_b32(VCC_LO, 0), s_cbranch_vccnz(simm16=1), s_mov_b32(s[1], 9), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(8, "INST", 0, 4, "JUMP_NO"),
    NormalizedSQTTEvent(11, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(11, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(13, "WAVEEND", 0, 12, None),
  ]),
  "branch_execz_taken": (TraceCase("branch_execz_taken", [
    s_mov_b32(EXEC_LO, 0), s_cbranch_execz(simm16=1), s_mov_b32(s[1], 9), s_mov_b32(s[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU_WR_EXEC"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(8, "INST", 0, 4, "JUMP"),
    NormalizedSQTTEvent(18, "INST", 0, 12, "SALU"), NormalizedSQTTEvent(18, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(20, "WAVEEND", 0, 16, None),
  ]),
  "branch_execnz_not_taken": (TraceCase("branch_execnz_not_taken", [
    s_mov_b32(EXEC_LO, 0), s_cbranch_execnz(simm16=1), s_mov_b32(s[1], 9), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU_WR_EXEC"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(8, "INST", 0, 4, "JUMP_NO"),
    NormalizedSQTTEvent(11, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(11, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(13, "WAVEEND", 0, 12, None),
  ]),
  "branch_vccz_after_vcmp_taken": (TraceCase("branch_vccz_after_vcmp_taken", [
    v_cmp_eq_u32_e32(1, v[0]), s_cbranch_vccz(simm16=1), s_mov_b32(s[1], 9), s_mov_b32(s[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(19, "INST", 0, 4, "JUMP"),
    NormalizedSQTTEvent(29, "INST", 0, 12, "SALU"), NormalizedSQTTEvent(29, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(31, "WAVEEND", 0, 16, None),
  ]),
  "branch_execz_after_vcmpx_taken": (TraceCase("branch_execz_after_vcmpx_taken", [
    v_cmpx_eq_u32_e32(1, v[0]), s_cbranch_execz(simm16=1), s_mov_b32(s[1], 9), s_mov_b32(s[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALU1_WR_EXEC"),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(19, "INST", 0, 4, "JUMP"),
    NormalizedSQTTEvent(29, "INST", 0, 12, "SALU"), NormalizedSQTTEvent(29, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(31, "WAVEEND", 0, 16, None),
  ]),
  "valu_independent": (TraceCase("valu_independent", [v_mov_b32_e32(v[0], 0), v_mov_b32_e32(v[1], 1), v_mov_b32_e32(v[2], 2), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(2, "VALUINST", 0, 4, None),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(3, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(4, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(5, "WAVEEND", 0, 12, None),
  ]),
  "valu_simple_dependency": (TraceCase("valu_simple_dependency", [
    v_add_f32_e32(v[1], v[0], v[0]), v_add_f32_e32(v[2], v[1], v[1]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(2, "VALUINST", 0, 4, None),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(4, "WAVEEND", 0, 8, None),
  ]),
  "valu_sopp_delay": (TraceCase("valu_sopp_delay", [v_mov_b32_e32(v[0], 0), s_nop(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(4, "IMMEDIATE", 0, 4, None),
    NormalizedSQTTEvent(6, "WAVEEND", 0, 8, None),
  ]),
  "valu_nop4": (TraceCase("valu_nop4", [v_mov_b32_e32(v[0], 0), s_nop(4), v_mov_b32_e32(v[1], 1), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(8, "IMMEDIATE", 0, 4, None),
    NormalizedSQTTEvent(9, "VALUINST", 0, 8, None), NormalizedSQTTEvent(15, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(16, "WAVEEND", 0, 12, None),
  ]),
  "valu_nop63": (TraceCase("valu_nop63", [v_mov_b32_e32(v[0], 0), s_nop(63), v_mov_b32_e32(v[1], 1), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(19, "IMMEDIATE", 0, 4, None),
    NormalizedSQTTEvent(20, "VALUINST", 0, 8, None), NormalizedSQTTEvent(26, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(27, "WAVEEND", 0, 12, None),
  ]),
  "salu_nop63": (TraceCase("salu_nop63", [s_nop(63), s_mov_b32(s[0], 1), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "IMMEDIATE", 0, 0, None),
    NormalizedSQTTEvent(2, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(4, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(5, "WAVEEND", 0, 8, None),
  ]),
  "valu_dependency": (TraceCase("valu_dependency", [v_lshlrev_b64(v[2:3], 2, v[0:1]), v_add_f32_e32(v[4], v[2], v[2]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_2"),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(3, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(4, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(5, "WAVEEND", 0, 12, None),
  ]),
  "valu_issue_limit": (TraceCase("valu_issue_limit", [v_lshlrev_b64(v[2:3], 2, v[0:1]), v_mov_b32_e32(v[6], 0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_2"),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(3, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(4, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(5, "WAVEEND", 0, 12, None),
  ]),
  "valu_long_latency": (TraceCase("valu_long_latency", [v_rcp_f32_e32(v[1], v[0]), v_mov_b32_e32(v[2], 0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUT_4"),
    NormalizedSQTTEvent(2, "VALUINST", 0, 4, None),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(6, "WAVEEND", 0, 8, None),
  ]),
  "valu_transcendent_dependency": (TraceCase("valu_transcendent_dependency", [
    v_rcp_f32_e32(v[1], v[0]), v_add_f32_e32(v[2], v[1], v[1]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUT_4"),
    NormalizedSQTTEvent(2, "VALUINST", 0, 4, None),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(6, "WAVEEND", 0, 8, None),
  ]),
  "valu_exec_write": (TraceCase("valu_exec_write", [v_cmpx_eq_u32_e32(v[0], v[0]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALU1_WR_EXEC"),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(3, "WAVEEND", 0, 4, None),
  ]),
  "valu_mad64": (TraceCase("valu_mad64", [v_mad_u64_u32(v[4:5], s[0], v[0], v[1], v[2:3]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_4"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(6, "WAVEEND", 0, 8, None),
  ]),
  "valu_mad64_issue_limit": (TraceCase("valu_mad64_issue_limit", [
    v_mad_u64_u32(v[4:5], s[0], v[0], v[1], v[2:3]), v_mov_b32_e32(v[6], 0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_4"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(5, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(6, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(7, "WAVEEND", 0, 12, None),
  ]),
  "valu_f64": (TraceCase("valu_f64", [v_add_f64(v[2:3], v[0:1], v[0:1]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_16"),
    NormalizedSQTTEvent(17, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(34, "WAVEEND", 0, 8, None),
  ]),
  "valu_f64_issue_limit": (TraceCase("valu_f64_issue_limit", [v_add_f64(v[2:3], v[0:1], v[0:1]), v_mov_b32_e32(v[6], 0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VALUB_16"),
    NormalizedSQTTEvent(17, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(33, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(34, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(35, "WAVEEND", 0, 12, None),
  ]),
  "vopd_dependency": (TraceCase("vopd_dependency", [
    VOPD(opx=VOPDOp.V_DUAL_MOV_B32, opy=VOPDOp.V_DUAL_MOV_B32, vdstx=v[0], srcx0=v[10], vsrcx1=v[10],
         vdsty=v[1], srcy0=v[11], vsrcy1=v[11]),
    VOPD(opx=VOPDOp.V_DUAL_MOV_B32, opy=VOPDOp.V_DUAL_MOV_B32, vdstx=v[2], srcx0=v[0], vsrcx1=v[0],
         vdsty=v[3], srcy0=v[1], vsrcy1=v[1]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None), NormalizedSQTTEvent(2, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(15, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(16, "WAVEEND", 0, 16, None),
  ]),
  "wmma_same_block": (TraceCase("wmma_same_block", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[0:7], src1=v[0:7], src2=v[0:7]), s_endpgm(),
  ], local_size=32, vgpr_count=8), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(42, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(43, "WAVEEND", 0, 8, None),
  ]),
  "wmma_two_blocks": (TraceCase("wmma_two_blocks", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[8:15], src1=v[0:7], src2=v[0:7]), s_endpgm(),
  ], local_size=32, vgpr_count=16), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(43, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(44, "WAVEEND", 0, 8, None),
  ]),
  "wmma_independent": (TraceCase("wmma_independent", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]),
    v_wmma_f32_16x16x16_f16(vdst=v[32:39], src0=v[48:55], src1=v[56:63], src2=v[32:39]), s_endpgm(),
  ], local_size=32, vgpr_count=64), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None), NormalizedSQTTEvent(2, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(44, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(78, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(79, "WAVEEND", 0, 16, None),
  ]),
  "wmma_dependency": (TraceCase("wmma_dependency", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]),
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[0:7], src1=v[24:31], src2=v[0:7]), s_endpgm(),
  ], local_size=32, vgpr_count=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None), NormalizedSQTTEvent(2, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(44, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(78, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(79, "WAVEEND", 0, 16, None),
  ]),
  "vinterp_independent": (TraceCase("vinterp_independent", [
    v_interp_p10_f32(vdst=v[0], src0=v[1], src1=v[2], src2=v[3]),
    v_interp_p10_f32(vdst=v[4], src0=v[5], src1=v[6], src2=v[7]), s_endpgm(),
  ], local_size=32, normalize_exec_start=True), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VINTERP"), NormalizedSQTTEvent(2, "INST", 0, 8, "VINTERP"),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(11, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(12, "WAVEEND", 0, 16, None),
  ]),
  "vinterp_dependency": (TraceCase("vinterp_dependency", [
    v_interp_p10_f32(vdst=v[0], src0=v[1], src1=v[2], src2=v[3]),
    v_interp_p10_f32(vdst=v[4], src0=v[0], src1=v[5], src2=v[6]), s_endpgm(),
  ], local_size=32, normalize_exec_start=True), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "VINTERP"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "VINTERP"), NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(16, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(17, "WAVEEND", 0, 16, None),
  ]),
  "vinterp_to_valu": (TraceCase("vinterp_to_valu", [
    v_interp_p10_f32(vdst=v[0], src0=v[1], src1=v[2], src2=v[3]), v_add_f32_e32(v[4], v[0], v[0]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "VINTERP"),
    NormalizedSQTTEvent(2, "VALUINST", 0, 8, None), NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(14, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(15, "WAVEEND", 0, 12, None),
  ]),
  "valu_to_vinterp": (TraceCase("valu_to_vinterp", [
    v_add_f32_e32(v[0], v[1], v[1]), v_interp_p10_f32(vdst=v[4], src0=v[0], src1=v[5], src2=v[6]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "INST", 0, 4, "VINTERP"), NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(15, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(16, "WAVEEND", 0, 12, None),
  ]),
  "const_to_vinterp": (TraceCase("const_to_vinterp", [
    v_mov_b32_e32(v[0], 0), v_interp_p10_f32(vdst=v[4], src0=v[0], src1=v[5], src2=v[6]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "INST", 0, 4, "VINTERP"), NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(13, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(14, "WAVEEND", 0, 12, None),
  ]),
  "vinterp_wmma": (TraceCase("vinterp_wmma", [
    v_interp_p10_f32(vdst=v[8], src0=v[9], src1=v[10], src2=v[11]),
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]),
    v_wmma_f32_16x16x16_f16(vdst=v[32:39], src0=v[48:55], src1=v[56:63], src2=v[32:39]), s_endpgm(),
  ], local_size=32, vgpr_count=64), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "VINTERP"), NormalizedSQTTEvent(2, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(3, "VALUINST", 0, 16, None), NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(45, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(79, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(80, "WAVEEND", 0, 24, None),
  ]),
  "wmma_vinterp_wmma": (TraceCase("wmma_vinterp_wmma", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]),
    v_interp_p10_f32(vdst=v[8], src0=v[9], src1=v[10], src2=v[11]),
    v_wmma_f32_16x16x16_f16(vdst=v[32:39], src0=v[48:55], src1=v[56:63], src2=v[32:39]), s_endpgm(),
  ], local_size=32, vgpr_count=64), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None), NormalizedSQTTEvent(2, "INST", 0, 8, "VINTERP"),
    NormalizedSQTTEvent(3, "VALUINST", 0, 16, None), NormalizedSQTTEvent(44, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(45, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(80, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(81, "WAVEEND", 0, 24, None),
  ]),
  "wait_immediate": (TraceCase("wait_immediate", [s_nop(simm16=0), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "IMMEDIATE", 0, 0, None),
    NormalizedSQTTEvent(2, "IMMEDIATE", 0, 4, None),
    NormalizedSQTTEvent(4, "WAVEEND", 0, 8, None),
  ]),
  "sopp_delay_alu_skip": (TraceCase("sopp_delay_alu_skip", [
    s_mov_b32(s[0], 1), s_delay_alu(simm16=0x3210), s_mov_b32(s[1], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"), NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(2, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(4, "WAVEEND", 0, 12, None),
  ]),
  "delay_valu_dep1": (TraceCase("delay_valu_dep1", [
    v_mov_b32_e32(v[0], 0), s_delay_alu(1), v_mov_b32_e32(v[1], 1), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(6, "VALUINST", 0, 8, None), NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(12, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(13, "WAVEEND", 0, 12, None),
  ]),
  "delay_valu_dep4": (TraceCase("delay_valu_dep4", [
    v_mov_b32_e32(v[0], 0), v_mov_b32_e32(v[1], 1), v_mov_b32_e32(v[2], 2), v_mov_b32_e32(v[3], 3),
    s_delay_alu(4), v_mov_b32_e32(v[4], 4), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None), NormalizedSQTTEvent(2, "VALUINST", 0, 4, None),
    NormalizedSQTTEvent(3, "VALUINST", 0, 8, None), NormalizedSQTTEvent(4, "VALUINST", 0, 12, None),
    NormalizedSQTTEvent(6, "VALUINST", 0, 20, None), NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(8, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(12, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(13, "WAVEEND", 0, 24, None),
  ]),
  "delay_trans_dep1": (TraceCase("delay_trans_dep1", [
    v_rcp_f32_e32(v[1], v[0]), s_delay_alu(5), v_mov_b32_e32(v[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "VALUT_4"),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(11, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(17, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(18, "WAVEEND", 0, 12, None),
  ]),
  "delay_fma_accum": (TraceCase("delay_fma_accum", [
    v_fmac_f32_e32(v[0], v[1], v[2]), s_delay_alu(8), v_fmac_f32_e32(v[0], v[3], v[4]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "VALUINST", 0, 8, None), NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(15, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(16, "WAVEEND", 0, 12, None),
  ]),
  "delay_salu_cycle1": (TraceCase("delay_salu_cycle1", [
    s_mov_b32(s[0], 1), s_delay_alu(9), s_add_u32(s[1], s[0], 2), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(3, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(6, "WAVEEND", 0, 12, None),
  ]),
  "delay_salu_cycle2": (TraceCase("delay_salu_cycle2", [
    s_mov_b32(s[0], 1), s_delay_alu(10), s_add_u32(s[1], s[0], 2), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(6, "WAVEEND", 0, 12, None),
  ]),
  "delay_salu_cycle3": (TraceCase("delay_salu_cycle3", [
    s_mov_b32(s[0], 1), s_delay_alu(11), s_add_u32(s[1], s[0], 2), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(2, "INST", 0, 8, "SALU"), NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(6, "WAVEEND", 0, 12, None),
  ]),
  "delay_second_next": (TraceCase("delay_second_next", [
    v_mov_b32_e32(v[0], 0), s_delay_alu(0x90), v_mov_b32_e32(v[1], 1), v_mov_b32_e32(v[2], 2), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "VALUINST", 0, 8, None), NormalizedSQTTEvent(7, "VALUINST", 0, 12, None),
    NormalizedSQTTEvent(7, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(8, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(13, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(14, "WAVEEND", 0, 16, None),
  ]),
  "lds_roundtrip": (TraceCase("lds_roundtrip", [
    v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), ds_load_b32(vdst=v[2], addr=v[1]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(19, "INST", 0, 4, "LDS_WR_2"),
    NormalizedSQTTEvent(20, "INST", 0, 12, "LDS_RD"),
    NormalizedSQTTEvent(21, "VMEMEXEC", None, None, "LDS"), NormalizedSQTTEvent(21, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(55, "WAVEEND", 0, 20, None),
  ]),
  "lds_load_dependency": (TraceCase("lds_load_dependency", [ds_load_b32(vdst=v[2], addr=v[0]), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(2, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(8, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(33, "WAVEEND", 0, 12, None),
  ]),
  "lds_sopp_delay": (TraceCase("lds_sopp_delay", [
    ds_load_b32(vdst=v[2], addr=v[0]), s_nop(simm16=0), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(2, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(4, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(8, "VALUINST", 0, 12, None),
    NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(33, "WAVEEND", 0, 16, None),
  ]),
  "lds_waitcnt": (TraceCase("lds_waitcnt", [ds_load_b32(vdst=v[2], addr=v[0]), s_waitcnt(simm16=0), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(15, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(16, "VALUINST", 0, 12, None),
    NormalizedSQTTEvent(25, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(26, "WAVEEND", 0, 16, None),
  ]),
  "lds_wait_idle": (TraceCase("lds_wait_idle", [
    ds_load_b32(vdst=v[2], addr=v[0]), s_wait_idle(), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(16, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(17, "VALUINST", 0, 12, None),
    NormalizedSQTTEvent(26, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(27, "WAVEEND", 0, 16, None),
  ]),
  "lds_store_waitcnt": (TraceCase("lds_store_waitcnt", [ds_store_b32(addr=v[0], data0=v[0]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_2"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(17, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(19, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_addtid_waitcnt": (TraceCase("lds_store_addtid_waitcnt", [ds_store_addtid_b32(), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_1"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(15, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(34, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_addtid_waitcnt": (TraceCase("lds_load_addtid_waitcnt", [ds_load_addtid_b32(vdst=v[1]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(15, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(17, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_b64_waitcnt": (TraceCase("lds_load_b64_waitcnt", [ds_load_b64(vdst=v[2:3], addr=v[0]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(17, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(36, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_b96_waitcnt": (TraceCase("lds_load_b96_waitcnt", [ds_load_b96(vdst=v[2:4], addr=v[0]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(20, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(39, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_b128_waitcnt": (TraceCase("lds_load_b128_waitcnt", [ds_load_b128(vdst=v[2:5], addr=v[0]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(21, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(40, "WAVEEND", 0, 12, None),
  ]),
  "lds_permute_waitcnt": (TraceCase("lds_permute_waitcnt", [
    ds_permute_b32(vdst=v[2], addr=v[0], data0=v[1]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_2"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(19, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(38, "WAVEEND", 0, 12, None),
  ]),
  "lds_swizzle_waitcnt": (TraceCase("lds_swizzle_waitcnt", [
    ds_swizzle_b32(vdst=v[2], addr=v[0], offset0=0, offset1=0xe0), s_waitcnt(simm16=0), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(15, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(17, "WAVEEND", 0, 12, None),
  ]),
  "lds_bpermute_dependency": (TraceCase("lds_bpermute_dependency", [
    ds_bpermute_b32(vdst=v[2], addr=v[0], data0=v[1]), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_2"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(9, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(37, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_2addr_b32_waitcnt": (TraceCase("lds_store_2addr_b32_waitcnt", [
    ds_store_2addr_b32(addr=v[0], data0=v[1], data1=v[2]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_3"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(19, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(38, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_2addr_b64_waitcnt": (TraceCase("lds_store_2addr_b64_waitcnt", [
    ds_store_2addr_b64(addr=v[0], data0=v[1:2], data1=v[3:4]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_5"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(23, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(42, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_2addr_b32_dependency": (TraceCase("lds_load_2addr_b32_dependency", [
    ds_load_2addr_b32(vdst=v[4:5], addr=v[0]), v_add_f32_e32(v[6], v[4], v[4]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(8, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(9, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(34, "WAVEEND", 0, 12, None),
  ]),
  "lds_load_2addr_b64_waitcnt": (TraceCase("lds_load_2addr_b64_waitcnt", [
    ds_load_2addr_b64(vdst=v[4:7], addr=v[0]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_RD"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(19, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(38, "WAVEEND", 0, 12, None),
  ]),
  "lds_add_u32_waitcnt": (TraceCase("lds_add_u32_waitcnt", [ds_add_u32(addr=v[0], data0=v[1]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_2"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(17, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(19, "WAVEEND", 0, 12, None),
  ]),
  "lds_add_rtn_u32_dependency": (TraceCase("lds_add_rtn_u32_dependency", [
    ds_add_rtn_u32(vdst=v[2], addr=v[0], data0=v[1]), v_add_f32_e32(v[3], v[2], v[2]), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_2"),
    NormalizedSQTTEvent(3, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(9, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(35, "WAVEEND", 0, 12, None),
  ]),
  "lds_add_rtn_u64_waitcnt": (TraceCase("lds_add_rtn_u64_waitcnt", [
    ds_add_rtn_u64(vdst=v[4:5], addr=v[0], data0=v[1:2]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_3"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(20, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(39, "WAVEEND", 0, 12, None),
  ]),
  "lds_cmpstore_b64_waitcnt": (TraceCase("lds_cmpstore_b64_waitcnt", [
    ds_cmpstore_b64(addr=v[0], data0=v[1:2], data1=v[3:4]), s_waitcnt(simm16=0), s_endpgm(),
  ]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_5"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(23, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(42, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_b64": (TraceCase("lds_store_b64", [ds_store_b64(addr=v[0], data0=v[1:2]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_3"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(19, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(38, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_b96": (TraceCase("lds_store_b96", [ds_store_b96(addr=v[0], data0=v[1:3]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_4"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(22, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(41, "WAVEEND", 0, 12, None),
  ]),
  "lds_store_b128": (TraceCase("lds_store_b128", [ds_store_b128(addr=v[0], data0=v[1:4]), s_waitcnt(simm16=0), s_endpgm()]), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "INST", 0, 0, "LDS_WR_5"),
    NormalizedSQTTEvent(4, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(23, "IMMEDIATE", 0, 8, None),
    NormalizedSQTTEvent(42, "WAVEEND", 0, 12, None),
  ]),
  "mixed_alu": (TraceCase("mixed_alu", [
    s_mov_b32(s[0], 3), v_mov_b32_e32(v[0], 0), v_add_f32_e32(v[1], v[0], v[0]), s_nop(4), v_rcp_f32_e32(v[2], v[1]),
    s_delay_alu(5), v_add_f32_e32(v[3], v[2], v[2]), s_branch(1), s_mov_b32(s[1], 9), s_mov_b32(s[2], 2), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "SALU"),
    NormalizedSQTTEvent(2, "VALUINST", 0, 4, None), NormalizedSQTTEvent(3, "VALUINST", 0, 8, None),
    NormalizedSQTTEvent(3, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(8, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(10, "IMMEDIATE", 0, 12, None), NormalizedSQTTEvent(11, "INST", 0, 16, "VALUT_4"),
    NormalizedSQTTEvent(14, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(19, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(21, "VALUINST", 0, 24, None), NormalizedSQTTEvent(22, "INST", 0, 28, "JUMP"),
    NormalizedSQTTEvent(29, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(32, "INST", 0, 36, "SALU"),
    NormalizedSQTTEvent(34, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(35, "WAVEEND", 0, 40, None),
  ]),
  "mixed_lds": (TraceCase("mixed_lds", [
    v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(0),
    v_add_f32_e32(v[3], v[2], v[2]), v_rcp_f32_e32(v[4], v[3]), s_endpgm(),
  ], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(10, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(19, "INST", 0, 4, "LDS_WR_2"),
    NormalizedSQTTEvent(20, "INST", 0, 12, "LDS_RD"), NormalizedSQTTEvent(22, "VMEMEXEC", None, None, "LDS"),
    NormalizedSQTTEvent(24, "VMEMEXEC", None, None, "LDS"), NormalizedSQTTEvent(37, "IMMEDIATE", 0, 20, None),
    NormalizedSQTTEvent(38, "VALUINST", 0, 24, None), NormalizedSQTTEvent(39, "INST", 0, 28, "VALUT_4"),
    NormalizedSQTTEvent(46, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(51, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(52, "WAVEEND", 0, 32, None),
  ]),
  "mixed_matrix": (TraceCase("mixed_matrix", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]),
    v_interp_p10_f32(vdst=v[8], src0=v[9], src1=v[10], src2=v[11]), v_add_f32_e32(v[12], v[8], v[8]),
    v_wmma_f32_16x16x16_f16(vdst=v[32:39], src0=v[48:55], src1=v[56:63], src2=v[32:39]), s_endpgm(),
  ], local_size=32, vgpr_count=64), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "VALUINST", 0, 0, None),
    NormalizedSQTTEvent(2, "INST", 0, 8, "VINTERP"), NormalizedSQTTEvent(3, "VALUINST", 0, 16, None),
    NormalizedSQTTEvent(4, "VALUINST", 0, 20, None), NormalizedSQTTEvent(44, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(45, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(51, "ALUEXEC", None, None, "VALU"),
    NormalizedSQTTEvent(84, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(85, "WAVEEND", 0, 28, None),
  ]),
  "single_wave_barrier": (TraceCase("single_wave_barrier", [s_barrier(), s_mov_b32(s[0], 1), s_endpgm()], local_size=32), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None),
    NormalizedSQTTEvent(1, "IMMEDIATE", 0, 0, None),
    NormalizedSQTTEvent(2, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(2, "ALUEXEC", None, None, "SALU"),
    NormalizedSQTTEvent(4, "WAVEEND", 0, 8, None),
  ]),
  "multi_wave_barrier": (TraceCase("multi_wave_barrier", [s_barrier(), s_mov_b32(s[0], 1), s_endpgm()], local_size=96), [
    NormalizedSQTTEvent(0, "WAVESTART", 0, None, None), NormalizedSQTTEvent(1, "INST", 0, 0, "BARRIER"),
    NormalizedSQTTEvent(2, "WAVERDY", 0, None, None), NormalizedSQTTEvent(2, "WAVESTART", 1, None, None),
    NormalizedSQTTEvent(2, "INST", 1, 0, "BARRIER"), NormalizedSQTTEvent(3, "WAVERDY", 1, None, None),
    NormalizedSQTTEvent(3, "INST", 0, 4, "SALU"), NormalizedSQTTEvent(4, "INST", 1, 4, "SALU"),
    NormalizedSQTTEvent(5, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(6, "WAVEEND", 0, 8, None),
    NormalizedSQTTEvent(6, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(7, "WAVEEND", 1, 8, None),
  ]),
}

COMPOSITION_CASES: dict[str, tuple[TraceCase, list[int]]] = {
  "compose_salu_overlap": (TraceCase("compose_salu_overlap", [s_add_u32(s[0], s[0], 1), s_endpgm()], local_size=32), [0, 4]),
  "compose_salu_warm_overlap": (TraceCase("compose_salu_warm_overlap", [
    s_mov_b32(s[1], 1), s_add_u32(s[0], s[0], 1), s_endpgm()], local_size=32), [0, 1, 2, 5]),
  "compose_salu_gap_overlap": (TraceCase("compose_salu_gap_overlap", [
    s_mov_b32(s[0], 1), v_lshlrev_b64(v[8:9], 2, v[0:1]), s_add_u32(s[1], s[1], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 6, 10, 11]),
  "compose_salu_anti_dependency": (TraceCase("compose_salu_anti_dependency", [
    s_add_u32(s[0], s[1], 2), s_mov_b32(s[1], 1), s_endpgm()], local_size=32), [0, 1, 4, 5]),
  "compose_salu_mul_anti_dependency": (TraceCase("compose_salu_mul_anti_dependency", [
    s_mul_i32(s[0], s[2], s[3]), s_mov_b32(s[3], 1), s_mov_b32(s[2], 1), s_endpgm()], local_size=32), [0, 1, 2, 5, 6, 7]),
  "compose_salu_mul_startup": (TraceCase("compose_salu_mul_startup", [
    s_mul_i32(s[1], s[3], s[0]), s_endpgm()], local_size=32), [0, 5]),
  "compose_salu_mul_initialized": (TraceCase("compose_salu_mul_initialized", [
    s_mov_b32(s[3], 1), s_mov_b32(s[0], 1), s_mul_i32(s[1], s[3], s[0]), s_endpgm()], local_size=32), [0, 1, 2, 2, 3, 6]),
  "compose_salu_mul_ordered_refill": (TraceCase("compose_salu_mul_ordered_refill", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_add_u32(s[2], s[3], 3), s_add_u32(s[0], s[3], 3),
    s_add_u32(s[2], s[2], 2), s_mul_i32(s[3], s[2], s[3]), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 7, 8, 9, 13]),
  "compose_salu_mul_refill_chain": (TraceCase("compose_salu_mul_refill_chain", [
    s_mov_b32(s[3], 1), s_mov_b32(s[8], 2), s_mov_b32(s[9], 3), s_mul_i32(s[2], s[3], s[3]),
    s_mul_i32(s[2], s[2], s[3]), s_add_u32(s[0], s[3], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 11, 12]),
  "compose_salu_mul_delayed_refill": (TraceCase("compose_salu_mul_delayed_refill", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_add_u32(s[3], s[3], 1), s_mul_i32(s[1], s[2], s[1]), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7, 10]),
  "compose_salu_mul_reverse_refill": (TraceCase("compose_salu_mul_reverse_refill", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_mov_b32(s[1], 17), s_mul_i32(s[1], s[3], s[2]),
    s_mul_i32(s[1], s[2], s[1]), s_endpgm()], local_size=32), [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 12]),
  "compose_salu_mul_side_refill": (TraceCase("compose_salu_mul_side_refill", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_mov_b32(s[1], 15), s_mul_i32(s[2], s[3], s[3]),
    s_mul_i32(s[2], s[2], s[3]), s_add_u32(s[3], s[3], 3), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 11, 13]),
  "compose_salu_mul_duplicate_cold": (TraceCase("compose_salu_mul_duplicate_cold", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_mul_i32(s[0], s[0], s[0]), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 9]),
  "compose_salu_mul_duplicate_warm": (TraceCase("compose_salu_mul_duplicate_warm", [s_mov_b32(s[2], 3)] + [
    v_mov_b32_e32(v[i], i+1) for i in range(3)] + [s_add_u32(s[3], s[3], 1), v_mov_b32_e32(v[6], 30),
    v_mov_b32_e32(v[7], 31), s_mul_i32(s[2], s[2], s[2]), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12]),
  "compose_salu_mul_buffered_refill": (TraceCase("compose_salu_mul_buffered_refill", [s_mov_b32(s[2], 3), s_mov_b32(s[3], 4)] + [
    v_mov_b32_e32(v[i], i+1) for i in range(4)] + [s_add_u32(s[3], s[2], 2)] + [
    v_mov_b32_e32(v[4+i], 5+i) for i in range(4)] + [s_mul_i32(s[2], s[2], s[2]), s_add_u32(s[3], s[3], 2),
    s_mov_b32(s[10], 7), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 13, 13, 14, 15, 16, 17, 18]),
  "compose_salu_single_refill": (TraceCase("compose_salu_single_refill", [s_mov_b32(s[0], 1), s_mov_b32(s[1], 2),
    s_mov_b32(s[2], 3)] + [v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_add_u32(s[0], s[1], 3),
    s_add_u32(s[3], s[0], 1), v_mov_b32_e32(v[0], 10), v_add_f32_e32(v[9], v[4], v[5]),
    s_add_u32(s[0], s[1], 3), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 16]),
  "compose_salu_full_refill": (TraceCase("compose_salu_full_refill", [s_mov_b32(s[0], 1), s_mov_b32(s[1], 2),
    s_mov_b32(s[2], 3)] + [v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_add_u32(s[0], s[1], 3),
    s_add_u32(s[3], s[0], 1), v_mov_b32_e32(v[0], 10), v_mov_b32_e32(v[1], 11),
    v_add_f32_e32(v[9], v[4], v[5]), s_add_u32(s[0], s[1], 3), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 9, 10, 10, 11, 12, 13, 14, 17]),
  "compose_salu_uncached_refill": (TraceCase("compose_salu_uncached_refill", [s_mov_b32(s[0], 1), s_mov_b32(s[1], 2),
    s_mov_b32(s[2], 3)] + [v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_add_u32(s[0], s[1], 3),
    s_add_u32(s[3], s[0], 1), v_mov_b32_e32(v[0], 10), v_mov_b32_e32(v[1], 11),
    v_add_f32_e32(v[9], v[4], v[5]), s_add_u32(s[0], s[2], 3), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 9, 10, 10, 11, 13, 14, 17]),
  "compose_salu_cross_bank_sibling": (TraceCase("compose_salu_cross_bank_sibling", [s_mov_b32(s[i], i+1) for i in range(4)] + [
    v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_mul_i32(s[2], s[1], s[2]), s_mov_b32(s[1], 4),
    s_mov_b32(s[1], 10), v_mov_b32_e32(v[1], 13), v_lshlrev_b64(v[8:9], 5, v[0:1]),
    s_add_u32(s[2], s[0], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 15, 15, 17, 21]),
  "compose_salu_same_bank_no_sibling": (TraceCase("compose_salu_same_bank_no_sibling", [s_mov_b32(s[i], i+1) for i in range(4)] + [
    v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_mul_i32(s[1], s[0], s[1]), s_mov_b32(s[0], 4),
    s_mov_b32(s[0], 10), v_mov_b32_e32(v[1], 13), v_lshlrev_b64(v[8:9], 5, v[0:1]),
    s_add_u32(s[1], s[2], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 15, 15, 19, 21]),
  "compose_salu_pending_sibling": (TraceCase("compose_salu_pending_sibling", [s_mov_b32(s[i], i+1) for i in range(4)] + [
    v_mov_b32_e32(v[i], i+1) for i in range(2)] + [s_add_u32(s[1], s[3], 3), v_mov_b32_e32(v[4], 17),
    s_mov_b32(s[0], 23), s_mul_i32(s[0], s[2], s[0]), s_mov_b32(s[2], 16), v_rcp_f32_e32(v[5], v[1]),
    s_mov_b32(s[2], 22), v_lshlrev_b64(v[8:9], 7, v[0:1]), s_add_u32(s[3], s[1], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 10, 10, 11, 11, 12, 13, 14, 15, 15, 16, 18, 20, 24]),
  "compose_salu_aligned_refill": (_salu_refill_forward_case("compose_salu_aligned_refill", 2),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
     17, 17, 18, 18, 19, 19, 20, 20, 21, 22, 23, 23, 24, 24, 27, 29, 31]),
  "compose_salu_aligned_refill_collision": (_salu_refill_forward_case("compose_salu_aligned_refill_collision", 1),
    [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
     17, 17, 18, 18, 19, 19, 20, 20, 21, 22, 23, 23, 24, 24, 27, 29, 31]),
  "compose_salu_mul_after_delayed": (TraceCase("compose_salu_mul_after_delayed", [
    s_add_u32(s[8], s[8], 1), s_mul_i32(s[9], s[4], s[5]), s_endpgm()], local_size=32), [0, 1, 4, 6]),
  "compose_salu_mul_pipelined": (TraceCase("compose_salu_mul_pipelined", [
    s_mul_i32(s[8], s[4], s[5]), s_mul_i32(s[9], s[4], s[5]), s_endpgm()], local_size=32), [0, 1, 3, 5]),
  "compose_salu_mul_throughput": (TraceCase("compose_salu_mul_throughput", [
    s_mul_i32(s[i], s[4+i*2], s[5+i*2]) for i in range(4)] + [s_endpgm()], local_size=32), [0, 1, 2, 3, 3, 5, 7, 9]),
  "compose_salu_mul_stale": (TraceCase("compose_salu_mul_stale", [
    s_mov_b32(s[1], 2), s_mov_b32(s[2], 3), v_mov_b32_e32(v[0], 1), v_mov_b32_e32(v[1], 2),
    s_mul_i32(s[0], s[1], s[2]), s_endpgm()], local_size=32), [0, 1, 2, 2, 3, 3, 4, 8, 9]),
  "compose_salu_reschedule_forwarding": (TraceCase("compose_salu_reschedule_forwarding", [
    s_mov_b32(s[2], 1), s_mul_i32(s[2], s[2], s[1]), s_mul_i32(s[3], s[2], s[0]), s_add_u32(s[3], s[3], 1),
    s_mul_i32(s[3], s[2], s[2]), s_add_u32(s[1], s[1], 1), s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 4, 5, 6, 9, 11, 13, 14]),
  "compose_interleaved_read_warmup": (TraceCase("compose_interleaved_read_warmup", [
    v_mov_b32_e32(v[3], 2), s_mov_b32(s[1], 1), v_add_f32_e32(v[0], v[0], v[0]), s_endpgm()], local_size=32), [0, 1, 2, 3, 6, 10]),
  "compose_valu_bank_conflict": (TraceCase("compose_valu_bank_conflict", [
    v_add_f32_e32(v[0], v[3], v[7]), s_endpgm()], local_size=32), [0, 10]),
  "compose_valu_waw_read": (TraceCase("compose_valu_waw_read", [
    v_add_f32_e32(v[0], v[6], v[7]), v_add_f32_e32(v[0], v[3], v[7]), s_endpgm()], local_size=32), [0, 1, 9, 10]),
  "compose_valu_read_order": (TraceCase("compose_valu_read_order", [
    v_mov_b32_e32(v[1], 1), s_mov_b32(s[4], 1), v_add_f32_e32(v[2], v[4], v[5]), s_endpgm()], local_size=32), [0, 1, 2, 3, 6, 10]),
  "compose_valub_read_order": (TraceCase("compose_valub_read_order", [
    v_mov_b32_e32(v[2], 1), s_mov_b32(s[4], 1)] + [v_lshlrev_b64(v[8:9], 2, v[0:1]) for _ in range(3)] + [s_endpgm()],
    local_size=32), [0, 1, 2, 3, 4, 6, 6, 11, 13, 15]),
  "compose_salu_overlap_wait": (TraceCase("compose_salu_overlap_wait", [
    s_add_u32(s[0], s[0], 1), s_waitcnt(simm16=0), s_endpgm()], local_size=32), [0, 3, 4]),
  "compose_salu_no_overlap_wait": (TraceCase("compose_salu_no_overlap_wait", [
    s_add_u32(s[0], s[1], 1), s_waitcnt(simm16=0), s_endpgm()], local_size=32), [0, 2, 3]),
  "compose_salu_mul_overlap_wait": (TraceCase("compose_salu_mul_overlap_wait", [
    s_mul_i32(s[0], s[0], s[1]), s_waitcnt(simm16=0), s_endpgm()], local_size=32), [0, 3, 5]),
  "compose_valub_salu": (TraceCase("compose_valub_salu", [
    v_lshlrev_b64(v[2:3], 2, v[0:1]), v_lshlrev_b64(v[2:3], 2, v[0:1]), s_mov_b32(s[0], 1), s_endpgm(),
  ], local_size=32), [0, 2, 7, 9, 10, 12]),
  "compose_salu_queue": (TraceCase("compose_salu_queue", [s_mov_b32(s[0], 1)] + [
    s_add_u32(s[0], s[0], 1) for _ in range(11)] + [s_endpgm()], local_size=32),
    [0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24]),
  "compose_lds_read_queue": (TraceCase("compose_lds_read_queue", [
    ds_load_b32(vdst=v[2+i], addr=v[0]) for i in range(4)] + [s_endpgm()], local_size=32), [0, 1, 2, 3, 3, 4, 5, 6]),
  "compose_lds_write_queue": (TraceCase("compose_lds_write_queue", [
    ds_store_b32(addr=v[0], data0=v[1]) for _ in range(4)] + [s_endpgm()], local_size=32), [0, 1, 2, 3, 3, 5, 7, 9]),
  "compose_salu_valu": (TraceCase("compose_salu_valu", [
    s_mov_b32(s[0], 1), v_mov_b32_e32(v[0], s[0]), v_add_f32_e32(v[1], v[0], v[0]), s_add_u32(s[1], s[0], 2),
    v_rcp_f32_e32(v[2], v[1]), s_endpgm(),
  ], local_size=32), [0, 1, 2, 2, 7, 7, 8, 11, 13, 18]),
  "compose_alu_interleave": (TraceCase("compose_alu_interleave", [
    v_mov_b32_e32(v[0], 0), s_mov_b32(s[0], 1), v_add_f32_e32(v[1], v[0], v[0]), s_add_u32(s[1], s[0], 2),
    v_add_f32_e32(v[2], v[1], v[1]), s_endpgm(),
  ], local_size=32), [0, 1, 2, 3, 3, 4, 5, 6, 12, 17]),
  "compose_trans_chain": (TraceCase("compose_trans_chain", [
    v_rcp_f32_e32(v[0], v[1]), v_add_f32_e32(v[2], v[0], v[0]), v_rcp_f32_e32(v[3], v[2]),
    v_add_f32_e32(v[4], v[3], v[3]), s_endpgm(),
  ], local_size=32), [0, 1, 4, 5, 9, 19, 24, 34]),
  "compose_trans_to_valub": (TraceCase("compose_trans_to_valub", [
    v_rcp_f32_e32(v[0], v[1]), v_lshlrev_b64(v[8:9], 4, v[0:1]), s_endpgm(),
  ], local_size=32), [0, 4, 9, 20]),
  "compose_lds_no_wait": (TraceCase("compose_lds_no_wait", [
    v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), ds_load_b32(vdst=v[2], addr=v[1]),
    v_add_f32_e32(v[3], v[2], v[2]), v_rcp_f32_e32(v[4], v[3]), s_endpgm(),
  ], local_size=32), [0, 9, 18, 19, 21, 23, 27, 28, 35, 40]),
  "compose_wmma_salu": (TraceCase("compose_wmma_salu", [
    v_wmma_f32_16x16x16_f16(vdst=v[0:7], src0=v[16:23], src1=v[24:31], src2=v[0:7]), s_mov_b32(s[0], 1),
    v_add_f32_e32(v[8], v[9], v[9]), s_add_u32(s[1], s[0], 2),
    v_wmma_f32_16x16x16_f16(vdst=v[32:39], src0=v[48:55], src1=v[56:63], src2=v[32:39]), s_endpgm(),
  ], local_size=32, vgpr_count=64), [0, 1, 2, 3, 3, 4, 5, 43, 44, 79]),
  "compose_interp_lds": (TraceCase("compose_interp_lds", [
    v_interp_p10_f32(vdst=v[8], src0=v[9], src1=v[10], src2=v[11]), ds_store_b32(addr=v[0], data0=v[8]),
    ds_load_b32(vdst=v[12], addr=v[0]), v_add_f32_e32(v[13], v[12], v[12]), s_endpgm(),
  ], local_size=32), [0, 8, 17, 18, 20, 22, 26, 34]),
  "compose_fmac_trans": (TraceCase("compose_fmac_trans", [
    v_fmac_f32_e32(v[0], v[1], v[2]), s_delay_alu(8), v_fmac_f32_e32(v[0], v[3], v[4]),
    v_rcp_f32_e32(v[5], v[0]), v_add_f32_e32(v[6], v[5], v[5]), s_endpgm(),
  ], local_size=32), [0, 1, 2, 3, 9, 14, 19, 29]),
  "compose_long_valu": (TraceCase("compose_long_valu", [
    v_lshlrev_b64(v[2:3], 2, v[0:1]), v_add_f32_e32(v[4], v[2], v[2]), v_rcp_f32_e32(v[5], v[4]),
    v_mov_b32_e32(v[6], 1), s_endpgm(),
  ], local_size=32), [0, 2, 3, 4, 10, 15, 20, 21]),
  "compose_valub_backpressure": (TraceCase("compose_valub_backpressure", [
    v_lshlrev_b64(v[2:3], 2, v[0:1]), v_add_f32_e32(v[4], v[2], v[2]), v_rcp_f32_e32(v[5], v[4]), v_mov_b32_e32(v[6], 1),
  ] * 8 + [s_endpgm()], local_size=32),
    [0, 2, 3, 4, 7, 9, 10, 10, 11, 14, 15, 16, 17, 18, 20, 21, 24, 25, 26, 27, 28, 29, 34, 35, 39, 39, 41, 42, 43, 43,
     48, 49, 53, 53, 55, 56, 57, 57, 62, 63, 67, 67, 69, 70, 71, 71, 76, 77, 81, 81, 83, 84, 85, 85, 90, 91, 95, 99, 104, 105,
     109, 113, 118, 119]),
  "compose_valub_backpressure_no_move": (TraceCase("compose_valub_backpressure_no_move", [
    v_lshlrev_b64(v[2:3], 2, v[0:1]), v_add_f32_e32(v[4], v[2], v[2]), v_rcp_f32_e32(v[5], v[4]),
  ] * 8 + [s_endpgm()], local_size=32),
    [0, 2, 3, 7, 9, 10, 10, 14, 15, 16, 17, 20, 21, 23, 24, 25, 29, 29, 31, 32, 34, 39, 43, 43,
     45, 46, 48, 53, 57, 57, 59, 60, 62, 67, 71, 71, 73, 74, 76, 81, 85, 90, 95, 99, 104, 109, 113, 118]),
  "compose_valu_queue": (TraceCase("compose_valu_queue", [v_mov_b32_e32(v[0], 1)] + [
    v_add_f32_e32(v[i], v[i-1], v[i-1]) for i in range(1, 16)] + [s_endpgm()], local_size=32, vgpr_count=20),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 12, 13, 16, 17, 21, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 82]),
  "compose_valu_interleaved": (TraceCase("compose_valu_interleaved", [v_mov_b32_e32(v[i], i+1) for i in range(3)] + [
    v_add_f32_e32(v[d*3+c], v[(d-1)*3+c], v[(d-1)*3+c]) for d in range(1, 7) for c in range(3)] + [s_endpgm()],
    local_size=32, vgpr_count=24),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 10, 11, 12, 12, 13, 13, 14, 14, 15, 16, 17, 17, 18, 18, 19, 21, 22, 22,
     23, 24, 27, 28, 29, 32, 33, 34, 37, 38, 39]),
  "compose_trans_queue": (TraceCase("compose_trans_queue", [
    v_rcp_f32_e32(v[1], v[0]), v_add_f32_e32(v[2], v[1], v[1]),
    v_rcp_f32_e32(v[3], v[2]), v_add_f32_e32(v[4], v[3], v[3]),
    v_rcp_f32_e32(v[5], v[4]), v_add_f32_e32(v[6], v[5], v[5]),
    v_rcp_f32_e32(v[7], v[6]), v_add_f32_e32(v[8], v[7], v[7]),
    v_rcp_f32_e32(v[9], v[8]), v_add_f32_e32(v[10], v[9], v[9]),
    v_rcp_f32_e32(v[11], v[10]), v_add_f32_e32(v[12], v[11], v[11]),
    v_rcp_f32_e32(v[13], v[12]), v_add_f32_e32(v[14], v[13], v[13]),
    v_rcp_f32_e32(v[15], v[14]), v_add_f32_e32(v[16], v[15], v[15]), s_endpgm(),
  ], local_size=32, vgpr_count=20),
    [0, 1, 4, 5, 8, 9, 9, 12, 13, 16, 17, 19, 20, 21, 24, 24, 25, 34, 39, 39, 40, 49, 54, 64, 69, 79, 84, 94, 99, 109, 114, 124]),
  "compose_repeat_alu": (TraceCase("compose_repeat_alu", [
    v_mov_b32_e32(v[0], 0), s_mov_b32(s[0], 1), v_add_f32_e32(v[1], v[0], v[0]), s_add_u32(s[1], s[0], 2),
    v_add_f32_e32(v[2], v[1], v[1]),
  ] * 4 + [s_endpgm()], local_size=32),
    [0, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11, 12, 12, 13, 13, 14, 15, 15, 16, 17, 17, 18, 18, 19, 20,
     23, 28, 29, 34, 39, 40, 45, 50]),
  "compose_valu_read_warmup": (TraceCase("compose_valu_read_warmup", [v_mov_b32_e32(v[0], 1)] + [
    v_mov_b32_e32(v[2+i], i) for i in range(6)] + [v_add_f32_e32(v[1], v[0], v[0]), s_endpgm()], local_size=32),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 15]),
  "compose_valu_read_warmup_short": (TraceCase("compose_valu_read_warmup_short", [
    v_mov_b32_e32(v[2], 1), v_mov_b32_e32(v[3], 1), v_add_f32_e32(v[6], v[4], v[5]),
    v_add_f32_e32(v[7], v[4], v[5]), s_endpgm()], local_size=32), [0, 1, 2, 3, 6, 7, 10, 11]),
  "compose_valu_all_sources_reused": (TraceCase("compose_valu_all_sources_reused", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_rcp_f32_e32(v[5], v[1]), v_lshlrev_b64(v[8:9], 2, v[0:1]),
    s_mov_b32(s[20], 1), v_add_f32_e32(v[10], v[0], v[1]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 14, 15, 18, 19, 20, 21, 23, 27]),
  "compose_valu_partial_source_reuse": (TraceCase("compose_valu_partial_source_reuse", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_rcp_f32_e32(v[5], v[1]), v_lshlrev_b64(v[8:9], 2, v[0:1]),
    s_mov_b32(s[20], 1), v_add_f32_e32(v[10], v[0], v[2]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 14, 15, 18, 19, 20, 21, 23, 28]),
  "compose_valu_recent_sources": (TraceCase("compose_valu_recent_sources", [v_mov_b32_e32(v[i], i+1) for i in range(10)] + [
    v_add_f32_e32(v[10], v[5], v[6]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 17]),
  "compose_valu_partially_stale_sources": (TraceCase("compose_valu_partially_stale_sources", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_add_f32_e32(v[10], v[3], v[4]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 18]),
  "compose_valu_bank_forwarding": (TraceCase("compose_valu_bank_forwarding", [v_mov_b32_e32(v[i], i+1) for i in range(10)] + [
    v_add_f32_e32(v[10], v[1], v[5]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 18]),
  "compose_valu_stale_bank_conflict": (TraceCase("compose_valu_stale_bank_conflict", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_add_f32_e32(v[10], v[0], v[4]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 19]),
  "compose_valu_trans_forwarded_source": (TraceCase("compose_valu_trans_forwarded_source", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_rcp_f32_e32(v[6], v[4]), v_lshlrev_b64(v[8:9], 2, v[0:1]),
    s_mov_b32(s[10], 1), v_add_f32_e32(v[10], v[6], v[4]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 14, 15, 17, 19, 20, 21, 23, 27]),
  "compose_valu_trans_forwarded_partial": (TraceCase("compose_valu_trans_forwarded_partial", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_rcp_f32_e32(v[6], v[4]), v_lshlrev_b64(v[8:9], 2, v[0:1]),
    s_mov_b32(s[10], 1), v_add_f32_e32(v[10], v[6], v[3]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 14, 15, 17, 19, 20, 21, 23, 28]),
  "compose_valub_read_warmup_short": (TraceCase("compose_valub_read_warmup_short", [
    v_mov_b32_e32(v[2], 1), v_mov_b32_e32(v[3], 1), v_lshlrev_b64(v[8:9], 2, v[0:1]),
    v_lshlrev_b64(v[8:9], 2, v[0:1]), s_endpgm()], local_size=32), [0, 1, 2, 4, 6, 7, 11, 13]),
  "compose_valub_all_sources_reused": (TraceCase("compose_valub_all_sources_reused", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_lshlrev_b64(v[8:9], 7, v[0:1]), s_mov_b32(s[0], 1),
    v_mov_b32_e32(v[5], 19), v_lshlrev_b64(v[8:9], 1, v[0:1]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 15, 16, 17, 17, 19, 22, 25]),
  "compose_valub_partial_source_reuse": (TraceCase("compose_valub_partial_source_reuse", [
    v_mov_b32_e32(v[i], i+1) for i in range(10)] + [v_lshlrev_b64(v[8:9], 7, v[0:1]), s_mov_b32(s[0], 1),
    v_mov_b32_e32(v[5], 19), v_lshlrev_b64(v[8:9], 1, v[1:2]), s_endpgm()], local_size=32, vgpr_count=12),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 15, 16, 17, 17, 19, 22, 26]),
  "compose_valub_order_warmup": (TraceCase("compose_valub_order_warmup", [
    v_lshlrev_b64(v[8:9], 2, v[0:1]), s_mov_b32(s[20], 1), s_mov_b32(s[21], 1),
    v_lshlrev_b64(v[8:9], 3, v[0:1]), s_endpgm()], local_size=32), [0, 5, 6, 7, 7, 8, 10, 16]),
  "compose_valub_order_warmup_occupied": (TraceCase("compose_valub_order_warmup_occupied", [
    v_mov_b32_e32(v[10], 1), v_lshlrev_b64(v[8:9], 2, v[0:1]), s_mov_b32(s[20], 1), s_mov_b32(s[21], 1),
    v_lshlrev_b64(v[8:9], 3, v[0:1]), s_endpgm()], local_size=32), [0, 1, 6, 6, 7, 8, 8, 9, 11, 16]),
  "compose_plain_to_valub": (TraceCase("compose_plain_to_valub", [
    v_mov_b32_e32(v[7], 15), v_add_f32_e32(v[3], v[2], v[7]), v_lshlrev_b64(v[8:9], 5, v[0:1]), s_endpgm()], local_size=32),
    [0, 1, 2, 6, 12, 14]),
  "compose_trans_read_cold": (TraceCase("compose_trans_read_cold", [
    v_add_f32_e32(v[10], v[6], v[7]), s_mov_b32(s[20], 1), s_mov_b32(s[21], 1),
    v_rcp_f32_e32(v[3], v[4]), s_endpgm()], local_size=32), [0, 1, 2, 3, 3, 4, 9, 11]),
  "compose_trans_read_reuse": (TraceCase("compose_trans_read_reuse", [
    v_add_f32_e32(v[10], v[6], v[7]), s_mov_b32(s[20], 1), s_mov_b32(s[21], 1),
    v_rcp_f32_e32(v[3], v[6]), s_endpgm()], local_size=32), [0, 1, 2, 3, 3, 4, 9, 10]),
  "compose_trans_full_queue": (TraceCase("compose_trans_full_queue", [v_mov_b32_e32(v[0], 1)] + [
    v_add_f32_e32(v[i], v[i-1], v[i-1]) for i in range(1, 14)] + [
    v_rcp_f32_e32(v[14], v[13]), v_add_f32_e32(v[15], v[14], v[14]), s_endpgm()], local_size=32, vgpr_count=20),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 12, 13, 16, 17, 21, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 87]),
  "compose_trans_recent_source": (TraceCase("compose_trans_recent_source", [
    v_mov_b32_e32(v[i%8], i+1) for i in range(9)] + [v_rcp_f32_e32(v[4], v[5]), s_endpgm()], local_size=32),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 16]),
  "compose_trans_stale_source": (TraceCase("compose_trans_stale_source", [
    v_mov_b32_e32(v[i%8], i+1) for i in range(12)] + [v_rcp_f32_e32(v[4], v[5]), s_endpgm()], local_size=32),
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 14, 15, 16, 17, 20]),
  "compose_trans_waw": (TraceCase("compose_trans_waw", [
    v_rcp_f32_e32(v[3], v[5]), v_mov_b32_e32(v[3], 1), s_endpgm()], local_size=32), [0, 1, 9, 15]),
}

_ARITHMETIC_CORPUS_TIMES: dict[int, list[int]] = {
  0: [0, 1, 2, 3, 3, 4, 5, 6, 6, 9, 9, 11, 12, 19, 20, 21, 31, 33, 34, 44],
  1: [0, 1, 2, 2, 4, 5, 7, 8, 9, 12, 12, 13, 14, 17, 17, 18, 18, 19, 20, 24],
  2: [0, 1, 2, 3, 3, 4, 5, 6, 7, 7, 9, 9, 10, 11, 14, 15, 20, 21, 22, 23],
  3: [0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 11, 12, 12, 13, 15, 19, 20],
  4: [0, 1, 2, 3, 4, 4, 5, 5, 7, 8, 9, 9, 10, 12, 12, 13, 14, 16, 27],
  5: [0, 1, 5, 9, 10, 10, 11, 12, 12, 15, 15, 17, 18, 19, 22, 29, 35, 36, 37, 41],
  6: [0, 4, 5, 6, 7, 8, 9, 9, 12, 13, 13, 14, 14, 16, 17, 20, 23, 24, 27, 31],
  7: [0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 16, 17],
  8: [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 9, 10, 16, 17, 18, 19],
  9: [0, 1, 2, 3, 4, 5, 6, 6, 11, 12, 12, 13, 13, 15, 16, 17, 19, 21, 22, 26],
}
for _seed, _times in _ARITHMETIC_CORPUS_TIMES.items():
  _case = _arithmetic_corpus_case(_seed)
  COMPOSITION_CASES[_case.name] = (_case, _times)

EXEC_COMPOSITION_CASES: dict[str, tuple[TraceCase, list[int]]] = {
  "compose_salu_mul_aged_refill": (TraceCase("compose_salu_mul_aged_refill", [
    s_mov_b32(s[i], i+1) for i in range(4)] + [s_mul_i32(s[1], s[1], s[3]), s_mul_i32(s[3], s[2], s[1]),
    s_mov_b32(s[3], 2), s_add_u32(s[0], s[2], 3), s_mov_b32(s[2], 16), s_mov_b32(s[3], 16), s_mov_b32(s[3], 10),
    s_mul_i32(s[2], s[0], s[1]), s_endpgm()], local_size=32), [2, 3, 4, 5, 8, 11, 12, 13, 14, 15, 16, 19]),
}

MULTIWAVE_CASES = {
  "multi_wave_salu": TraceCase("multi_wave_salu", [s_mov_b32(s[0], 1)] + [s_add_u32(s[0], s[0], 1) for _ in range(6)] + [s_endpgm()],
                               local_size=160),
  "multi_wave_valu": TraceCase("multi_wave_valu", [v_mov_b32_e32(v[0], 1)] + [
    v_add_f32_e32(v[0], v[0], v[0]) for _ in range(6)] + [s_endpgm()], local_size=96),
  "multi_wave_lds": TraceCase("multi_wave_lds", [ds_load_b32(vdst=v[2+i], addr=v[0]) for i in range(4)] + [s_endpgm()], local_size=96),
}

MULTIWAVE_EXEC_TIMES = {
  "multi_wave_valu": [6, 12, 17, 22, 27, 32, 37, 38, 43, 48, 53, 58, 63, 68],
  "multi_wave_lds": list(range(3, 15)),
}

EXEC_TIMES: dict[str, list[tuple[str, int, str]]] = {
  "salu_chain": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 4, "SALU")],
  "salu_mul_i32": [("ALUEXEC", 3, "SALU"), ("ALUEXEC", 5, "SALU")],
  "salu_mul_hi": [("ALUEXEC", 3, "SALU"), ("ALUEXEC", 5, "SALU")],
  "call_return": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 30, "SALU")],
  "salu_saveexec": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 4, "SALU"), ("ALUEXEC", 5, "SALU")],
  "valu_independent": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 7, "VALU"), ("ALUEXEC", 8, "VALU")],
  "valu_simple_dependency": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 14, "VALU")],
  "valu_nop4": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 14, "VALU")],
  "valu_nop63": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 25, "VALU")],
  "salu_nop63": [("ALUEXEC", 3, "SALU")],
  "valu_dependency": [("ALUEXEC", 10, "VALU"), ("ALUEXEC", 15, "VALU")],
  "valu_issue_limit": [("ALUEXEC", 10, "VALU"), ("ALUEXEC", 11, "VALU")],
  "valu_long_latency": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 10, "VALU")],
  "valu_transcendent_dependency": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 19, "VALU")],
  "valu_mad64": [("ALUEXEC", 12, "VALU")],
  "valu_f64": [("ALUEXEC", 38, "VALU")],
  "vopd_dependency": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 14, "VALU")],
  "vinterp_independent": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 10, "VALU")],
  "vinterp_dependency": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 15, "VALU")],
  "vinterp_to_valu": [("ALUEXEC", 8, "VALU"), ("ALUEXEC", 13, "VALU")],
  "valu_to_vinterp": [("ALUEXEC", 8, "VALU"), ("ALUEXEC", 14, "VALU")],
  "const_to_vinterp": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 12, "VALU")],
  "wmma_same_block": [("ALUEXEC", 41, "VALU")],
  "wmma_two_blocks": [("ALUEXEC", 42, "VALU")],
  "wmma_independent": [("ALUEXEC", 43, "VALU"), ("ALUEXEC", 77, "VALU")],
  "wmma_dependency": [("ALUEXEC", 43, "VALU"), ("ALUEXEC", 77, "VALU")],
  "vinterp_wmma": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 44, "VALU"), ("ALUEXEC", 78, "VALU")],
  "wmma_vinterp_wmma": [("ALUEXEC", 43, "VALU"), ("ALUEXEC", 44, "VALU"), ("ALUEXEC", 79, "VALU")],
  "delay_valu_dep1": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 11, "VALU")],
  "delay_valu_dep4": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 7, "VALU"), ("ALUEXEC", 8, "VALU"),
                      ("ALUEXEC", 9, "VALU"), ("ALUEXEC", 11, "VALU")],
  "delay_trans_dep1": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 16, "VALU")],
  "delay_fma_accum": [("ALUEXEC", 9, "VALU"), ("ALUEXEC", 14, "VALU")],
  "delay_salu_cycle1": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 4, "SALU")],
  "delay_salu_cycle2": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 4, "SALU")],
  "delay_salu_cycle3": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 4, "SALU")],
  "delay_second_next": [("ALUEXEC", 6, "VALU"), ("ALUEXEC", 7, "VALU"), ("ALUEXEC", 12, "VALU")],
  "lds_roundtrip": [("ALUEXEC", 9, "VALU"), ("VMEMEXEC", 21, "LDS"), ("VMEMEXEC", 23, "LDS")],
  "lds_waitcnt": [("VMEMEXEC", 3, "LDS"), ("ALUEXEC", 24, "VALU")],
  "lds_bpermute_dependency": [("VMEMEXEC", 3, "LDS"), ("ALUEXEC", 17, "VALU")],
  "mixed_alu": [("ALUEXEC", 2, "SALU"), ("ALUEXEC", 7, "VALU"), ("ALUEXEC", 13, "VALU"), ("ALUEXEC", 18, "VALU"),
                ("ALUEXEC", 28, "VALU"), ("ALUEXEC", 33, "SALU")],
  "mixed_lds": [("ALUEXEC", 9, "VALU"), ("VMEMEXEC", 21, "LDS"), ("VMEMEXEC", 23, "LDS"),
                ("ALUEXEC", 45, "VALU"), ("ALUEXEC", 50, "VALU")],
  "mixed_matrix": [("ALUEXEC", 43, "VALU"), ("ALUEXEC", 44, "VALU"), ("ALUEXEC", 50, "VALU"), ("ALUEXEC", 83, "VALU")],
  "single_wave_barrier": [("ALUEXEC", 3, "SALU")],
}

class TestSQTTCycleModel(unittest.TestCase):
  def test_exec_lifetime_filter(self):
    events = [NormalizedSQTTEvent(1, "ALUEXEC", None, None, "SALU"), NormalizedSQTTEvent(2, "WAVESTART", 0, None, None),
              NormalizedSQTTEvent(3, "ALUEXEC", None, None, "VALU"), NormalizedSQTTEvent(4, "WAVEEND", 0, 4, None),
              NormalizedSQTTEvent(5, "VMEMEXEC", None, None, "LDS")]
    self.assertEqual(_filter_exec_to_wave_lifetimes(events), events[1:4])

  def test_mock_trace_cases(self):
    for name, (case, expected) in CASES.items():
      with self.subTest(name=name):
        if not _emulated(case): self.skipTest("the lifted emulator does not run S_SETPC/S_SWAPPC")
        got = _run_mock_trace(case)
        self.assertListEqual(_structural_events(got), _structural_events(expected))

  def test_execution_timing(self):
    for name, expected in EXEC_TIMES.items():
      with self.subTest(name=name):
        if not _emulated(CASES[name][0]): self.skipTest("the lifted emulator does not run S_SETPC/S_SWAPPC")
        got = [(e.kind, e.time, e.op or "") for e in _timed_events(_run_mock_trace(CASES[name][0])) if e.kind in {"ALUEXEC", "VMEMEXEC"}]
        self.assertListEqual(got, expected)

  def test_s_nop_uses_low_four_immediate_bits(self):
    def trace(simm16: int):
      case = TraceCase(f"s_nop_{simm16}", [v_mov_b32_e32(v[0], 0), s_nop(simm16=simm16),
                                              v_mov_b32_e32(v[1], 1), s_endpgm()])
      return [(event.kind, event.time, event.op) for event in _timed_events(_run_mock_trace(case))]
    self.assertEqual(trace(15), trace(63))

  def test_rdna3_hw_id_uses_wave_id_and_simd_id_fields(self):
    out = (ctypes.c_uint32 * 8)()
    args = (ctypes.c_uint64 * 1)(ctypes.addressof(out))
    # each wave stores HW_ID1 and the legacy HW_ID (register 4) at out[2*wave], out[2*wave+1]
    code = b''.join(inst.to_bytes() for inst in [s_load_b64(s[0:1], s[0:1], soffset=NULL), s_waitcnt_lgkmcnt(sdst=NULL, simm16=0),
      s_getreg_b32(sdst=s[2], simm16=(31 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value), s_getreg_b32(sdst=s[3], simm16=(31 << 11) | 4),
      v_mov_b32_e32(v[1], s[2]), v_mov_b32_e32(v[2], s[3]), v_lshrrev_b32_e32(v[3], 5, v[0]), v_lshlrev_b32_e32(v[3], 3, v[3]),
      global_store_b64(addr=v[3], data=v[1:2], saddr=s[0:1]), s_endpgm()])
    buf = (ctypes.c_char * len(code))(*code)
    run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, 128, 1, 1, ctypes.addressof(args))
    self.assertEqual(list(out[0::2]), [0x000, 0x100, 0x001, 0x101])
    self.assertEqual(list(out[1::2]), [0, 0, 0, 0])

    field = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    case = TraceCase("rdna3_getreg_hw_id1", [s_getreg_b32(sdst=s[0], simm16=field), s_cmpk_eq_i32(sdst=s[0], simm16=0),
      s_cbranch_scc0(simm16=1), s_mov_b32(s[1], 1), s_endpgm()], local_size=96)
    got = _instruction_events(_run_mock_trace(case))
    self.assertIn((0, 12), [(e.wave, e.pc) for e in got])
    self.assertNotIn((1, 12), [(e.wave, e.pc) for e in got])

  def test_s_cmpk_scc_branch_att_issue_timing(self):
    field = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    def trace(target: int) -> list[tuple[int|None, int]]:
      instructions = [s_getreg_b32(sdst=s[0], simm16=field), s_cmpk_eq_i32(sdst=s[0], simm16=target),
                      s_cbranch_scc0(simm16=7), s_mov_b32(s[1], 1)]
      instructions += [s_add_u32(s[1], s[1], 1) for _ in range(6)] + [s_endpgm()]
      events = _instruction_events(_run_mock_trace(TraceCase(f"s_cmpk_scc_branch_{target}", instructions, local_size=32)))
      base = events[0].time
      return [(e.pc, e.time - base) for e in events if e.wave == 0]

    # Repeated gfx1100 ATT traces put both outcomes' S_CBRANCH_SCC0 at cycle 9;
    # the not-taken path resumes at cycle 12. The older SOPC branch-loop baseline remains unchanged.
    self.assertEqual(trace(0), [(0, 0), (4, 1), (8, 9), (12, 12), (16, 13), (20, 14), (24, 15), (28, 16), (32, 17), (36, 18)])
    self.assertEqual(trace(1), [(0, 0), (4, 1), (8, 9)])

  def test_multwave_zero_scc0_branch_and_silent_delay_issue_timing(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      (0, "none"): {0: [0, 1, 9, 12, 13, 21, 24, 32], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (1, "none"): {0: [0, 1, 9, 12, 13, 21, 31, 39], 1: [0, 1, 9, 12, 13, 21, 24, 32]},
      (0, "delay"): {0: [0, 1, 9, 12, 13, 21, 25, 33], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (1, "delay"): {0: [0, 1, 9, 12, 13, 21, 31, 39], 1: [0, 1, 9, 12, 13, 21, 25, 33]},
    }
    for (target, pad_kind), expected_by_slot in expected.items():
      pad = [] if pad_kind == "none" else [s_delay_alu(0)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target), s_cbranch_scc0(simm16=len(pad)),
              *pad, s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
      guard = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"multwave_zero_scc0_{target}_{pad_kind}", guard + body, local_size=96)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot, expected_times in expected_by_slot.items():
        with self.subTest(target=target, pad=pad_kind, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], expected_times)

  def test_s_getreg_hw_id1_issue_interval(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    for first_name, first_field in (("wave", wave_id), ("simd", simd_id)):
      for second_name, second_field in (("wave", wave_id), ("simd", simd_id)):
        for between in range(5):
          name = f"{first_name}_then_{second_name}_n{between}"
          instructions = [s_getreg_b32(s[0], first_field)]
          instructions += [s_mov_b32(s[i + 1], i + 3) for i in range(between)]
          instructions += [s_getreg_b32(s[6], second_field), s_mov_b32(s[7], 7), s_endpgm()]
          expected = [*range(between + 1), 8 + between, 9 + between]
          with self.subTest(name=name):
            got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_{name}", instructions, local_size=32)))
            times = [e.time - got[0].time for e in got if e.wave == 0]
            self.assertEqual(times, expected)

  def test_s_getreg_unbranched_nop_gap_cooldown(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      0: [0, 1, 9, 12, 20],
      1: [0, 1, 9, 12, 15, 20],
      2: [0, 1, 9, 12, 15, 16, 20],
      3: [0, 1, 9, 12, 15, 16, 17, 20],
      4: [0, 1, 9, 12, 15, 16, 17, 18, 20],
      5: [0, 1, 9, 12, 15, 16, 17, 18, 19, 20],
    }
    for count, expected_times in expected.items():
      body = [s_getreg_b32(s[0], wave_id), *[s_nop(0) for _ in range(count)],
              s_getreg_b32(s[1], simd_id), s_endpgm()]
      body_words = sum(inst.size() for inst in body[:-1]) // 4
      instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words), *body]
      got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_pair_nop_gap_{count}", instructions, local_size=96)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot in (0, 1):
        with self.subTest(nops=count, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], expected_times)

  def test_s_getreg_pure_valu_pair_gap_cooldown(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      0: [0, 1, 9, 12, 20],
      1: [0, 1, 9, 12, 13, 29],
      2: [0, 1, 9, 12, 13, 14, 30],
      4: [0, 1, 9, 12, 13, 14, 15, 16, 32],
    }
    for count, expected_times in expected.items():
      body = [s_getreg_b32(s[0], wave_id)]
      body += [v_mov_b32_e32(v[4 + i], i + 1) for i in range(count)]
      body += [s_getreg_b32(s[1], simd_id), s_endpgm()]
      body_words = sum(inst.size() for inst in body[:-1]) // 4
      instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words), *body]
      got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_pair_valu_gap_{count}", instructions, local_size=96, vgpr_count=16)))
      for slot in (0, 1):
        with self.subTest(valu_count=count, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], expected_times)

  def test_s_getreg_after_branch_salu_nop_tail(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    for tail_nops in range(11):
      pad = [s_mov_b32(s[10], 7)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 1), s_cbranch_scc0(simm16=len(pad)),
              *pad, *[s_nop(0) for _ in range(tail_nops)], s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
      body_words = sum(inst.size() for inst in body[:-1]) // 4
      instructions = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0), s_cbranch_scc0(simm16=body_words), *body]
      with self.subTest(tail_nops=tail_nops):
        got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_branch_salu_nop_tail_{tail_nops}", instructions, local_size=96)))
        wave = [event for event in got if event.wave == 1]
        getreg_time = max(32, 28 + tail_nops)
        expected = [0, 1, 9, 12, 13, 21, 24, *range(27, 27 + tail_nops), getreg_time, getreg_time + 8]
        self.assertEqual([event.time - wave[0].time for event in wave], expected)

  def test_s_getreg_two_wave_after_previous_branch_salu(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    for count in range(17):
      region = [s_lshl_b32(s[3], s[3], 2) for _ in range(count)] + [s_nop(0) for _ in range(16-count)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 0), s_cbranch_scc0(simm16=16), *region,
              s_getreg_b32(s[1], wave_id), *[s_mov_b32(s[10+i], i+7) for i in range(5)], s_getreg_b32(s[4], wave_id), s_endpgm()]
      body_words = sum(inst.size() for inst in body[:-1]) // 4
      instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words), *body]
      with self.subTest(previous_wave_salu_count=count):
        got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_two_wave_prev_salu_{count}", instructions, local_size=96)))
        wave0, wave1 = [ [event for event in got if event.wave == wave] for wave in (0, 1) ]
        last_salu = None if count == 0 else wave0[5 + count].time - wave0[0].time
        expected = 31 if last_salu is None else max(31, last_salu - 2)
        self.assertEqual([event.time - wave1[0].time for event in wave1[:6]],
                         [event.time - wave0[0].time for event in wave0[:6]])
        self.assertEqual(wave1[6].time - wave1[0].time, expected)

  def test_s_getreg_after_branch_valu_padding(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {1: [0, 1, 9, 12, 13, 21, 24, 40, 48],
                4: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 43, 51]}
    for target in (0, 1):
      for count, wanted in expected.items():
        pad = [v_mov_b32_e32(v[12 + i], i + 1) for i in range(count)]
        body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target), s_cbranch_scc0(simm16=len(pad)),
                *pad, s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
        body_words = sum(inst.size() for inst in body[:-1]) // 4
        instructions = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0), s_cbranch_scc0(simm16=body_words), *body]
        with self.subTest(target_wave=target, valu_count=count):
          got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_branch_valu_{count}_{target}", instructions,
                                                               local_size=96, vgpr_count=24)))
          wave = [event.time for event in got if event.wave == target]
          self.assertEqual([time - wave[0] for time in wave], wanted)

  def test_s_getreg_salu_valu_address_issue_vector(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      0: [0, 8, 9, 10, 11, 22, 23, 24, 25, 26, 27, 31, 36, 52],
      1: [0, 8, 9, 10, 11, 12, 28, 29, 30, 31, 32, 33, 37, 41, 57],
      2: [0, 8, 9, 10, 11, 12, 13, 29, 30, 31, 32, 33, 34, 38, 42, 58],
      3: [0, 8, 9, 10, 11, 12, 13, 14, 30, 31, 32, 33, 34, 35, 39, 43, 59],
      4: [0, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32, 33, 34, 35, 36, 40, 44, 60],
    }
    for valu_count, expected_times in expected.items():
      with self.subTest(valu_count=valu_count):
        instructions = [s_getreg_b32(s[0], wave_id), s_getreg_b32(s[1], simd_id), s_lshl_b32(s[1], s[1], 2),
                        s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)]
        instructions += [v_mov_b32_e32(v[i], i + 1) for i in range(4, 4 + valu_count)]
        instructions += [s_getreg_b32(s[3], wave_id), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
                        s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
                        ds_store_b32(addr=v[8], data0=v[4]), s_waitcnt(simm16=0), s_endpgm()]
        got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_salu_valu_address_{valu_count}", instructions,
                                                             local_size=32, vgpr_count=10)))
        times = [event.time - got[0].time for event in got if event.wave == 0]
        self.assertEqual(times, expected_times)

  def test_s_getreg_after_valu_two_selected_waves(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    body = [s_getreg_b32(s[0], wave_id), s_getreg_b32(s[1], simd_id), s_or_b32(s[0], s[0], s[1]),
            s_lshl_b32(s[0], s[0], 12), *[v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)],
            s_getreg_b32(s[3], wave_id), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
            s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
            s_endpgm()]
    instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
                    s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)] + body
    expected = {
      0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 42, 43, 44, 45, 46, 47, 51],
      1: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 43, 44, 45, 46, 47, 48, 52],
    }
    got = _instruction_events(_run_mock_trace(TraceCase("s_getreg_after_valu_two_selected_waves", instructions,
                                                        local_size=96, vgpr_count=16)))
    for slot, expected_times in expected.items():
      with self.subTest(slot=slot):
        events = [event for event in got if event.wave == slot]
        times = [event.time - events[0].time for event in events]
        self.assertEqual(times, expected_times)
    first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in expected}
    self.assertEqual(first_issue[1] - first_issue[0], 4)

  def test_s_getreg_after_valu_and_two_dependent_salu_tail(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected_by_placement = {
      "pre_valu": {
        0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 44, 45, 46, 47, 48, 49, 53],
        1: [0, 1, 9, 12, 21, 22, 23, 24, 25, 26, 27, 28, 29, 45, 46, 47, 48, 49, 50, 54],
      },
      "post_valu": {
        0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 42, 43, 44, 45, 46, 47, 51],
        1: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 43, 44, 45, 46, 47, 48, 52],
      },
    }
    fields = {"wave": wave_id, "simd": simd_id}
    for placement, expected_by_slot in expected_by_placement.items():
      for order in (("wave", "simd"), ("simd", "wave"), ("wave", "wave"), ("simd", "simd")):
        body = [s_getreg_b32(s[i], fields[field]) for i, field in enumerate(order)]
        body += [s_mov_b32(s[10 + i], i + 7) for i in range(2)]
        valu = [v_mov_b32_e32(v[4 + i], i + 1) for i in range(4)]
        salu_tail = [s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)]
        body += (*salu_tail, *valu) if placement == "pre_valu" else (*valu, *salu_tail)
        body += [s_getreg_b32(s[3], wave_id), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
                 s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]), s_endpgm()]
        body_words = sum(inst.size() for inst in body[:-1]) // 4
        instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=body_words), *body]
        got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_{placement}_salu_tail_{order}", instructions,
                                                            local_size=96, vgpr_count=16)))
        first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
        self.assertEqual(first_issue[1] - first_issue[0], 4)
        for slot, expected in expected_by_slot.items():
          with self.subTest(placement=placement, order=order, slot=slot):
            events = [event for event in got if event.wave == slot]
            self.assertEqual([event.time - events[0].time for event in events], expected)

  def test_s_getreg_two_wave_address_store_issue_vector(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    body = [s_getreg_b32(s[0], wave_id), s_getreg_b32(s[1], simd_id), s_lshl_b32(s[1], s[1], 2),
            s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12), *[v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)],
            s_getreg_b32(s[3], wave_id), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
            s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
            ds_store_b32(addr=v[8], data0=v[4]), s_waitcnt(simm16=0), s_endpgm()]
    instructions = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
                    s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)] + body
    expected = {
      0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 43, 44, 45, 46, 47, 48, 52, 73, 89],
      1: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 44, 45, 46, 47, 48, 49, 53, 78, 108],
    }
    got = _instruction_events(_run_mock_trace(TraceCase("s_getreg_two_wave_address_store_issue_vector", instructions,
                                                        local_size=96, vgpr_count=10)))
    for slot, expected_times in expected.items():
      with self.subTest(slot=slot):
        events = [event for event in got if event.wave == slot]
        times = [event.time - events[0].time for event in events]
        self.assertEqual(times, expected_times)
    first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in expected}
    self.assertEqual(first_issue[1] - first_issue[0], 4)

  def test_s_getreg_two_wave_pair_gap_matrix(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      ("nop", 0): {0: [0, 1, 9, 12, 20], 1: [0, 1, 9, 12, 20]},
      ("nop", 1): {0: [0, 1, 9, 12, 15, 20], 1: [0, 1, 9, 12, 15, 20]},
      ("nop", 2): {0: [0, 1, 9, 12, 15, 16, 20], 1: [0, 1, 9, 12, 15, 16, 20]},
      ("nop", 3): {0: [0, 1, 9, 12, 15, 16, 17, 20], 1: [0, 1, 9, 12, 15, 16, 17, 20]},
      ("nop", 4): {0: [0, 1, 9, 12, 15, 16, 17, 18, 20], 1: [0, 1, 9, 12, 15, 16, 17, 18, 20]},
      ("nop", 5): {0: [0, 1, 9, 12, 15, 16, 17, 18, 19, 20], 1: [0, 1, 9, 12, 15, 16, 17, 18, 19, 20]},
      ("move", 0): {0: [0, 1, 9, 12, 20], 1: [0, 1, 9, 12, 20]},
      ("move", 1): {0: [0, 1, 9, 12, 13, 21], 1: [0, 1, 9, 12, 13, 21]},
      ("move", 2): {0: [0, 1, 9, 12, 13, 14, 22], 1: [0, 1, 9, 12, 13, 14, 22]},
      ("move", 3): {0: [0, 1, 9, 12, 13, 14, 15, 23], 1: [0, 1, 9, 12, 13, 14, 15, 23]},
      ("move", 4): {0: [0, 1, 9, 12, 13, 14, 15, 16, 24], 1: [0, 1, 9, 13, 14, 15, 16, 17, 25]},
      ("move", 5): {0: [0, 1, 9, 12, 13, 14, 15, 16, 17, 25], 1: [0, 1, 9, 14, 15, 16, 17, 18, 19, 27]},
      ("dependent", 0): {0: [0, 1, 9, 12, 20], 1: [0, 1, 9, 12, 20]},
      ("dependent", 1): {0: [0, 1, 9, 12, 13, 22], 1: [0, 1, 9, 12, 13, 22]},
      ("dependent", 2): {0: [0, 1, 9, 12, 13, 14, 24], 1: [0, 1, 9, 12, 13, 14, 25]},
      ("dependent", 3): {0: [0, 1, 9, 12, 13, 14, 15, 26], 1: [0, 1, 9, 12, 13, 14, 15, 29]},
      ("dependent", 4): {0: [0, 1, 9, 12, 13, 14, 15, 16, 28], 1: [0, 1, 9, 13, 14, 15, 16, 17, 33]},
      ("dependent", 5): {0: [0, 1, 9, 12, 13, 14, 15, 16, 17, 30], 1: [0, 1, 9, 14, 15, 16, 17, 19, 21, 37]},
      ("valu", 0): {0: [0, 1, 9, 12, 20], 1: [0, 1, 9, 12, 20]},
      ("valu", 1): {0: [0, 1, 9, 12, 13, 29], 1: [0, 1, 9, 12, 13, 29]},
      ("valu", 2): {0: [0, 1, 9, 12, 13, 14, 30], 1: [0, 1, 9, 12, 13, 14, 30]},
      ("valu", 3): {0: [0, 1, 9, 12, 13, 14, 15, 31], 1: [0, 1, 9, 12, 13, 14, 15, 31]},
      ("valu", 4): {0: [0, 1, 9, 12, 13, 14, 15, 16, 32], 1: [0, 1, 9, 12, 13, 14, 15, 16, 32]},
      ("valu", 5): {0: [0, 1, 9, 12, 13, 14, 15, 16, 17, 33], 1: [0, 1, 9, 12, 14, 15, 16, 17, 18, 34]},
    }
    for (gap_kind, gap_count), expected_by_slot in expected.items():
      if gap_kind == "nop": gap = [s_nop(0) for _ in range(gap_count)]
      elif gap_kind == "move": gap = [s_mov_b32(s[10 + i], i + 7) for i in range(gap_count)]
      elif gap_kind == "dependent": gap = [s_lshl_b32(s[0], s[0], 2) for _ in range(gap_count)]
      else: gap = [v_mov_b32_e32(v[4 + i], i + 1) for i in range(gap_count)]
      body = [s_getreg_b32(s[0], wave_id), *gap, s_getreg_b32(s[1], simd_id), s_endpgm()]
      guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"s_getreg_pair_gap_{gap_kind}_{gap_count}", guard + body,
                                                          local_size=96, vgpr_count=16)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot, expected_times in expected_by_slot.items():
        with self.subTest(gap_kind=gap_kind, gap_count=gap_count, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], expected_times)

  def test_multwave_wave0_scalar_phase_issue_vectors(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      0: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 61],
          [0, 1, 9, 12, 13, 21, 31, 32, 33, 35, 37, 39, 50]),
      1: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 35, 36, 37, 38, 39, 40, 41, 49, 50, 51, 52, 53, 54, 62],
          [0, 1, 9, 12, 13, 21, 31, 32, 34, 36, 38, 40, 51]),
      2: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 50, 51, 52, 53, 54, 55, 63],
          [0, 1, 9, 12, 13, 21, 31, 33, 35, 37, 39, 41, 52]),
      3: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39, 40, 41, 51, 52, 53, 54, 55, 56, 64],
          [0, 1, 9, 12, 13, 21, 32, 34, 36, 38, 40, 42, 53]),
      4: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 38, 39, 40, 41, 52, 53, 54, 55, 56, 57, 65],
          [0, 1, 9, 12, 13, 21, 33, 35, 37, 39, 41, 43, 54]),
      5: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 40, 41, 53, 54, 55, 56, 57, 58, 66],
          [0, 1, 9, 12, 13, 21, 34, 36, 38, 40, 42, 44, 55]),
      6: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 40, 41, 54, 55, 56, 57, 58, 59, 67],
          [0, 1, 9, 12, 13, 21, 35, 37, 39, 41, 43, 45, 56]),
      7: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 41, 55, 56, 57, 58, 59, 60, 68],
          [0, 1, 9, 12, 13, 21, 36, 38, 40, 42, 44, 46, 57]),
      8: ([0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 56, 57, 58, 59, 60, 61, 69],
          [0, 1, 9, 12, 13, 21, 37, 39, 41, 43, 45, 47, 58]),
    }
    for prefix_nops, (want0, want1) in expected.items():
      region = [s_nop(0) for _ in range(prefix_nops)] + [s_lshl_b32(s[3], s[3], 2) for _ in range(8)] + \
               [s_nop(0) for _ in range(8 - prefix_nops)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 0), s_cbranch_scc0(simm16=16), *region,
              s_getreg_b32(s[1], wave_id), *[s_mov_b32(s[10 + i], i + 7) for i in range(5)],
              s_getreg_b32(s[4], wave_id), s_endpgm()]
      guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"wave0_scalar_phase_{prefix_nops}", guard + body,
                                                          local_size=96, vgpr_count=16)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot, wanted in ((0, want0), (1, want1)):
        with self.subTest(prefix_nops=prefix_nops, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], wanted)

  def test_multwave_inner_branch_wavepad_and_cmpk_controls(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    wavepad_expected = {
      (0, "nop", 4): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 36], 1: [0, 1, 9, 12, 13, 21, 33, 41]},
      (0, "move", 4): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 35, 43], 1: [0, 1, 9, 12, 13, 21, 32, 40]},
      (0, "dependent", 1): {0: [0, 1, 9, 12, 13, 21, 24, 34, 42], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (0, "dependent", 2): {0: [0, 1, 9, 12, 13, 21, 24, 25, 36, 44], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (0, "dependent", 3): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 38, 46], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (0, "dependent", 4): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 40, 48], 1: [0, 1, 9, 12, 13, 21, 31, 39]},
      (0, "dependent", 5): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 42, 50], 1: [0, 1, 9, 12, 13, 21, 32, 40]},
      (0, "dependent", 6): {0: [0, 1, 9, 12, 13, 21, 24, 25, 26, 27, 28, 29, 44, 52], 1: [0, 1, 9, 12, 13, 21, 31, 41]},
      (1, "dependent", 6): {0: [0, 1, 9, 12, 13, 21, 31, 43], 1: [0, 1, 9, 12, 13, 21, 24, 25, 26, 28, 29, 30, 44, 52]},
    }
    for (target, pad_kind, pad_count), expected_by_slot in wavepad_expected.items():
      if pad_kind == "nop": pad = [s_nop(0) for _ in range(pad_count)]
      elif pad_kind == "move": pad = [s_mov_b32(s[10 + i], i + 7) for i in range(pad_count)]
      else: pad = [s_lshl_b32(s[0], s[0], 2) for _ in range(pad_count)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], target), s_cbranch_scc0(simm16=len(pad)),
              *pad, s_getreg_b32(s[1], wave_id), s_getreg_b32(s[2], simd_id), s_endpgm()]
      guard = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"wavepad_{target}_{pad_kind}_{pad_count}", guard + body, local_size=96)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot, wanted in expected_by_slot.items():
        with self.subTest(target=target, pad_kind=pad_kind, pad_count=pad_count, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], wanted)

    for pad_count, want_slot1_tail in ((0, 31), (1, 31), (2, 31), (3, 31), (4, 32), (5, 32), (6, 31)):
      pad = [s_nop(0) for _ in range(pad_count)]
      body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 0), s_cbranch_scc0(simm16=pad_count), *pad, s_nop(0), s_endpgm()]
      guard = [s_getreg_b32(s[3], simd_id), s_cmpk_eq_i32(s[3], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"minimal_branchpad_0_nop_{pad_count}", guard + body, local_size=96)))
      with self.subTest(minimal_branchpad_nop=pad_count):
        events1 = [event for event in got if event.wave == 1]
        self.assertEqual([event.time - events1[0].time for event in events1], [0, 1, 9, 12, 13, 21, want_slot1_tail])

    # S_CMPK_EQ_I32 reads sdst as an SGPR source without clobbering sdst readiness for subsequent dependent SALUs.
    salus = [s_lshl_b32(s[0], s[0], 2) for _ in range(5)]
    body = [s_getreg_b32(s[0], wave_id), s_cmpk_eq_i32(s[0], 1), s_cbranch_scc0(simm16=0), *salus, s_getreg_b32(s[1], wave_id), s_endpgm()]
    guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
             s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
    got = _instruction_events(_run_mock_trace(TraceCase("branch_phase_salu_1_0_dependent", guard + body, local_size=96)))
    for slot, wanted in ((0, [0, 1, 9, 12, 13, 21, 31, 32, 33, 34, 35, 51]),
                         (1, [0, 1, 9, 12, 13, 21, 24, 25, 26, 33, 35, 50])):
      events = [event for event in got if event.wave == slot]
      self.assertEqual([event.time - events[0].time for event in events], wanted)

  def test_multwave_wider_getreg_salu_ib_and_valu_sgpr_controls(self):
    wave_id = (4 << 11) | HWREG_RDNA3.HW_REG_HW_ID1.value
    simd_id = (1 << 11) | (8 << 6) | HWREG_RDNA3.HW_REG_HW_ID1.value
    expected = {
      ("move", 2, 0): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 35, 36, 37, 38, 39, 40, 44],
                       1: [0, 1, 9, 12, 21, 22, 23, 24, 25, 37, 38, 39, 40, 41, 42, 46]},
      ("move", 3, 4): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 45, 46, 47, 48, 49, 50, 54],
                       1: [0, 1, 9, 12, 22, 23, 24, 25, 26, 27, 29, 30, 31, 32, 48, 49, 50, 51, 52, 53, 57]},
      ("move", 4, 4): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 46, 47, 48, 49, 50, 51, 55],
                       1: [0, 1, 9, 12, 23, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 50, 51, 52, 53, 54, 55, 59]},
      ("chain", 2, 4): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 44, 45, 46, 47, 48, 49, 53],
                        1: [0, 1, 9, 12, 21, 22, 23, 24, 25, 27, 28, 29, 30, 46, 47, 48, 49, 50, 51, 55]},
      ("chain", 3, 0): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 38, 39, 40, 41, 42, 44, 48],
                        1: [0, 1, 9, 12, 22, 23, 24, 25, 27, 29, 45, 46, 47, 48, 49, 50, 54]},
      ("chain", 4, 0): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 40, 41, 42, 44, 46, 48, 52],
                        1: [0, 1, 9, 12, 23, 24, 25, 27, 29, 31, 33, 49, 50, 51, 52, 53, 54, 58]},
      ("chain", 4, 4): {0: [0, 1, 9, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 46, 47, 48, 49, 50, 51, 55],
                        1: [0, 1, 9, 12, 23, 24, 25, 27, 29, 31, 33, 34, 35, 36, 37, 53, 54, 55, 56, 57, 58, 62]},
    }
    for (salu_kind, salu_count, valu_count), expected_by_slot in expected.items():
      extra_salu = [s_lshl_b32(s[1], s[1], 2) for _ in range(salu_count)] if salu_kind == "chain" else \
                   [s_mov_b32(s[10 + i], i + 7) for i in range(salu_count)]
      body = [s_getreg_b32(s[0], wave_id), s_getreg_b32(s[1], simd_id), *extra_salu,
              s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12),
              *[v_mov_b32_e32(v[4 + i], i + 1) for i in range(valu_count)],
              s_getreg_b32(s[3], wave_id), s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], 4), s_mov_b32(s[5], 128),
              s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]), s_endpgm()]
      guard = [s_getreg_b32(s[2], simd_id), s_cmpk_eq_i32(s[2], 0),
               s_cbranch_scc0(simm16=sum(inst.size() for inst in body[:-1]) // 4)]
      got = _instruction_events(_run_mock_trace(TraceCase(f"wider_getreg_{salu_kind}{salu_count}_v{valu_count}", guard + body,
                                                          local_size=96, vgpr_count=16)))
      first_issue = {slot: min(event.time for event in got if event.wave == slot) for slot in (0, 1)}
      self.assertEqual(first_issue[1] - first_issue[0], 4)
      for slot, wanted in expected_by_slot.items():
        with self.subTest(salu_kind=salu_kind, salu_count=salu_count, valu_count=valu_count, slot=slot):
          events = [event for event in got if event.wave == slot]
          self.assertEqual([event.time - events[0].time for event in events], wanted)

  def test_lds_operand_ready_after_valu_execution(self):
    cases = [
      (TraceCase("att_lds_after_vmov_imm", [v_mov_b32_e32(v[0], 0), ds_store_b32(addr=v[0], data0=v[0]),
                                               ds_load_b32(vdst=v[1], addr=v[0]), s_waitcnt(0), s_endpgm()], local_size=32),
       [("INST", 15, "LDS_WR_2"), ("INST", 16, "LDS_RD"), ("IMMEDIATE", 33, None)]),
      (TraceCase("att_lds_after_vmov_copy", [v_mov_b32_e32(v[0], 0), v_mov_b32_e32(v[1], v[0]),
                                               ds_store_b32(addr=v[1], data0=v[0]), ds_load_b32(vdst=v[2], addr=v[1]),
                                               s_waitcnt(0), s_endpgm()], local_size=32),
       [("INST", 21, "LDS_WR_2"), ("INST", 22, "LDS_RD"), ("IMMEDIATE", 39, None)]),
      (TraceCase("att_lds_after_vadd", [v_mov_b32_e32(v[0], 0), v_mov_b32_e32(v[1], 0), v_add_f32_e32(v[2], v[0], v[1]),
                                         ds_store_b32(addr=v[2], data0=v[0]), ds_load_b32(vdst=v[3], addr=v[2]),
                                         s_waitcnt(0), s_endpgm()], local_size=32),
       [("INST", 21, "LDS_WR_2"), ("INST", 22, "LDS_RD"), ("IMMEDIATE", 39, None)]),
      (TraceCase("att_lds_load_only", [v_mov_b32_e32(v[0], 0), ds_load_b32(vdst=v[1], addr=v[0]), s_waitcnt(0), s_endpgm()], local_size=32),
       [("INST", 15, "LDS_RD"), ("IMMEDIATE", 29, None)]),
      (TraceCase("att_lds_store_only", [v_mov_b32_e32(v[0], 0), ds_store_b32(addr=v[0], data0=v[0]), s_waitcnt(0), s_endpgm()], local_size=32),
       [("INST", 15, "LDS_WR_2"), ("IMMEDIATE", 31, None)]),
    ]
    # ATT issue timestamps (time + stall), rebased to the first vector instruction, from gfx1100 captures on 2026-12-17.
    for case, expected in cases:
      with self.subTest(name=case.name):
        got = [(e.kind, e.time, e.op) for e in _timed_events(_run_mock_trace(case)) if e.kind == "IMMEDIATE" or e.op in {"LDS_WR_2", "LDS_RD"}]
        self.assertListEqual(got, expected)

  def test_composition_timing(self):
    for name, (case, expected) in COMPOSITION_CASES.items():
      with self.subTest(name=name): self.assertListEqual([e.time for e in _timed_events(_run_mock_trace(case))], expected)

  def test_exec_composition_timing(self):
    for name, (case, expected) in EXEC_COMPOSITION_CASES.items():
      with self.subTest(name=name):
        self.assertListEqual([e.time for e in _timed_events(_run_mock_trace(case)) if e.kind in {"ALUEXEC", "VMEMEXEC"}], expected)

  def test_lds_att_waitcnt_issue_cycles(self):
    # gfx1100 ATT single-op captures, cycles from LDS issue to the following S_WAITCNT.
    expected = {"lds_store_addtid_waitcnt": 14, "lds_load_addtid_waitcnt": 14, "lds_load_b64_waitcnt": 16,
                "lds_load_b96_waitcnt": 19, "lds_load_b128_waitcnt": 20, "lds_permute_waitcnt": 18,
                "lds_swizzle_waitcnt": 14, "lds_store_2addr_b32_waitcnt": 18, "lds_store_2addr_b64_waitcnt": 22,
                "lds_load_2addr_b64_waitcnt": 18, "lds_add_u32_waitcnt": 16, "lds_add_rtn_u64_waitcnt": 19,
                "lds_cmpstore_b64_waitcnt": 22, "lds_store_b64": 18, "lds_store_b96": 21, "lds_store_b128": 22}
    for name, wait_cycle in expected.items():
      with self.subTest(name=name):
        wait_times = [event.time for event in _timed_events(_run_mock_trace(CASES[name][0])) if event.kind == "IMMEDIATE"]
        self.assertEqual(wait_times, [wait_cycle])

  def test_lds_store_lane_address_bank_conflicts(self):
    # One-wave gfx1100 ATT stride sweep, with wait cycles measured from each store issue.
    expected = {
      32: {0:16, 4:16, 8:17, 12:16, 16:19, 24:17, 32:23, 64:31, 96:23, 128:47},
      64: {0:18, 4:48, 8:18, 12:48, 16:20, 24:18, 32:24, 64:32, 96:24, 128:48},
      96: {0:21, 4:49, 8:49, 12:49, 16:21, 24:49, 32:25, 64:33, 96:25, 128:49},
      128:{0:22, 4:50, 8:50, 12:50, 16:22, 24:50, 32:26, 64:34, 96:26, 128:50},
    }
    stores = {32: lambda: ds_store_b32(addr=v[8], data0=v[4]), 64: lambda: ds_store_b64(addr=v[8], data0=v[4:5]),
              96: lambda: ds_store_b96(addr=v[8], data0=v[4:6]), 128: lambda: ds_store_b128(addr=v[8], data0=v[4:7])}
    for width, strides in expected.items():
      instructions = [s_getreg_b32(s[0], (4 << 11) | 23), s_getreg_b32(s[1], (1 << 11) | (8 << 6) | 23),
                      s_lshl_b32(s[1], s[1], 2), s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)] + \
                     [v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)]
      waits = []
      for stride, cycles in strides.items():
        instructions += [v_mul_lo_u32(v[8], v[0], stride), v_add_nc_u32_e32(v[8], s[0], v[8])]
        store = stores[width]()
        store_pc = sum(inst.size() for inst in instructions)
        wait_pc = store_pc + store.size()
        instructions += [store, s_waitcnt(simm16=0)]
        waits.append((stride, store_pc, wait_pc, cycles))
      instructions.append(s_endpgm())
      case = TraceCase(f"lds_store_b{width}_bank_conflicts", instructions, local_size=32, vgpr_count=10)
      code = b"".join(inst.to_bytes() for inst in case.instructions)
      buf = (ctypes.c_char * len(code))(*code)
      sqtt_traces.clear()
      with Context(PROFILE=1):
        run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
      self.assertEqual(len(sqtt_traces), 1)
      events = _timed_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
      for stride, store_pc, wait_pc, cycles in waits:
        with self.subTest(width=width, stride=stride):
          store_event = next(event for event in events if event.kind == "INST" and event.pc == store_pc)
          wait_event = next(event for event in events if event.kind == "IMMEDIATE" and event.pc == wait_pc)
          self.assertEqual(wait_event.time - store_event.time, cycles)

  def test_lds_store_bank_conflict_queue_overlap(self):
    # Repeated gfx1100 ATT captures: the final store determines its own wait point, even with a prior store pending.
    cases = {
      32: (4, lambda: ds_store_b32(addr=v[8], data0=v[4]), 16, 47),
      64: (8, lambda: ds_store_b64(addr=v[8], data0=v[4:5]), 18, 48),
      96: (16, lambda: ds_store_b96(addr=v[8], data0=v[4:6]), 21, 49),
      128:(16, lambda: ds_store_b128(addr=v[8], data0=v[4:7]), 22, 50),
    }
    for width, (safe_stride, make_store, safe_wait, conflict_wait) in cases.items():
      instructions = [s_getreg_b32(s[0], (4 << 11) | 23), s_getreg_b32(s[1], (1 << 11) | (8 << 6) | 23),
                      s_lshl_b32(s[1], s[1], 2), s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12)] + \
                     [v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)]
      waits = []
      for first_stride, second_stride, expected in [(128, 128, conflict_wait), (128, safe_stride, safe_wait),
                                                    (safe_stride, 128, conflict_wait), (0, 0, safe_wait)]:
        instructions += [v_mul_lo_u32(v[8], v[0], first_stride), v_add_nc_u32_e32(v[8], s[0], v[8])]
        instructions.append(make_store())
        instructions += [s_add_u32(s[2], s[0], 4096), v_mul_lo_u32(v[8], v[0], second_stride),
                         v_add_nc_u32_e32(v[8], s[2], v[8])]
        store_pc = sum(inst.size() for inst in instructions)
        instructions.append(make_store())
        wait_pc = sum(inst.size() for inst in instructions)
        instructions.append(s_waitcnt(simm16=0))
        waits.append((first_stride, second_stride, store_pc, wait_pc, expected))
      instructions.append(s_endpgm())
      case = TraceCase(f"lds_store_b{width}_queue_overlap", instructions, local_size=32, vgpr_count=10)
      code = b"".join(inst.to_bytes() for inst in case.instructions)
      buf = (ctypes.c_char * len(code))(*code)
      sqtt_traces.clear()
      with Context(PROFILE=1):
        run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
      self.assertEqual(len(sqtt_traces), 1)
      events = _timed_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
      for first_stride, second_stride, store_pc, wait_pc, cycles in waits:
        with self.subTest(width=width, first_stride=first_stride, second_stride=second_stride):
          store_event = next(event for event in events if event.kind == "INST" and event.pc == store_pc)
          wait_event = next(event for event in events if event.kind == "IMMEDIATE" and event.pc == wait_pc)
          self.assertEqual(wait_event.time - store_event.time, cycles)

  def test_lds_store_crosswave_bank_serialization(self):
    # RX 7900 XTX ATT two-wave controls: a prior same-bank wave adds 23 cycles to the later wave's wait.
    expected_base = {32:16, 64:18, 96:21, 128:22}
    stores = {32: lambda: ds_store_b32(addr=v[8], data0=v[4]), 64: lambda: ds_store_b64(addr=v[8], data0=v[4:5]),
              96: lambda: ds_store_b96(addr=v[8], data0=v[4:6]), 128: lambda: ds_store_b128(addr=v[8], data0=v[4:7])}
    for width, base in expected_base.items():
      safe = (1 << (((width + 31) // 32 - 1).bit_length())) * 4
      bank_span = 1 << (((width + 31) // 32 - 1).bit_length())
      for label, wave0_stride, wave1_stride in (("safe_conflict", safe, 128), ("conflict_safe", 128, safe),
                                                 ("safe_safe", safe, safe), ("conflict_conflict", 128, 128)):
        body = [s_getreg_b32(s[0], (4 << 11) | 23), s_getreg_b32(s[1], (1 << 11) | (8 << 6) | 23),
                s_lshl_b32(s[1], s[1], 2), s_or_b32(s[0], s[0], s[1]), s_lshl_b32(s[0], s[0], 12),
                *[v_mov_b32_e32(v[i], i + 1) for i in range(4, 8)], s_getreg_b32(s[3], (4 << 11) | 23),
                s_cmpk_eq_i32(s[3], 0), s_mov_b32(s[4], wave0_stride), s_mov_b32(s[5], wave1_stride),
                s_cselect_b32(s[6], s[4], s[5]), v_mul_lo_u32(v[8], v[0], s[6]), v_add_nc_u32_e32(v[8], s[0], v[8]),
                stores[width](), s_waitcnt(simm16=0), s_endpgm()]
        simd_field = (1 << 11) | (8 << 6) | 23
        branch_words = sum(inst.size() for inst in body[:-1]) // 4
        instructions = [s_getreg_b32(s[2], simd_field), s_cmpk_eq_i32(s[2], 0), s_cbranch_scc0(simm16=branch_words)] + body
        store_pc = sum(inst.size() for inst in instructions[:-3])
        wait_pc = store_pc + instructions[-3].size()
        case = TraceCase(f"lds_store_b{width}_{label}", instructions, local_size=96, vgpr_count=10)
        code = b"".join(inst.to_bytes() for inst in case.instructions)
        buf = (ctypes.c_char * len(code))(*code)
        sqtt_traces.clear()
        with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
        events = _timed_events(normalize_mock_trace(sqtt_traces.pop(), instructions))
        wave0_gap = expected_base[width] if wave0_stride == safe else expected_base[width] + 32 - bank_span
        wave1_gap = expected_base[width] + (23 if wave0_stride == 128 else 0) + \
                    (max(0, 15 - bank_span) if wave1_stride == 128 else 0)
        for slot, cycles in ((0, wave0_gap), (1, wave1_gap)):
          with self.subTest(width=width, order=label, slot=slot):
            store_event = next(event for event in events if event.kind == "INST" and event.pc == store_pc and event.wave == slot)
            wait_event = next(event for event in events if event.kind == "IMMEDIATE" and event.pc == wait_pc and event.wave == slot)
            self.assertEqual(wait_event.time - store_event.time, cycles)

  def test_large_delta_packet(self):
    blob = _run_mock_blob(CASES["lds_roundtrip"][0])
    self.assertTrue(any(isinstance(pkt, TS_DELTA_OR_MARK) for pkt in decode(blob)))

  def test_finalize_idempotent(self):
    builder = RDNA3SQTTTraceBuilder()
    instructions = [s_mov_b32(s[0], 1), v_mov_b32_e32(v[0], s[0])] + [v_mov_b32_e32(v[i], i) for i in range(1, 7)] + \
                   [s_add_u32(s[1], s[2], 3)]
    for inst in instructions: builder.emit(0, inst, None)
    builder.finish(0)
    first = builder.finalize()
    self.assertTrue(any(isinstance(pkt, ALUEXEC) and pkt.src == AluSrc.VALU_SALU for pkt in decode(first)))
    self.assertEqual(first, builder.finalize())

  def test_selected_trace_slot(self):
    selected = {"simd": getenv("SQTT_SIMD_SEL", 0), "sa": getenv("SQTT_SA_SEL", 0), "wgp": getenv("SQTT_WGP_SEL", 0)}
    def packet(**fields):
      raw = WAVESTART.encoding.default
      for name, value in {**selected, "wave": 0, "id7": 0, **fields}.items(): raw = getattr(WAVESTART, name).set(raw, value)
      return WAVESTART.from_raw(raw)
    self.assertTrue(_selected_trace_slot(packet()))
    self.assertFalse(_selected_trace_slot(packet(simd=(selected["simd"] + 1) % 4)))
    self.assertFalse(_selected_trace_slot(packet(sa=1 - selected["sa"])))
    self.assertFalse(_selected_trace_slot(packet(wgp=(selected["wgp"] + 1) % 8)))

  def test_multi_wave_selected_simd(self):
    for name, expected in {"multi_wave_salu": [0] * 7 + [1] * 7 + [2] * 7,
                           "multi_wave_valu": [0] * 7 + [1] * 7,
                           "multi_wave_lds": [0] * 4 + [1] * 4}.items():
      with self.subTest(name=name):
        got = _instruction_events(_run_mock_trace(MULTIWAVE_CASES[name]))
        self.assertEqual([event.wave for event in got], expected)

  def test_multi_wave_barrier_issue_order(self):
    case = TraceCase("multi_wave_barrier_issue_order", [s_load_b64(s[0:1], s[0:1], soffset=NULL), s_waitcnt_lgkmcnt(sdst=NULL, simm16=0),
                       s_add_u32(s[2], s[2], 1), s_barrier(), *[s_add_u32(s[2], s[2], 1) for _ in range(4)], s_endpgm()], local_size=128)
    kernargs = (ctypes.c_uint64 * 1)(0)
    got = [(event.wave, event.pc, event.kind) for event in _instruction_events(_run_mock_trace(case, ctypes.addressof(kernargs)))]
    self.assertEqual(got[:12], [(0, 0, "INST"), (1, 0, "INST"), (0, 8, "IMMEDIATE"), (0, 12, "INST"), (1, 8, "IMMEDIATE"),
                               (1, 12, "INST"), (0, 16, "INST"), (1, 16, "INST"), (0, 20, "INST"), (0, 24, "INST"),
                               (1, 20, "INST"), (1, 24, "INST")])
    self.assertEqual(got[12:16], [(0, 28, "INST"), (0, 32, "INST"), (1, 28, "INST"), (1, 32, "INST")])

  def test_multiwave_scalar_wait_overlaps_vector_issue(self):
    builder = RDNA3SQTTTraceBuilder(workgroup_waves=2)
    builder.emit(0, s_waitcnt_lgkmcnt(sdst=NULL, simm16=0), None)
    builder.emit(0, v_mov_b32_e32(v[0], 0), None)
    builder.emit(2, s_waitcnt_lgkmcnt(sdst=NULL, simm16=0), None)
    builder.finish(0)
    builder.finish(2)
    events = [(type(pkt).__name__, pkt.wave, pkt._time) for pkt in decode(builder.finalize()) if isinstance(pkt, (IMMEDIATE, VALUINST))]
    self.assertEqual(events, [("IMMEDIATE", 0, 2), ("VALUINST", 0, 3), ("IMMEDIATE", 1, 3)])

  def test_multi_wave_execution(self):
    for name, expected in MULTIWAVE_EXEC_TIMES.items():
      with self.subTest(name=name):
        trace = _run_mock_trace(MULTIWAVE_CASES[name])
        base = _instruction_events(trace)[0].time
        exec_events = [event for event in trace if event.kind in {"ALUEXEC", "VMEMEXEC"}]
        self.assertEqual([event.time - base for event in exec_events], expected)
        if name == "multi_wave_lds": self.assertEqual([event.op for event in exec_events], ["LDS"] * 4 + ["LDS_ALT"] * 4 + ["LDS"] * 4)

  def test_multiwave_lds_issue_gap_is_filled(self):
    case = TraceCase("multiwave_lds_issue_gap", [v_mov_b32_e32(v[0], 0), ds_load_b64(vdst=v[2:3], addr=v[0]), s_waitcnt(),
                       s_endpgm()], local_size=96)
    got = [(event.wave, event.kind, event.time) for event in _timed_events(_run_mock_trace(case))
           if event.wave is not None and event.kind in {"INST", "VALUINST", "IMMEDIATE"}]
    self.assertEqual(got, [(0, "VALUINST", 0), (1, "VALUINST", 4), (0, "INST", 15), (1, "INST", 19),
                           (0, "IMMEDIATE", 31), (1, "IMMEDIATE", 35)])

  # gfx1100 rocprofv3 ATT controls (extra/sqtt/examples/gfx1100/att_lds_contention_*_20261221), identical across 3 repeats.
  _LDS_STORE = [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0), s_endpgm()]
  _LDS_LOAD = [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0), s_endpgm()]

  def test_lds_launch_window_penalty(self):
    # each wave's first LDS op pays 17 cycles while the workgroup's last wave is still launching
    for name, body, waves, gap in [("store_w4", self._LDS_STORE, 4, 16), ("store_w5", self._LDS_STORE, 5, 16),
                                   ("store_w8", self._LDS_STORE, 8, 33), ("load_w4", self._LDS_LOAD, 4, 14), ("load_w5", self._LDS_LOAD, 5, 31)]:
      with self.subTest(name=name):
        gaps = _wave_issue_gaps(TraceCase(f"lds_launch_{name}", body, local_size=32 * waves))
        self.assertEqual({w: g[1] for w, g in gaps.items()}, {w: gap for w in gaps})

  def test_lds_after_smem_wait_skips_launch_penalty(self):
    kernargs = (ctypes.c_uint64 * 1)(0)
    smem = [s_load_b64(sdata=s[4:5], sbase=s[0:1], offset=0), s_waitcnt(simm16=0)]
    gaps = _wave_issue_gaps(TraceCase("lds_launch_after_smem", smem + self._LDS_STORE, local_size=256), ctypes.addressof(kernargs))
    # past wave startup the store still reads its VALU address 18 cycles after the VALU issue
    self.assertEqual(gaps[0][-2:], [18, 16])

  def test_barrier_release_after_lds(self):
    # SIMD0 arrivals are accepted 7 cycles apart and release 12 cycles after the last arrival in launch order
    case = TraceCase("lds_barrier_release_w4", [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0),
                                                s_barrier(), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0), s_endpgm()], local_size=128)
    gaps = _wave_issue_gaps(case)
    self.assertEqual((gaps[0][2:4], gaps[1][2:4]), ([1, 25], [4, 19]))

  def test_partial_lgkmcnt_waits_for_older_lds(self):
    case = TraceCase("partial_lgkmcnt", [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_load_b32(vdst=v[2], addr=v[1]), ds_load_b128(vdst=v[4:7], addr=v[1]),
                                         s_waitcnt_lgkmcnt(sdst=NULL, simm16=1), s_waitcnt_lgkmcnt(sdst=NULL, simm16=0), s_endpgm()], local_size=32)
    gaps = _wave_issue_gaps(case)[0]
    # lgkmcnt(1) returns with the first ds_load_b32 (14 cycles), not the later ds_load_b128
    self.assertEqual(gaps[1] + gaps[2], 14)
    self.assertGreater(gaps[3], 0)

  def test_valu_dep_delay_forwards(self):
    # gfx1100 ATT reduce kernels: a dependent VALU behind S_DELAY_ALU VALU_DEP_1 issues 5 cycles after its producer
    case = TraceCase("valu_dep_forward", [v_mov_b32_e32(v[1], 1), v_add_f32_e32(v[2], v[1], v[1]), s_delay_alu(1), v_add_f32_e32(v[3], v[2], v[2]),
                                          s_delay_alu(1), v_add_f32_e32(v[4], v[3], v[3]), s_endpgm()], local_size=32)
    self.assertEqual(_wave_issue_gaps(case)[0][-1], 5)

  def test_vmem_valu_spacing(self):
    # gfx1100 ATT gemm/elementwise kernels: VMEM storing VALU data issues 18 cycles after the VALU; a VALU after VMEM waits for the
    # VMEM VGPR reads (2 cycles per op) plus 6
    buf = (ctypes.c_uint32 * 64)()
    args = (ctypes.c_uint64 * 1)(ctypes.addressof(buf))
    case = TraceCase("vmem_valu_spacing", [s_load_b64(s[0:1], s[0:1], soffset=NULL), s_waitcnt_lgkmcnt(sdst=NULL, simm16=0),
                                           v_mov_b32_e32(v[2], 0), v_mov_b32_e32(v[1], 7), global_store_b32(addr=v[2], data=v[1], saddr=s[0:1]),
                                           global_store_b32(addr=v[2], data=v[2], saddr=s[0:1]), v_add_nc_u32_e32(v[3], 1, v[3]), s_endpgm()],
                     local_size=32)
    self.assertEqual(_wave_issue_gaps(case, ctypes.addressof(args))[0][-3:], [18, 1, 9])

  # gfx1100 ATT real-kernel (att_real_kernels_20261221) and LDS (att_lds_contention_smem_20261221) captures
  _LDS_LOAD_HEAD = [v_lshlrev_b32_e32(v[1], 2, v[0]), ds_load_b32(vdst=v[2], addr=v[1])]

  def _post_startup_gaps(self, name:str, body:list) -> list[int]:
    kernargs = (ctypes.c_uint64 * 1)(0)
    smem = [s_load_b64(sdata=s[4:5], sbase=s[0:1], offset=0), s_waitcnt(simm16=0)]
    return _wave_issue_gaps(TraceCase(name, smem + body + [s_endpgm()], local_size=32), ctypes.addressof(kernargs))[0][len(smem):]

  def test_valu_after_lds_reads_vgprs(self):
    # past wave startup the VALU directly after an LDS op waits 8 cycles for the LDS VGPR reads; later VALUs do not
    gaps = self._post_startup_gaps("valu_after_lds", self._LDS_LOAD_HEAD + [v_mov_b32_e32(v[3], 0), v_mov_b32_e32(v[4], 0), s_waitcnt(simm16=0)])
    self.assertEqual(gaps[1:3], [8, 1])

  def test_vcmpx_exec_after_lds(self):
    # past wave startup V_CMPX directly after an LDS op writes EXEC 2 cycles sooner (16 instead of 18 to a dependent branch)
    tail = [v_cmpx_gt_u32_e32(16, v[0]), s_cbranch_execz(1), s_nop(0)]
    after_lds = self._post_startup_gaps("vcmpx_after_lds", self._LDS_LOAD_HEAD + tail + [s_waitcnt(simm16=0)])
    plain = self._post_startup_gaps("vcmpx_plain", [v_lshlrev_b32_e32(v[1], 2, v[0])] + tail)
    self.assertEqual((after_lds[2], plain[1]), (16, 18))

  def test_v0_launch_forward(self):
    # an integer VALU reading only the launch v0 releases S_DELAY_ALU VALU_DEP_1 5 cycles later; 32-bit integer multiplies and
    # float ops keep the cold 8
    for name, first, gap in [("shift", v_lshlrev_b32_e32(v[1], 2, v[0]), 5), ("and", v_and_b32_e32(v[1], 15, v[0]), 5),
                             ("mul_lo", v_mul_lo_u32(v[1], v[0], 3), 8), ("add_f32", v_add_f32_e32(v[1], v[0], v[0]), 8)]:
      with self.subTest(name=name):
        case = TraceCase(f"v0_forward_{name}", [first, s_delay_alu(1), v_add_nc_u32_e32(v[2], v[1], v[1]), s_endpgm()], local_size=32)
        self.assertEqual(_wave_issue_gaps(case)[0], [gap])

  def test_vop3sd_sgpr_holds_salu(self):
    # a VOP3SD carry-out to an SGPR holds the next SALU 16 cycles; VCC carry-outs do not
    for name, sdst, gap in [("sgpr", s[4], 16), ("vcc", VCC_LO, 1)]:
      with self.subTest(name=name):
        case = TraceCase(f"vop3sd_{name}", [v_add_co_u32(v[1], sdst, v[0], 1), s_add_u32(s[6], s[6], 1), s_endpgm()], local_size=32)
        self.assertEqual(_wave_issue_gaps(case)[0], [gap])

  def test_smem_issue_spacing(self):
    # SMEM issues 10 cycles after the previous SMEM unless back to back, and 7 cycles after a SALU writing one of its sources
    kernargs = (ctypes.c_uint64 * 1)(0)
    load, wait = s_load_b64(s[6:7], s[0:1], soffset=NULL), s_waitcnt(simm16=0)
    for name, body, gaps in [("spacing", [s_load_b64(s[4:5], s[0:1], soffset=NULL), s_mov_b32(s[8], 0), load], [1, 9]),
                             ("salu_raw", [s_mov_b32(s[0], s[0]), load], [7]), ("salu_free", [s_mov_b32(s[8], 0), load], [1])]:
      with self.subTest(name=name):
        got = _wave_issue_gaps(TraceCase(f"smem_issue_{name}", body + [wait, s_endpgm()], local_size=32), ctypes.addressof(kernargs))
        self.assertEqual(got[0][:len(gaps)], gaps)

  def test_post_smem_lds_store_and_barrier(self):
    # after a shared SMEM fill, LDS stores complete CU-wide 2 cycles apart (S0w0, S1w0, S1w1, S0w1, ...), odd wave slots reach the
    # barrier one cycle later, and the barrier releases 14 cycles after the last arrival
    kernargs = (ctypes.c_uint64 * 1)(0)
    body = [s_load_b64(sdata=s[4:5], sbase=s[0:1], offset=0), s_waitcnt(simm16=0), v_lshlrev_b32_e32(v[1], 2, v[0]),
            ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0), s_barrier(), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0)]
    w4 = _wave_issue_gaps(TraceCase("post_smem_sync_w4", body + [s_endpgm()], local_size=128), ctypes.addressof(kernargs))
    self.assertEqual({w: g[-4:-1] for w, g in w4.items()}, {0: [16, 1, 21], 1: [21, 2, 15]})
    w8 = _wave_issue_gaps(TraceCase("post_smem_sync_w8", body + [s_endpgm()], local_size=256), ctypes.addressof(kernargs))
    self.assertEqual([w8[w][-4] for w in (0, 1, 3)], [16, 21, 24])
    self.assertEqual([w8[w][-3] for w in range(4)], [1, 2, 1, 2])
    self.assertEqual(w8[0][-2], 29)

  # gfx1100 ATT post-SMEM controls with s_getpc-based loads (att_lds_contention_smem2_20261222), identical across 3 repeats
  @staticmethod
  def _getpc_smem_gaps(name:str, head:list, tail:list, waves:int) -> dict[int, list[int]]:
    return _wave_issue_gaps(TraceCase(name, head + [s_waitcnt(simm16=0), v_lshlrev_b32_e32(v[1], 2 if "b32" in name else 3, v[0])] + tail +
                                      [s_endpgm()], local_size=32 * waves))

  def test_getpc_smem_issue(self):
    # the SALU after S_GETPC_B64 issues 5 cycles later, an SMEM reading a SALU-written base issues 7 after the latest SALU, and a second
    # load of the same line returns off the shared fill
    load = s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0)
    free = self._getpc_smem_gaps("smemfree_b32", [s_getpc_b64(s[2:3]), s_mov_b32(s[8], 0), load], [ds_store_b32(addr=v[1], data0=v[0])], 2)
    self.assertEqual(free[0][:2], [5, 7])
    space = self._getpc_smem_gaps("smemspace_b32", [s_getpc_b64(s[2:3]), load, s_mov_b32(s[8], 0), s_load_b64(sdata=s[6:7], sbase=s[2:3], offset=8)],
                                  [ds_store_b32(addr=v[1], data0=v[0])], 2)
    self.assertEqual(space[0][:3], [7, 1, 9])
    self.assertLess(space[0][3], 1010)

  def test_post_smem_store_b64_and_wide_workgroups(self):
    head = [s_getpc_b64(s[2:3]), s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0)]
    # B64 stores complete 3 cycles apart in CU order
    b64 = self._getpc_smem_gaps("smem_store_b64", head, [ds_store_b64(addr=v[1], data0=v[2:3]), s_waitcnt(simm16=0)], 8)
    self.assertEqual([b64[w][-1] for w in range(4)], [18, 26, 26, 33])
    # above 8 waves every B32 LDS op pays the 17-cycle launch penalty
    load16 = self._getpc_smem_gaps("smem_load_b32", head, [ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0)], 16)
    self.assertEqual({g[-1] for g in load16.values()}, {31})

  def test_post_smem_lds_penalty_from_dispatch_residency(self):
    # gfx1100 ATT pkl gemm (1024 one-wave workgroups, ~11 waves per CU): post-SMEM LDS ops pay the 17-cycle penalty like a 16-wave workgroup
    def store_wait(dispatch_waves:int) -> int:
      builder = RDNA3SQTTTraceBuilder(1, dispatch_waves=dispatch_waves)
      for inst in [s_load_b64(s[4:5], s[0:1], soffset=NULL), s_waitcnt(simm16=0), v_lshlrev_b32_e32(v[1], 2, v[0])]: builder.emit(0, inst, None)
      builder.emit(0, ds_store_b32(addr=v[1], data0=v[0]), None, tuple(range(0, 128, 4)))
      builder.emit(0, s_waitcnt(simm16=0), None)
      builder.finish(0)
      times = [pkt._time for pkt in decode(builder.finalize()) if isinstance(pkt, (INST, VALUINST, IMMEDIATE))]
      return times[-1] - times[-2]
    self.assertEqual((store_wait(1), store_wait(1024)), (16, 33))

  def test_post_smem_barrier_load_latency(self):
    # post-barrier loads return in 15 cycles up to 3 waves and 16 above, every third SIMD slot 2 cycles later; the barrier releases 14 cycles
    # after the SIMD's last arrival
    head = [s_getpc_b64(s[2:3]), s_load_b64(sdata=s[4:5], sbase=s[2:3], offset=0)]
    tail = [ds_store_b32(addr=v[1], data0=v[0]), s_waitcnt(simm16=0), s_barrier(), ds_load_b32(vdst=v[2], addr=v[1]), s_waitcnt(simm16=0)]
    w2 = self._getpc_smem_gaps("smem_sync_b32", head, tail, 2)
    self.assertEqual(w2[0][-2:], [14, 15])
    w8 = self._getpc_smem_gaps("smem_sync_b32", head, tail, 8)
    self.assertEqual([w8[w][-1] for w in range(4)], [16, 16, 16, 18])

@unittest.skipUnless(getenv("SQTT_CYCLE_HW", 0), "set SQTT_CYCLE_HW=1 to run hardware SQTT cycle comparisons")
class TestSQTTHardwareCycle(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    # SQTT registers are device-global, so these tests must not race another SQTT capture.
    if os.environ.get("PYTEST_XDIST_WORKER") is not None: raise unittest.SkipTest("hardware SQTT cycle tests must run without xdist")
    from tinygrad import Device
    if Device.DEFAULT != "AMD": raise unittest.SkipTest("hardware SQTT cycle tests require DEV=AMD")
    if not Device["AMD"].sqtt_enabled: raise unittest.SkipTest("hardware SQTT cycle tests require VIZ=2 or SQTT=1")

  def test_hardware_trace_order(self):
    cases = [(name, case, expected) for name, (case, expected) in CASES.items()] + \
            [(name, case, _run_mock_trace(case)) for name, (case, _) in COMPOSITION_CASES.items()] + \
            [(name, case, _run_mock_trace(case)) for name, (case, _) in EXEC_COMPOSITION_CASES.items()] + \
            [(name, case, _run_mock_trace(case)) for name, case in MULTIWAVE_CASES.items()]
    for name, case, expected in cases:
      with self.subTest(name=name):
        want = _instruction_events(expected)
        got = _instruction_events(_run_hardware_trace(case, min_instructions=len(want)))
        if (msg:=_first_mismatch(got, want, check_time=False, case=case)) is not None: self.fail(msg)

  def test_hardware_trace_lifecycle(self):
    case = CASES["salu_chain"][0]
    got = _run_hardware_trace(case, require_instructions=False)
    self.assertIn("WAVESTART", [e.kind for e in got])
    self.assertIn("WAVEEND", [e.kind for e in got])

  def test_hardware_trace_cycles(self):
    if not getenv("SQTT_CYCLE_STRICT", 0): self.skipTest("set SQTT_CYCLE_STRICT=1 to require exact cycle timestamps")
    cases = [(name, case) for name, (case, _) in CASES.items()] + [(name, case) for name, (case, _) in COMPOSITION_CASES.items()]
    for name, case in cases:
      if case.local_size > 32: continue
      with self.subTest(name=name):
        want = _timed_events(_run_mock_trace(case))
        got = _timed_events(_run_hardware_trace(case, min_instructions=len(_instruction_events(want))))
        if case.normalize_exec_start: got, want = _normalize_exec_start(got), _normalize_exec_start(want)
        if (msg:=_first_mismatch(got, want, check_time=True, case=case)) is not None: self.fail(msg)

  def test_hardware_arithmetic_corpus(self):
    if (count:=getenv("SQTT_CYCLE_CORPUS_COUNT", 0)) <= 0: self.skipTest("set SQTT_CYCLE_CORPUS_COUNT to run the arithmetic corpus")
    start, mismatches = getenv("SQTT_CYCLE_CORPUS_START", 0), []
    for seed in range(start, start + count):
      case = _arithmetic_corpus_case(seed)
      want = _timed_events(_run_mock_trace(case))
      got = _timed_events(_run_hardware_trace(case, min_instructions=len(_instruction_events(want))))
      if (msg:=_first_mismatch(got, want, check_time=True, case=case)) is not None: mismatches.append(msg)
    if mismatches: self.fail(f"{len(mismatches)}/{count} arithmetic traces mismatched\n{mismatches[0]}")

  def test_hardware_initialized_salu_corpus(self):
    if (count:=getenv("SQTT_CYCLE_SALU_CORPUS_COUNT", 0)) <= 0:
      self.skipTest("set SQTT_CYCLE_SALU_CORPUS_COUNT to run the initialized SALU corpus")
    start, mismatches = getenv("SQTT_CYCLE_SALU_CORPUS_START", 20000), []
    for seed in range(start, start + count):
      case = _initialized_salu_corpus_case(seed)
      want = [e for e in _timed_events(_run_mock_trace(case)) if e.kind == "ALUEXEC"]
      got = [e for e in _timed_events(_run_hardware_trace(case, min_instructions=len(case.instructions)-1)) if e.kind == "ALUEXEC"]
      if (msg:=_first_mismatch(got, want, check_time=True, case=case)) is not None: mismatches.append(f"seed {seed}\n{msg}")
    if mismatches: self.fail(f"{len(mismatches)}/{count} initialized SALU traces mismatched\n{mismatches[0]}")

  def test_hardware_initialized_mixed_corpus(self):
    if (count:=getenv("SQTT_CYCLE_MIXED_CORPUS_COUNT", 0)) <= 0:
      self.skipTest("set SQTT_CYCLE_MIXED_CORPUS_COUNT to run the initialized mixed corpus")
    start, mismatches = getenv("SQTT_CYCLE_MIXED_CORPUS_START", 30000), []
    for seed in range(start, start + count):
      case = _initialized_mixed_corpus_case(seed)
      want = [e for e in _timed_events(_run_mock_trace(case)) if e.kind == "ALUEXEC"]
      got = [e for e in _timed_events(_run_hardware_trace(case, min_instructions=len(case.instructions)-1)) if e.kind == "ALUEXEC"]
      if (msg:=_first_mismatch(got, want, check_time=True, case=case)) is not None: mismatches.append(f"seed {seed}\n{msg}")
    if mismatches: self.fail(f"{len(mismatches)}/{count} initialized mixed traces mismatched\n{mismatches[0]}")

  def test_hardware_exec_composition_cycles(self):
    if not getenv("SQTT_CYCLE_STRICT", 0): self.skipTest("set SQTT_CYCLE_STRICT=1 to require exact cycle timestamps")
    for name, (case, expected) in EXEC_COMPOSITION_CASES.items():
      with self.subTest(name=name):
        got = _timed_events(_run_hardware_trace(case, min_instructions=len(_instruction_events(_run_mock_trace(case)))))
        self.assertListEqual([e.time for e in got if e.kind in {"ALUEXEC", "VMEMEXEC"}], expected)

  def test_hardware_multi_wave_execution(self):
    if not getenv("SQTT_CYCLE_STRICT", 0): self.skipTest("set SQTT_CYCLE_STRICT=1 to require exact cycle timestamps")
    for name, expected in MULTIWAVE_EXEC_TIMES.items():
      with self.subTest(name=name):
        case = MULTIWAVE_CASES[name]
        trace = _run_hardware_trace(case, min_instructions=len(_instruction_events(_run_mock_trace(case))))
        base = _instruction_events(trace)[0].time
        exec_events = [event for event in trace if event.kind in {"ALUEXEC", "VMEMEXEC"}]
        if name == "multi_wave_lds":
          self.assertEqual(len(exec_events), len(expected))
          self.assertEqual(sorted(event.op for event in exec_events), ["LDS"] * 8 + ["LDS_ALT"] * 4)
        else: self.assertEqual([event.time - base for event in exec_events], expected)

if __name__ == "__main__":
  unittest.main()
