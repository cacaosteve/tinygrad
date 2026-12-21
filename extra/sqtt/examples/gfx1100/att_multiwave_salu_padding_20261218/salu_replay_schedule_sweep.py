import csv
from pathlib import Path
from test.amd.test_sqtt_cycle import s, s_add_u32, s_endpgm, s_mov_b32, s_nop, normalize_mock_trace, _timed_events
from test.mockgpu.amd.sqtt_enc import RDNA3SQTTTraceBuilder

def make_instructions(padded):
  out = [s_mov_b32(s[0], 1)]
  for i in range(6):
    out.append(s_add_u32(s[0], s[0], 1))
    if padded and i < 5: out.append(s_nop(simm16=0))
  out.append(s_endpgm())
  return out

def replay(instructions, quantum):
  builder = RDNA3SQTTTraceBuilder(workgroup_waves=5)
  for begin in range(0, len(instructions), quantum):
    for wave in range(5):
      for inst in instructions[begin:begin+quantum]: builder.emit(wave, inst, None)
  for wave in range(5): builder.finish(wave)
  events = _timed_events(normalize_mock_trace(builder.finalize(), instructions))
  by_wave = {}
  for event in events:
    if event.wave is not None and event.kind in {'INST', 'VALUINST', 'IMMEDIATE'}:
      by_wave.setdefault(event.wave, []).append(event.time)
  base = min(ts[0] for ts in by_wave.values())
  return ({w:[t-base for t in ts] for w,ts in by_wave.items()},
          {w:[t-ts[0] for t in ts] for w,ts in by_wave.items()})

summary = Path('att-multiwave-salu-padding-20261218/summary.csv')
raw = list(csv.DictReader(summary.open()))
for q in range(1, 14):
  abs_score = rel_score = compared = 0
  for padded in (False, True):
    case = 'salu6_dep_nop0' if padded else 'salu6_dep_raw'
    want_abs, want_rel = replay(make_instructions(padded), q)
    for row in raw:
      if row['case'] != case: continue
      slot = int(row['wave_slot'])
      att_abs, att_rel = eval(row['att_absolute_cycles']), eval(row['att_per_wave_cycles'])
      abs_score += want_abs.get(slot) == att_abs
      rel_score += want_rel.get(slot) == att_rel
      compared += 1
  print(f'quantum={q:2} absolute={abs_score}/{compared} per_wave={rel_score}/{compared}')
