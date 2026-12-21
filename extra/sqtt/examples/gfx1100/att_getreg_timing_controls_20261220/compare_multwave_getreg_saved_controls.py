import csv, ctypes, json, pathlib, sys
from rdna3_multwave_getreg_field_controls_common import build_wave_pad_case, build_wave_pad_tail_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

summary_path = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(summary_path.open()))
groups = {}
for row in rows: groups.setdefault((row['target_wave_id'], row['pad_kind'], row['pad_count'], row.get('tail_nops', '0'), row['repeat']), []).append(row)
output_path = summary_path.parent / 'current_local_model_comparison.csv'
out = []
for (target, kind, count, tail, repeat), pair in sorted(groups.items()):
  case = build_wave_pad_tail_case(int(target), kind, int(count), int(tail)) if 'tail_nops' in rows[0] else build_wave_pad_case(int(target), kind, int(count))
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, 96, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  model = {slot: [e.time for e in events if e.wave == slot] for slot in (0, 1)}
  actual = {int(row['slot']): json.loads(row['absolute_issue_timestamps']) for row in pair}
  model_base, actual_base = min(v[0] for v in model.values()), min(v[0] for v in actual.values())
  for row in pair:
    slot = int(row['slot'])
    model_relative = [t - model[slot][0] for t in model[slot]]
    actual_relative = json.loads(row['att_vector'])
    if len(actual_relative) == len(model_relative) + 1: actual_relative = actual_relative[:-1]
    model_global = [t - model_base for t in model[slot]]
    actual_global = [t - actual_base for t in actual[slot]]
    if len(actual_global) == len(model_global) + 1: actual_global = actual_global[:-1]
    if len(actual_relative) != len(model_relative) or len(actual_global) != len(model_global):
      raise RuntimeError(f'{target}/{kind}{count}/repeat{repeat}/slot{slot}: model/ATT vector lengths differ')
    relative_mismatch = next((i for i, (m, a) in enumerate(zip(model_relative, actual_relative)) if m != a), '')
    global_mismatch = next((i for i, (m, a) in enumerate(zip(model_global, actual_global)) if m != a), '')
    out.append({
      'target_wave_id': target, 'pad_kind': kind, 'pad_count': count, 'tail_nops': tail, 'repeat': repeat,
      'simd': row['simd'], 'slot': slot, 'wave_id': row['wave_id'],
      'model_per_wave': json.dumps(model_relative), 'att_per_wave': json.dumps(actual_relative),
      'per_wave_match': relative_mismatch == '', 'first_per_wave_mismatch': relative_mismatch,
      'model_global': json.dumps(model_global), 'att_global': json.dumps(actual_global),
      'global_match': global_mismatch == '', 'first_global_mismatch': global_mismatch,
      'absolute_issue_timestamps': row['absolute_issue_timestamps'],
      'raw_instruction_timestamps': row['raw_instruction_timestamps'],
      'raw_att_files': row['raw_att_files'], 'att_wave_file': row['att_wave_file'],
    })
with output_path.open('w', newline='') as f:
  writer = csv.DictWriter(f, fieldnames=out[0].keys()); writer.writeheader(); writer.writerows(out)
print(f'current model rows: {len(out)}; per-wave: {sum(r["per_wave_match"] for r in out)}/{len(out)}; global: {sum(r["global_match"] for r in out)}/{len(out)}')
print(f'output={output_path}')
