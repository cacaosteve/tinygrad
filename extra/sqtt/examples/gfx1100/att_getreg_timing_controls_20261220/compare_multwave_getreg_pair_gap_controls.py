import csv, ctypes, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from extra.sqtt.examples.gfx1100.att_getreg_timing_controls_20261220.rdna3_multwave_getreg_field_controls_common import build_pair_gap_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

CAPTURES = pathlib.Path(__file__).parent / 'hardware-captures-dependent-salu-20261220' / \
  'att-multwave-getreg-pair-gap-controls-20261220-1797748699957662347'
SUMMARY = CAPTURES / 'summary.csv'
OUT = CAPTURES / 'current_local_model_comparison.csv'
hardware = list(csv.DictReader(SUMMARY.open()))
cases = {(row['gap_kind'], int(row['gap_count'])) for row in hardware}
model = {}
for kind, count in sorted(cases):
  case = build_pair_gap_case(kind, count)
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1):
    run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, 96, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  for slot in (0, 1):
    wave = [event for event in events if event.wave == slot]
    model[(kind, count, slot)] = [event.time - wave[0].time for event in wave]

out = []
for row in hardware:
  key = (row['gap_kind'], int(row['gap_count']), int(row['slot']))
  current, actual = model[key], json.loads(row['att_vector'])
  if len(actual) == len(current) + 1: actual = actual[:-1]
  if len(current) != len(actual): raise RuntimeError(f'{key}: model/ATT event counts {len(current)}/{len(actual)}')
  first = next((i for i, (m, a) in enumerate(zip(current, actual)) if m != a), '')
  out.append({
    **{k: row[k] for k in ('gap_kind', 'gap_count', 'repeat', 'simd', 'slot', 'wave_id')},
    'current_local_model_vector': json.dumps(current), 'att_vector': json.dumps(actual),
    'full_vector_match': current == actual, 'first_mismatch_index': first,
    'raw_instruction_timestamps': row['raw_instruction_timestamps'],
    'absolute_issue_timestamps': row['absolute_issue_timestamps'],
    'raw_att_files': row['raw_att_files'], 'att_wave_file': row['att_wave_file'],
  })

with OUT.open('w', newline='') as fp:
  writer = csv.DictWriter(fp, fieldnames=out[0].keys()); writer.writeheader(); writer.writerows(out)
matches = sum(row['full_vector_match'] for row in out)
print(f'full vectors {matches}/{len(out)}; comparison: {OUT}')
