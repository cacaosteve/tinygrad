import csv, ctypes, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from rdna3_multwave_getreg_field_controls_common import build_wave_pad_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

CAPTURE = pathlib.Path(__file__).parent / "hardware-captures-dependent-salu-20261220" / \
  "att-multwave-getreg-branch-delay-controls-20261220-1797751981693494461"
SUMMARY = CAPTURE / "summary.csv"
OUTPUT = CAPTURE / "current_local_model_comparison.csv"

def model_vectors(target_wave_id: int, pad_kind: str, pad_count: int) -> dict[int, list[int]]:
  case = build_wave_pad_case(target_wave_id, pad_kind, pad_count)
  code = b"".join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1):
    run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  vectors = {}
  for slot in (0, 1):
    wave = [event for event in events if event.wave == slot]
    vectors[slot] = [event.time - wave[0].time for event in wave]
  return vectors

rows = list(csv.DictReader(SUMMARY.open()))
models = {}
for row in rows:
  key = (int(row["target_wave_id"]), row["pad_kind"], int(row["pad_count"]))
  if key not in models: models[key] = model_vectors(*key)

out = []
for row in rows:
  key = (int(row["target_wave_id"]), row["pad_kind"], int(row["pad_count"]))
  slot = int(row["slot"])
  model = models[key][slot]
  att = json.loads(row["att_vector"])
  first = next((i for i, (m, a) in enumerate(zip(model, att)) if m != a), "")
  out.append({
    "target_wave_id": row["target_wave_id"], "pad_kind": row["pad_kind"], "pad_count": row["pad_count"],
    "repeat": row["repeat"], "simd": row["simd"], "slot": row["slot"], "wave_id": row["wave_id"],
    "current_local_model_vector": json.dumps(model), "att_vector": json.dumps(att),
    "full_vector_match": model == att, "first_mismatch_index": first,
    "raw_instruction_timestamps": row["raw_instruction_timestamps"],
    "absolute_issue_timestamps": row["absolute_issue_timestamps"],
    "raw_att_files": row["raw_att_files"], "att_wave_file": row["att_wave_file"],
  })

with OUTPUT.open("w", newline="") as fp:
  writer = csv.DictWriter(fp, fieldnames=out[0].keys())
  writer.writeheader()
  writer.writerows(out)

matches = sum(row["full_vector_match"] for row in out)
print(f"current model full vectors {matches}/{len(out)}; comparison: {OUTPUT}")
