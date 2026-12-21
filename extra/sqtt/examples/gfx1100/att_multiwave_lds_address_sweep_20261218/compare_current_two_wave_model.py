import csv, ctypes, json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from tinygrad.helpers import Context
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from rdna3_lds_wave_patterns_common import build_case

CAPTURES = pathlib.Path(__file__).parent / "hardware-captures-20261219-model-confirmed"
SUMMARY = CAPTURES / "summary.csv"
OUT = CAPTURES / "current_local_model_comparison.csv"
os.environ.update(SQTT_SIMD_SEL="0", SQTT_SA_SEL="0", SQTT_WGP_SEL="0")
hardware = list(csv.DictReader(SUMMARY.open()))
model = {}
for width in (32, 64, 96, 128):
  words = (width + 31) // 32
  safe = (1 << (words - 1).bit_length()) * 4
  for label, wave0_stride, wave1_stride in (("safe_conflict", safe, 128), ("conflict_safe", 128, safe),
                                            ("safe_safe", safe, safe), ("conflict_conflict", 128, 128)):
    case = build_case(width, wave0_stride, wave1_stride, label)
    code = b"".join(inst.to_bytes() for inst in case.instructions)
    buf = (ctypes.c_char * len(code))(*code)
    sqtt_traces.clear()
    with Context(PROFILE=1):
      run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
    events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
    for slot in (0, 1):
      wave = [event for event in events if event.wave == slot]
      model[(width, label, slot)] = [event.time - wave[0].time for event in wave]

with OUT.open("w", newline="") as fp:
  writer = csv.writer(fp)
  writer.writerow(["width", "order", "repeat", "simd", "slot", "wave_id", "current_local_model_vector", "att_vector",
                   "full_vector_match", "first_mismatch_index", "model_store_to_wait", "att_store_to_wait", "gap_match",
                   "att_raw_instruction_timestamps", "att_absolute_issue_timestamps", "raw_att_files", "att_wave_file"])
  for row in hardware:
    key = (int(row["width"]), row["order"], int(row["slot"]))
    current, att = model[key], json.loads(row["att_per_wave"])
    first = next((i for i, (m, a) in enumerate(zip(current, att)) if m != a), None)
    writer.writerow([row["width"], row["order"], row["repeat"], row["simd"], row["slot"], row["wave_id"], json.dumps(current),
                     json.dumps(att), current == att, first, current[-1] - current[-2], row["att_store_to_wait"],
                     current[-1] - current[-2] == int(row["att_store_to_wait"]), row["att_raw_instruction_timestamps"],
                     row["att_absolute_issue_timestamps"], row["raw_att_files"], row["att_wave_file"]])

matches = sum(model[(int(row["width"]), row["order"], int(row["slot"]))] == json.loads(row["att_per_wave"]) for row in hardware)
gaps = sum(model[(int(row["width"]), row["order"], int(row["slot"]))][-1] -
           model[(int(row["width"]), row["order"], int(row["slot"]))][-2] == int(row["att_store_to_wait"]) for row in hardware)
print(f"full vectors {matches}/{len(hardware)}; store-to-wait gaps {gaps}/{len(hardware)}")
print(f"comparison: {OUT}")
