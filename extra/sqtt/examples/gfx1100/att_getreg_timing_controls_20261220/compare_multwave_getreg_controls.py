import csv, ctypes, json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from tinygrad.helpers import Context
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from rdna3_multwave_getreg_controls_common import build_case

CAPTURES = pathlib.Path(__file__).parent / "hardware-captures-dependent-salu-20261220" / \
  "att-multwave-getreg-controls-20261220-1797747270171755608"
SUMMARY = CAPTURES / "summary.csv"
OUT = CAPTURES / "current_local_model_comparison.csv"
os.environ.update(SQTT_SIMD_SEL="0", SQTT_SA_SEL="0", SQTT_WGP_SEL="0")
hardware = list(csv.DictReader(SUMMARY.open()))
model = {}
for kind in ("chain", "move"):
  for salu_count in range(5):
    for valu_count in (0, 4):
      case = build_case(valu_count, salu_count, kind)
      code = b"".join(inst.to_bytes() for inst in case.instructions)
      buf = (ctypes.c_char * len(code))(*code)
      sqtt_traces.clear()
      with Context(PROFILE=1):
        run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
      events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
      for slot in (0, 1):
        wave = [event for event in events if event.wave == slot]
        model[(kind, salu_count, valu_count, slot)] = [event.time - wave[0].time for event in wave]

with OUT.open("w", newline="") as fp:
  writer = csv.writer(fp)
  writer.writerow(["salu_kind", "salu_count", "valu_count", "repeat", "simd", "slot", "wave_id", "current_local_model_vector",
                   "att_vector", "full_vector_match", "first_mismatch_index", "raw_instruction_timestamps",
                   "absolute_issue_timestamps", "local_raw_att_files", "att_wave_file"])
  for row in hardware:
    key = (row["salu_kind"], int(row["salu_count"]), int(row["valu_count"]), int(row["slot"]))
    current, att = model[key], json.loads(row["att_vector"])
    first = next((i for i, (m, a) in enumerate(zip(current, att)) if m != a), None)
    raw = [str(CAPTURES.joinpath(*pathlib.PurePosixPath(x).parts[1:])) for x in json.loads(row["raw_att_files"])]
    writer.writerow([row["salu_kind"], row["salu_count"], row["valu_count"], row["repeat"], row["simd"], row["slot"], row["wave_id"],
                     json.dumps(current), json.dumps(att), current == att, first, row["raw_instruction_timestamps"],
                     row["absolute_issue_timestamps"], json.dumps(raw), row["att_wave_file"]])

matches = sum(model[(r["salu_kind"], int(r["salu_count"]), int(r["valu_count"]), int(r["slot"]))] == json.loads(r["att_vector"])
              for r in hardware)
print(f"full vectors {matches}/{len(hardware)}; comparison: {OUT}")
