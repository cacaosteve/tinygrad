import csv, ctypes, json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from tinygrad.helpers import Context
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from rdna3_getreg_controls_common import build_case

CAPTURES = pathlib.Path(__file__).parent / "hardware-captures-dependent-salu-20261220"
SUMMARIES = [CAPTURES / "summary.csv", *CAPTURES.glob("att-getreg-timing-controls-*/summary.csv")]
OUT = CAPTURES / "current_local_model_comparison.csv"
os.environ.update(SQTT_SIMD_SEL="0", SQTT_SA_SEL="0", SQTT_WGP_SEL="0")

hardware = [row for path in SUMMARIES for row in csv.DictReader(path.open())]
model = {}
for mode in sorted({row["mode"] for row in hardware}):
  case = build_case(mode)
  code = b"".join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1):
    run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  traces = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  wave = [event for event in traces if event.wave == 0]
  model[mode] = [event.time - wave[0].time for event in wave]

with OUT.open("w", newline="") as fp:
  writer = csv.writer(fp)
  writer.writerow(["mode", "repeat", "simd", "slot", "wave_id", "current_local_model_vector", "att_vector", "full_vector_match",
                   "raw_instruction_timestamps", "absolute_issue_timestamps", "local_raw_att_files", "att_wave_file"])
  for row in hardware:
    att = json.loads(row["att_vector"])
    raw_files = [str(CAPTURES.joinpath(*pathlib.PurePosixPath(filename).parts[1:]))
                 for filename in json.loads(row["raw_att_files"])]
    writer.writerow([row["mode"], row["repeat"], row["simd"], row["slot"], row["wave_id"], json.dumps(model[row["mode"]]),
                     json.dumps(att), model[row["mode"]] == att, row["raw_instruction_timestamps"], row["absolute_issue_timestamps"],
                     json.dumps(raw_files), row["att_wave_file"]])

matches = [row for row in hardware if model[row["mode"]] == json.loads(row["att_vector"])]
print(f"{len(matches)}/{len(hardware)} full vectors match; {len({row['mode'] for row in matches})}/{len(model)} modes match")
print(f"comparison: {OUT}")
