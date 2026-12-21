import ctypes, csv, json, os, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[5]))

from tinygrad.helpers import Context
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces

SUMMARY = pathlib.Path(__file__).parent / "att-multiwave-lds-address-patterns-20261217" / "summary.csv"
OUT = pathlib.Path(__file__).parent / "current_model_comparison.csv"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rdna3_lds_addr_common import build_case

os.environ.setdefault("SQTT_SIMD_SEL", "0")
os.environ.setdefault("SQTT_SA_SEL", "0")
os.environ.setdefault("SQTT_WGP_SEL", "0")

current = {}
for width in (32, 64, 96, 128):
  for pattern in ("broadcast", "contiguous", "bank_stride"):
    for local_size in (32, 96):
      case = build_case(width, pattern, local_size)
      code = b"".join(inst.to_bytes() for inst in case.instructions)
      buf = (ctypes.c_char * len(code))(*code)
      sqtt_traces.clear()
      with Context(PROFILE=1):
        run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
      if len(sqtt_traces) != 1: raise RuntimeError(f"{case.name}: expected one mock trace, found {len(sqtt_traces)}")
      events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
      for slot in sorted({event.wave for event in events if event.wave is not None}):
        wave_events = [event for event in events if event.wave == slot]
        current[(width, pattern, local_size, slot)] = [event.time - wave_events[0].time for event in wave_events]

      pc = 0
      store_pc = wait_pc = None
      for inst in case.instructions:
        op_name = getattr(getattr(inst, "op", None), "name", "")
        if op_name.startswith("DS_STORE_B") and op_name in {f"DS_STORE_B{x}" for x in (32, 64, 96, 128)}:
          store_pc, wait_pc = pc, pc + inst.size()
          break
        pc += inst.size()
      if store_pc is None: raise RuntimeError(f"{case.name}: direct store PC not found")
      for slot in sorted({event.wave for event in events if event.wave is not None}):
        store_event = next(event for event in events if event.wave == slot and event.pc == store_pc)
        wait_event = next(event for event in events if event.wave == slot and event.pc == wait_pc)
        current[(width, pattern, local_size, slot, "gap")] = wait_event.time - store_event.time

hardware = list(csv.DictReader(SUMMARY.open()))
with OUT.open("w", newline="") as fp:
  writer = csv.writer(fp)
  writer.writerow(["width", "pattern", "local_size", "repeat", "slot", "wave_id", "current_model_per_wave_cycles",
                   "att_per_wave_cycles", "full_vector_match", "current_model_store_to_wait", "att_store_to_wait", "gap_match"])
  for row in hardware:
    key = (int(row["width"]), row["pattern"], int(row["local_size"]), int(row["slot"]))
    model, att = current[key], json.loads(row["att_per_wave_cycles"])
    model_gap = current[key + ("gap",)]
    att_gap = att[-1] - att[-2]
    case_dir = SUMMARY.parent / pathlib.Path(row["output"]).name
    raw_files = list(case_dir.glob(f"ui_output*/se*_sm0_sl{key[3]}_wv*.json"))
    if len(raw_files) != 1: raise RuntimeError(f"{case_dir}: expected one raw JSON for slot {key[3]}, found {len(raw_files)}")
    wave_id = json.loads(raw_files[0].read_text())["wave"]["id"]
    writer.writerow([*key[:3], row["repeat"], key[3], wave_id, json.dumps(model), json.dumps(att), model == att,
                     model_gap, att_gap, model_gap == att_gap])

