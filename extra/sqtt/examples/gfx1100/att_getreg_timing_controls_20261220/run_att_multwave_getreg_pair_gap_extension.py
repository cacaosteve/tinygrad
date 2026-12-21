import csv, ctypes, json, os, pathlib, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34'); V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
os.environ.update({'PYTHONPATH': f'/home/admin441766/.cache/uv/archive-v0/8EvBCLXQhSvjHC1w:{P}:{V / "lib/python3.12/site-packages"}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
  'LD_LIBRARY_PATH': f'{P / "profiler-venv/rocprofiler-compat"}:{L}:{L / "rocprofiler-sdk"}',
  'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'), 'CACHELEVEL': '0', 'PARALLEL': '0',
  'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'})
sys.path.insert(0, str(P))
from rdna3_multwave_getreg_field_controls_common import build_pair_gap_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def check_host():
  found = []
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try:
      vendor = (d / 'device/vendor').read_text().strip().lower()
      device = (d / 'device/device').read_text().strip().lower()
      profile = (d / 'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor == '0x1002' and device == '0x744c': found.append((d.name, profile))
  if len(found) != 1 or found[0][1] != 'auto': raise RuntimeError(f'expected RX 7900 XTX and profile auto; found={found}')
  print(f'GPU={found[0][0]} 1002:744c profile=auto', flush=True)

def model(case):
  code = b''.join(inst.to_bytes() for inst in case.instructions); buf = (ctypes.c_char * len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, 96, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  return {slot: [e.time for e in events if e.wave == slot] for slot in (0, 1)}

check_host(); out = P / f'att-multwave-getreg-pair-gap-extension-{time.time_ns()}'; out.mkdir()
with (out / 'summary.csv').open('w', newline='') as fp:
  writer = csv.writer(fp); writer.writerow(['gap_kind', 'gap_count', 'repeat', 'simd', 'slot', 'wave_id',
    'model_per_wave', 'att_per_wave', 'per_wave_match', 'first_per_wave_mismatch', 'model_global', 'att_global',
    'global_match', 'first_global_mismatch', 'raw_instruction_timestamps', 'absolute_issue_timestamps', 'raw_att_files',
    'att_wave_file', 'wave_timeline'])
  rows = []
  for kind in ('nop', 'move', 'dependent', 'valu'):
    for count in (3, 5):
      case = build_pair_gap_case(kind, count); expected = model(case); model_base = min(v[0] for v in expected.values())
      for repeat in (1, 2, 3):
        capture = out / f'{case.name}-repeat{repeat}'; capture.mkdir()
        cmd = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L), '--att-target-cu', '0',
          '--att-shader-engine-mask', '0x3f', '--att-simd-select', '0', '--att-buffer-size', '16777216', '--att-gpu-index', '0',
          '--kernel-include-regex', f'sqtt_{case.name}', '-d', str(capture), '--', str(V / 'bin/python'),
          str(P / 'rdna3_multwave_getreg_pair_gap_harness.py'), kind, str(count)]
        run = subprocess.run(cmd, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        (capture / 'rocprof.stdout.log').write_text(run.stdout)
        files = sorted(capture.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        if run.returncode or len(files) != 2: raise RuntimeError(f'{case.name} failed rc={run.returncode}, waves={len(files)}: {run.stdout}')
        raw = sorted(str(path.relative_to(P)) for path in capture.rglob('*.att'))
        captures = {}
        for file in files:
          wave = json.loads(file.read_text())['wave']; absolute = [int(x[0]) + int(x[2]) for x in wave['instructions']]
          captures[int(wave['slot'])] = (wave, absolute, file)
        att_base = min(times[0] for _, times, _ in captures.values())
        for slot, (wave, absolute, file) in sorted(captures.items()):
          model_absolute = expected[slot]; model_relative = [t - model_absolute[0] for t in model_absolute]
          att_relative = [t - absolute[0] for t in absolute]
          if len(att_relative) == len(model_relative) + 1: att_relative = att_relative[:-1]
          if len(att_relative) != len(model_relative): raise RuntimeError(f'{case.name} slot {slot}: model/ATT counts differ')
          model_global = [t - model_base for t in model_absolute]; att_global = [t - att_base for t in absolute]
          if len(att_global) == len(model_global) + 1: att_global = att_global[:-1]
          if len(att_global) != len(model_global): raise RuntimeError(f'{case.name} slot {slot}: global model/ATT counts differ')
          first = next((i for i, (m, a) in enumerate(zip(model_relative, att_relative)) if m != a), '')
          first_global = next((i for i, (m, a) in enumerate(zip(model_global, att_global)) if m != a), '')
          writer.writerow([kind, count, repeat, int(wave['simd']), slot, int(wave['id']), json.dumps(model_relative),
            json.dumps(att_relative), model_relative == att_relative, first, json.dumps(model_global), json.dumps(att_global),
            model_global == att_global, first_global, json.dumps([int(x[0]) for x in wave['instructions']]), json.dumps(absolute),
            json.dumps(raw), str(file.relative_to(P)), json.dumps(wave['timeline'])]); fp.flush()
          rows.append((kind, count, repeat, slot, att_relative, att_global, model_relative == att_relative, model_global == att_global))
          print(kind, count, 'repeat', repeat, 'slot', slot, 'per-wave', model_relative == att_relative,
                'shared-origin', model_global == att_global, flush=True)
  groups = {}
  for kind, count, repeat, slot, rel, glob, _, _ in rows: groups.setdefault((kind, count, slot), []).append((tuple(rel), tuple(glob)))
  stable = sum(len(set(v)) == 1 for v in groups.values())
  per_wave = sum(r[6] for r in rows); shared = sum(r[7] for r in rows)
  print(f'per-wave matches={per_wave}/{len(rows)}; shared-origin matches={shared}/{len(rows)}; repeat-stable groups={stable}/{len(groups)}', flush=True)
check_host(); print(f'OUTPUT={out}', flush=True)
