import csv, json, os, pathlib, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34'); V = P / 'profiler-venv'; L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
os.environ.update({'PYTHONPATH': f'/home/admin441766/.cache/uv/archive-v0/8EvBCLXQhSvjHC1w:{P}:{V / "lib/python3.12/site-packages"}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
 'LD_LIBRARY_PATH': f'{P / "profiler-venv/rocprofiler-compat"}:{L}:{L / "rocprofiler-sdk"}', 'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'),
 'CACHELEVEL': '0', 'PARALLEL': '0', 'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'})
sys.path.insert(0, str(P))
from rdna3_multwave_wave0_scalar_phase_common import build_multwave_wave0_scalar_phase_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def check_host():
  found = []
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: vendor = (d / 'device/vendor').read_text().strip().lower(); device = (d / 'device/device').read_text().strip().lower(); profile = (d / 'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor == '0x1002' and device == '0x744c': found.append((d.name, profile))
  if len(found) != 1 or found[0][1] != 'auto': raise RuntimeError(f'expected RX 7900 XTX and profile auto; found={found}')
  print(f'GPU={found[0][0]} 1002:744c profile=auto', flush=True)

def model(case):
  import ctypes
  code = b''.join(x.to_bytes() for x in case.instructions); buf = (ctypes.c_char * len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, 96, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  events = _instruction_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions)); out = {}
  for slot in sorted({e.wave for e in events if e.wave is not None}):
    wave = [e for e in events if e.wave == slot]; out[slot] = [e.time for e in wave]
  return out

check_host(); out = P / f'att-multwave-wave0-scalar-phase-{time.time_ns()}'; out.mkdir()
with (out / 'summary.csv').open('w', newline='') as fp:
  writer = csv.writer(fp); writer.writerow(['prefix_nops', 'active_salu_count', 'work_count', 'repeat', 'simd', 'slot', 'wave_id',
    'model_vector', 'att_vector', 'full_vector_match', 'first_mismatch_index', 'model_global_vector', 'att_global_vector',
    'global_vector_match', 'first_global_mismatch_index', 'raw_instruction_timestamps', 'absolute_issue_timestamps',
    'raw_att_files', 'att_wave_file', 'wave_timeline'])
  rows = []
  for prefix_nops in range(9):
    case = build_multwave_wave0_scalar_phase_case(prefix_nops); expected = model(case)
    model_base = min(times[0] for times in expected.values())
    for repeat in (1, 2, 3):
      capture = out / f'{case.name}-repeat{repeat}'; capture.mkdir()
      cmd = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L), '--att-target-cu', '0',
        '--att-shader-engine-mask', '0x3f', '--att-simd-select', '0', '--att-buffer-size', '16777216', '--att-gpu-index', '0',
        '--kernel-include-regex', f'sqtt_{case.name}', '-d', str(capture), '--', str(V / 'bin/python'),
        str(P / 'rdna3_multwave_wave0_scalar_phase_harness.py'), str(prefix_nops)]
      run = subprocess.run(cmd, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
      (capture / 'rocprof.stdout.log').write_text(run.stdout)
      files = sorted(capture.glob('ui_output*/se*_sm0_sl*_wv*.json'))
      if run.returncode or len(files) != 2: raise RuntimeError(f'{case.name} failed rc={run.returncode}, waves={len(files)}: {run.stdout}')
      raw = sorted(str(x.relative_to(P)) for x in capture.rglob('*.att'))
      captures = {}
      for file in files:
        w = json.loads(file.read_text())['wave']; ts = [int(x[0]) + int(x[2]) for x in w['instructions']]
        slot = int(w['slot']); captures[slot] = (w, ts, file)
      att_base = min(ts[0] for _, ts, _ in captures.values())
      for slot, (w, ts, file) in sorted(captures.items()):
        att = [x - ts[0] for x in ts]; want_abs = expected[slot]; want = [x - want_abs[0] for x in want_abs]
        model_global = [x - model_base for x in want_abs]; att_global = [x - att_base for x in ts]
        if len(att) == len(want) + 1: att = att[:-1]
        if len(att) != len(want): raise RuntimeError(f'{case.name} slot {slot}: model/ATT events {len(want)}/{len(att)}')
        first = next((i for i, (a, b) in enumerate(zip(want, att)) if a != b), '')
        if len(att_global) == len(model_global) + 1: att_global = att_global[:-1]
        if len(att_global) != len(model_global): raise RuntimeError(f'{case.name} slot {slot}: global model/ATT events {len(model_global)}/{len(att_global)}')
        first_global = next((i for i, (a, b) in enumerate(zip(model_global, att_global)) if a != b), '')
        row = [prefix_nops, 8, 16, repeat, int(w['simd']), slot, int(w['id']), json.dumps(want), json.dumps(att), want == att,
          first, json.dumps(model_global), json.dumps(att_global), model_global == att_global, first_global,
          json.dumps([int(x[0]) for x in w['instructions']]), json.dumps(ts), json.dumps(raw), str(file.relative_to(P)), json.dumps(w['timeline'])]
        writer.writerow(row); fp.flush()
        rows.append({'prefix_nops': prefix_nops, 'repeat': repeat, 'slot': slot, 'model_vector': want, 'att_vector': att,
          'att_global_vector': att_global,
          'global_vector_match': model_global == att_global})
        print('prefix_nops', prefix_nops, 'repeat', repeat, 'slot', slot, 'match', want == att, flush=True)
  groups = {}
  for row in rows: groups.setdefault((row['prefix_nops'], row['slot']), []).append(tuple(row['att_vector']))
  stable = sum(len(set(v)) == 1 for v in groups.values())
  global_groups = {}
  for row in rows: global_groups.setdefault((row['prefix_nops'], row['slot']), []).append(tuple(row['att_global_vector']))
  global_stable = sum(len(set(v)) == 1 for v in global_groups.values())
  matched = sum(row['model_vector'] == row['att_vector'] for row in rows)
  global_matched = sum(row['global_vector_match'] for row in rows)
  print(f'per-wave matches={matched}/{len(rows)}; shared-origin matches={global_matched}/{len(rows)}; '
        f'repeat-stable groups={stable}/{len(groups)}; shared-origin repeat-stable groups={global_stable}/{len(global_groups)}', flush=True)
check_host(); print(f'OUTPUT={out}', flush=True)
