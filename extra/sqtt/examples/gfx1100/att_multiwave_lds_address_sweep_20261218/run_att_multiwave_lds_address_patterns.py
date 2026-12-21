import csv, ctypes, json, os, pathlib, re, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()

P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
for soname, versioned in (
  ('librocprofiler-sdk.so', 'librocprofiler-sdk.so.1'),
  ('libhsa-amd-aqlprofile64.so', 'libhsa-amd-aqlprofile64.so.1'),
  ('librocprof-trace-decoder.so', 'librocprof-trace-decoder.so.0.2'),
):
  if (L / versioned).exists() and not (L / soname).exists(): (L / soname).symlink_to(versioned)
EXPECTED_SHA256 = {
  'test/amd/test_sqtt_cycle.py': '7f9b5f590d95a94dd50b6e50160191d13d3c665097bdba8fff983d3ec25f5eb3',
  'test/mockgpu/amd/emu.py': 'b08320b997591098dc657f25323320a921de0b9d49423f214bbf7e2c6f23347a',
  'test/mockgpu/amd/sqtt_enc.py': '70b35e67028cc4d1cf8dade3da32f12f1c06a20e4ee4be59ab19233048950f7a',
}
ENV = {**os.environ, 'PYTHONPATH': f'{P}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
       'LD_LIBRARY_PATH': f'{L}:{L / "rocprofiler-sdk"}', 'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'),
       'CACHELEVEL': '0', 'PARALLEL': '0', 'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0'}
sys.path.insert(0, str(P))
os.environ.update({'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'})
from rdna3_lds_addr_common import build_case
from test.amd.test_sqtt_cycle import normalize_mock_trace, _timed_events
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def read_gpu_and_profile():
  matches = []
  for device in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try:
      vendor = (device / 'device/vendor').read_text().strip().lower()
      product = (device / 'device/device').read_text().strip().lower()
      profile = (device / 'device/power_dpm_force_performance_level').read_text().strip()
    except OSError:
      continue
    if vendor == '0x1002' and product == '0x744c': matches.append((device, profile))
  if len(matches) != 1: raise RuntimeError(f'expected one RX 7900 XTX (1002:744c), found {len(matches)}')
  if matches[0][1] != 'auto': raise RuntimeError(f'expected GPU profile auto, found {matches[0][1]!r}; no change made')
  print(f'GPU={matches[0][0].name} 1002:744c profile=auto', flush=True)
  return matches[0]

def model_vectors(case):
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  # The default test helper allocates 512B LDS. This probe uses 4KiB per wave, so model it with 64KiB.
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0, rsrc2=0x19c | (128 << 15))
  if len(sqtt_traces) != 1: raise RuntimeError(f'expected one mock SQTT trace, got {len(sqtt_traces)}')
  events = _timed_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  ret = {}
  for event in events:
    if event.wave is not None and event.kind in {'INST', 'VALUINST', 'IMMEDIATE'}:
      ret.setdefault(event.wave, []).append(event.time)
  base = min(times[0] for times in ret.values())
  absolute = {slot: [time - base for time in times] for slot, times in ret.items()}
  relative = {slot: [time - times[0] for time in times] for slot, times in ret.items()}
  expected_slots = {0} if case.local_size == 32 else {0, 1}
  if set(absolute) != expected_slots: raise RuntimeError(f'{case.name} expected slots {expected_slots}, got {set(absolute)}')
  return absolute, relative

if pathlib.Path(subprocess.check_output(['git', '-C', str(P), 'rev-parse', '--show-toplevel'], text=True).strip()).resolve() != P.resolve():
  raise RuntimeError(f'{P} is not the isolated checkout root')
if P.resolve() == pathlib.Path('/home/admin441766/tinygrad').resolve():
  raise RuntimeError('refusing to use the canonical checkout')
import hashlib
for name, expected in EXPECTED_SHA256.items():
  actual = hashlib.sha256((P / name).read_bytes()).hexdigest()
  if actual != expected: raise RuntimeError(f'{name} in the snapshot does not match the November worktree; no capture run')
read_gpu_and_profile()
outroot = P / 'att-multiwave-lds-address-patterns-20261217'
outroot.mkdir(exist_ok=True)
summary = outroot / 'summary.csv'
with summary.open('w', newline='') as fp:
  writer = csv.writer(fp)
  writer.writerow(['width','pattern','local_size','repeat','slot','model_absolute_cycles','att_absolute_cycles',
                   'model_per_wave_cycles','att_per_wave_cycles','absolute_status','per_wave_status','output'])
  for repeat in (1, 2):
    for local_size in (32, 96):
      for width in (32, 64, 96, 128):
        for pattern in ('broadcast', 'contiguous', 'bank_stride'):
          case = build_case(width, pattern, local_size)
          want_abs, want_rel = model_vectors(case)
          out = outroot / f'{case.name}-n{local_size}-repeat{repeat}-{time.time_ns()}'
          out.mkdir()
          args = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L),
                  '--att-target-cu', '0', '--att-shader-engine-mask', '0x3f', '--att-simd-select', '0',
                  '--att-buffer-size', '16777216', '--att-gpu-index', '0', '--kernel-include-regex', f'sqtt_{case.name}',
                  '-d', str(out), '--', str(V / 'bin/python'), str(P / 'rdna3_multiwave_lds_address_harness.py'),
                  str(width), pattern, str(local_size)]
          try:
            run = subprocess.run(args, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45)
          except subprocess.TimeoutExpired as ex:
            log = out / 'rocprof.stdout.log'
            log.write_text(str(ex.stdout or ''))
            writer.writerow([width, pattern, local_size, repeat, '', json.dumps(want_abs), '', json.dumps(want_rel), '',
                             'TIMEOUT', 'TIMEOUT', str(log)])
            fp.flush(); print('TIMEOUT', case.name, local_size, repeat, flush=True); continue
          log = out / 'rocprof.stdout.log'
          log.write_text(run.stdout)
          files = sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
          if run.returncode or not files:
            writer.writerow([width, pattern, local_size, repeat, '', json.dumps(want_abs), '', json.dumps(want_rel), '',
                             'CAPTURE_ERROR', 'CAPTURE_ERROR', str(log)])
            fp.flush(); print('CAPTURE_ERROR', case.name, local_size, repeat, run.returncode, run.stdout[-250:], flush=True); continue
          decoded = []
          for file in files:
            instructions = json.loads(file.read_text()).get('wave', {}).get('instructions', [])
            timestamps = [int(item[0]) + int(item[2]) for item in instructions]
            if not timestamps: continue
            slot = int(re.search(r'_sl(\d+)_', file.name).group(1))
            decoded.append((slot, timestamps))
          if not decoded:
            writer.writerow([width, pattern, local_size, repeat, '', json.dumps(want_abs), '', json.dumps(want_rel), '',
                             'NO_INSTRUCTIONS', 'NO_INSTRUCTIONS', str(out)])
            fp.flush(); print('NO_INSTRUCTIONS', case.name, local_size, repeat, flush=True); continue
          observed_slots = {slot for slot, _ in decoded}
          if observed_slots != set(want_abs):
            writer.writerow([width, pattern, local_size, repeat, '', json.dumps(want_abs), json.dumps(sorted(observed_slots)),
                             json.dumps(want_rel), '', 'SLOT_MISMATCH', 'SLOT_MISMATCH', str(out)])
            fp.flush(); print('SLOT_MISMATCH', case.name, local_size, repeat, 'expected', sorted(want_abs),
                              'got', sorted(observed_slots), flush=True); continue
          global_base = min(timestamps[0] for _, timestamps in decoded)
          for slot, timestamps in decoded:
            got_abs = [timestamp - global_base for timestamp in timestamps]
            got_rel = [timestamp - timestamps[0] for timestamp in timestamps]
            want_a, want_r = want_abs.get(slot, []), want_rel.get(slot, [])
            if len(got_abs) == len(want_a) + 1: got_abs, got_rel = got_abs[:-1], got_rel[:-1]
            status_abs = 'PASS' if got_abs == want_a else 'MISMATCH'
            status_rel = 'PASS' if got_rel == want_r else 'MISMATCH'
            writer.writerow([width, pattern, local_size, repeat, slot, json.dumps(want_a), json.dumps(got_abs),
                             json.dumps(want_r), json.dumps(got_rel), status_abs, status_rel, str(out)])
            fp.flush(); print(status_abs, status_rel, case.name, local_size, 'repeat', repeat, 'slot', slot,
                              'model_abs', want_a, 'ATT_abs', got_abs, flush=True)

read_gpu_and_profile()
