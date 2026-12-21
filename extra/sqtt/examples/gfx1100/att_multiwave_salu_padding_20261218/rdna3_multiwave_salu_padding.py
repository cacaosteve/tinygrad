import csv, ctypes, hashlib, json, os, pathlib, re, subprocess, sys, time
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
       'CACHELEVEL': '0', 'PARALLEL': '0', 'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'}
sys.path.insert(0, str(P))
from tinygrad.runtime.autogen.amd.rdna3.ins import s_add_u32, s_endpgm, s_mov_b32, s_nop
from test.amd.test_sqtt_cycle import TraceCase, normalize_mock_trace, _timed_events
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def make_case(padded: bool) -> TraceCase:
  instructions = [s_mov_b32(s[0], 1)]
  for i in range(6):
    instructions.append(s_add_u32(s[0], s[0], 1))
    if padded and i < 5: instructions.append(s_nop(simm16=0))
  instructions.append(s_endpgm())
  return TraceCase('salu6_dep_nop0' if padded else 'salu6_dep_raw', instructions, local_size=160)

# The shared namespace `s` is imported from the cycle module's generated RDNA3 ISA bindings.
from test.amd.test_sqtt_cycle import s

def read_gpu_and_profile():
  matches = []
  for device in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try:
      vendor = (device / 'device/vendor').read_text().strip().lower()
      product = (device / 'device/device').read_text().strip().lower()
      profile = (device / 'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor == '0x1002' and product == '0x744c': matches.append((device, profile))
  if len(matches) != 1: raise RuntimeError(f'expected one RX 7900 XTX (1002:744c), found {len(matches)}')
  if matches[0][1] != 'auto': raise RuntimeError(f'expected GPU profile auto, found {matches[0][1]!r}; no change made')
  print(f'GPU={matches[0][0].name} 1002:744c profile=auto', flush=True)

def model_vectors(case):
  code = b''.join(inst.to_bytes() for inst in case.instructions)
  buf = (ctypes.c_char * len(code))(*code)
  sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf), len(code), 1, 1, 1, case.local_size, 1, 1, 0)
  if len(sqtt_traces) != 1: raise RuntimeError(f'expected one mock SQTT trace, got {len(sqtt_traces)}')
  events = _timed_events(normalize_mock_trace(sqtt_traces.pop(), case.instructions))
  ret = {}
  for event in events:
    if event.wave is not None and event.kind in {'INST', 'VALUINST', 'IMMEDIATE'}:
      ret.setdefault(event.wave, []).append(event.time)
  base = min(times[0] for times in ret.values())
  absolute = {slot: [value - base for value in times] for slot, times in ret.items()}
  relative = {slot: [value - times[0] for value in times] for slot, times in ret.items()}
  if set(absolute) != {0, 1, 2}: raise RuntimeError(f'{case.name} expected model slots 0/1/2 on SIMD0, got {sorted(absolute)}')
  return absolute, relative

if pathlib.Path(subprocess.check_output(['git', '-C', str(P), 'rev-parse', '--show-toplevel'], text=True).strip()).resolve() != P.resolve():
  raise RuntimeError(f'{P} is not the isolated checkout root')
if P.resolve() == pathlib.Path('/home/admin441766/tinygrad').resolve(): raise RuntimeError('refusing canonical checkout')
for name, expected in EXPECTED_SHA256.items():
  actual = hashlib.sha256((P / name).read_bytes()).hexdigest()
  if actual != expected: raise RuntimeError(f'{name} mismatch; no capture run')
read_gpu_and_profile()
outroot = P / 'att-multiwave-salu-padding-20261218'
outroot.mkdir(exist_ok=True)
summary = outroot / 'summary.csv'
with summary.open('w', newline='') as fp:
  writer = csv.writer(fp)
  writer.writerow(['case','repeat','se','simd','wave_slot','wave_id','model_absolute_cycles','att_absolute_cycles',
                   'model_per_wave_cycles','att_per_wave_cycles','absolute_status','per_wave_status','output'])
  for repeat in (1, 2):
    for padded in (False, True):
      case = make_case(padded)
      want_abs, want_rel = model_vectors(case)
      out = outroot / f'{case.name}-n160-repeat{repeat}-{time.time_ns()}'
      out.mkdir()
      args = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L),
              '--att-target-cu', '0', '--att-shader-engine-mask', '0x3f', '--att-simd-select', '0',
              '--att-buffer-size', '16777216', '--att-gpu-index', '0', '--kernel-include-regex', f'sqtt_{case.name}',
              '-d', str(out), '--', str(V / 'bin/python'), str(P / 'rdna3_multiwave_salu_padding_harness.py'),
              case.name]
      try:
        run = subprocess.run(args, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
      except subprocess.TimeoutExpired as ex:
        (out / 'rocprof.stdout.log').write_text(str(ex.stdout or ''))
        writer.writerow([case.name, repeat, '', '', '', '', json.dumps(want_abs), '', json.dumps(want_rel), '', 'TIMEOUT', 'TIMEOUT', str(out)])
        fp.flush(); print('TIMEOUT', case.name, repeat, flush=True); continue
      (out / 'rocprof.stdout.log').write_text(run.stdout)
      files = sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
      if run.returncode or not files:
        writer.writerow([case.name, repeat, '', '', '', '', json.dumps(want_abs), '', json.dumps(want_rel), '', 'CAPTURE_ERROR', 'CAPTURE_ERROR', str(out)])
        fp.flush(); print('CAPTURE_ERROR', case.name, repeat, run.returncode, run.stdout[-300:], flush=True); continue
      decoded = []
      for path in files:
        raw = json.loads(path.read_text())
        wave = raw.get('wave', {})
        if int(wave.get('simd', -1)) != 0: continue
        timestamps = [int(item[0]) + int(item[2]) for item in wave.get('instructions', [])]
        if not timestamps: continue
        match = re.search(r'se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)', path.name)
        if not match: continue
        se, simd, wave_slot, filename_wave = map(int, match.groups())
        decoded.append({'path': str(path), 'se': se, 'simd': int(wave['simd']), 'slot': int(wave.get('slot', wave_slot)),
                        'wave_id': int(wave.get('id', filename_wave)), 'timestamps': timestamps, 'name_slot': wave_slot,
                        'filename_wave': filename_wave})
      if len(decoded) != 3:
        raise RuntimeError(f'{case.name} expected three selected SIMD0 wave traces, got {len(decoded)}; files={[x.name for x in files]}')
      base = min(item['timestamps'][0] for item in decoded)
      for item in decoded:
        slot = item['slot']
        if slot not in want_abs: raise RuntimeError(f'unexpected ATT wave slot {slot}, expected {sorted(want_abs)}')
        got_abs = [value - base for value in item['timestamps']]
        got_rel = [value - item['timestamps'][0] for value in item['timestamps']]
        expected_abs, expected_rel = want_abs[slot], want_rel[slot]
        if len(got_abs) == len(expected_abs) + 1: got_abs, got_rel = got_abs[:-1], got_rel[:-1]
        status_abs = 'MATCH' if got_abs == expected_abs else 'MISMATCH'
        status_rel = 'MATCH' if got_rel == expected_rel else 'MISMATCH'
        writer.writerow([case.name, repeat, item['se'], item['simd'], item['slot'], item['wave_id'], json.dumps(expected_abs),
                         json.dumps(got_abs), json.dumps(expected_rel), json.dumps(got_rel), status_abs, status_rel, item['path']])
        fp.flush(); print(status_abs, status_rel, case.name, 'repeat', repeat, 'SE', item['se'], 'SIMD', item['simd'],
                          'slot', item['slot'], 'wave_id', item['wave_id'], 'model', expected_abs, 'ATT', got_abs, flush=True)
read_gpu_and_profile()
