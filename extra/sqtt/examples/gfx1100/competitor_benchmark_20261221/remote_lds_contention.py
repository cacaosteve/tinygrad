# rocprofv3 ATT capture of rdna3_lds_contention_common cases (3 repeats) on the isolated snapshot; no sudo, profile must stay auto.
#   harness: profiler-venv/bin/python remote_lds_contention.py run <kind> <waves>
#   runner:  profiler-venv/bin/python remote_lds_contention.py   -> <out>/lds_contention_captures.pkl
#   ATT_SIMD=1 traces SIMD1 instead of SIMD0
import ctypes, json, os, pathlib, pickle, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34'); V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
sys.path.insert(0, str(P))
from rdna3_lds_contention_common import build_case, all_cases, KINDS, WAVES

def harness(kind:str, waves:int):
  from test.amd.test_sqtt_cycle import _asm_source
  from tinygrad.runtime.support.compiler_amd import HIPCompiler
  case = build_case(kind, waves)
  # LDS_BYTES overrides the 64 KiB group segment of _asm_source (allocation-size control)
  src = _asm_source(case).replace('65536', os.environ.get('LDS_BYTES', '65536'))
  code = HIPCompiler('gfx1100').compile(src); image = ctypes.create_string_buffer(code)
  hip = ctypes.CDLL(str(L / 'libamdhip64.so.7'))
  def bind(name, args): fn = getattr(hip, name); fn.argtypes, fn.restype = args, ctypes.c_int; return fn
  def check(rc, action):
    if rc: raise RuntimeError(f'{action} returned HIP status {rc}')
  load = bind('hipModuleLoadData', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
  getfn = bind('hipModuleGetFunction', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p])
  launch = bind('hipModuleLaunchKernel', [ctypes.c_void_p, *([ctypes.c_uint] * 7), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                          ctypes.POINTER(ctypes.c_void_p)])
  check(bind('hipInit', [ctypes.c_uint])(0), 'hipInit'); module, function = ctypes.c_void_p(), ctypes.c_void_p()
  check(load(ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p)), 'module load')
  check(getfn(ctypes.byref(function), module, ('sqtt_' + case.name).encode()), 'function lookup')
  print(f'case={case.name} block={case.local_size}', flush=True)
  check(launch(function, 1, 1, 1, case.local_size, 1, 1, 0, None, None, None), 'launch'); check(bind('hipDeviceSynchronize', [])(), 'sync')

def check_host():
  found = []
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try:
      vendor, device = (d / 'device/vendor').read_text().strip().lower(), (d / 'device/device').read_text().strip().lower()
      profile = (d / 'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor == '0x1002' and device == '0x744c': found.append((d.name, profile))
  if len(found) != 1 or found[0][1] != 'auto': raise RuntimeError(f'expected RX 7900 XTX and profile auto; found={found}')
  print(f'GPU={found[0][0]} 1002:744c profile=auto', flush=True)

def runner():
  env = {**os.environ, 'PYTHONPATH': f'{P}:{V / "lib/python3.12/site-packages"}',
         'LD_LIBRARY_PATH': f'{P / "profiler-venv/rocprofiler-compat"}:{L}:{L / "rocprofiler-sdk"}',
         'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core')}
  check_host(); simd = os.environ.get('ATT_SIMD', '0')
  out = P / f'att-lds-contention-{os.environ.get("LDS_BYTES", "65536")}-simd{simd}-{time.time_ns()}'; out.mkdir(); result = {}
  for kind in KINDS:
    for waves in WAVES:
      case = build_case(kind, waves)
      for repeat in (1, 2, 3):
        capture = out / f'{case.name}-repeat{repeat}'; capture.mkdir()
        cmd = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L), '--att-target-cu', '0',
               '--att-shader-engine-mask', '0x3f', '--att-simd-select', simd, '--att-buffer-size', '16777216', '--att-gpu-index', '0',
               '--kernel-include-regex', f'sqtt_{case.name}', '-d', str(capture), '--', str(V / 'bin/python'), __file__, 'run', kind, str(waves)]
        run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        (capture / 'rocprof.stdout.log').write_text(run.stdout)
        files = sorted(capture.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        # SIMD1 may hold none of the workgroup's waves
        if run.returncode or (not files and simd == '0'): raise RuntimeError(f'{case.name} failed rc={run.returncode} waves={len(files)}: {run.stdout[-1500:]}')
        waves_out = []
        for f in files:
          w = json.loads(f.read_text())['wave']
          waves_out.append({'slot': int(w['slot']), 'id': int(w['id']), 'simd': int(w['simd']),
                            'times': [int(x[0]) + int(x[2]) for x in w['instructions']], 'raw': w['instructions']})
        result.setdefault(case.name, []).append({'repeat': repeat, 'waves': sorted(waves_out, key=lambda w: w['times'][0])})
        print(case.name, 'repeat', repeat, 'waves', len(files), [w['times'][-1] - w['times'][0] for w in waves_out], flush=True)
  (out / 'lds_contention_captures.pkl').write_bytes(pickle.dumps(result)); check_host(); print(f'OUTPUT={out}', flush=True)

if __name__ == '__main__':
  if len(sys.argv) > 1 and sys.argv[1] == 'run': harness(sys.argv[2], int(sys.argv[3]))
  else: runner()
