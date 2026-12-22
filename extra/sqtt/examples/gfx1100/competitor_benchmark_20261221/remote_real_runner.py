# rocprofv3 ATT capture of the recorded real tinygrad kernels, 3 repeats each, on the isolated snapshot (no sudo, profile stays auto).
# Usage: profiler-venv/bin/python remote_real_runner.py real_kernels.pkl   -> writes <out>/real_captures.pkl
import json, os, pathlib, pickle, subprocess, sys, time
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34'); V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
os.environ.update({'PYTHONPATH': f'{P}:{V / "lib/python3.12/site-packages"}',
  'LD_LIBRARY_PATH': f'{P / "profiler-venv/rocprofiler-compat"}:{L}:{L / "rocprofiler-sdk"}',
  'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core')})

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

check_host()
kernels_path = pathlib.Path(sys.argv[1]).resolve(); kernels = pickle.loads(kernels_path.read_bytes())
out = P / f'att-real-kernels-{time.time_ns()}'; out.mkdir()
result = []
for idx, k in enumerate(kernels):
  for repeat in (1, 2, 3):
    capture = out / f"{idx}-{k['tag']}-{k['name']}-repeat{repeat}"; capture.mkdir()
    cmd = [str(V / 'bin/rocprofv3'), '--log-level', 'warning', '--att', '--att-library-path', str(L), '--att-target-cu', '0',
      '--att-shader-engine-mask', '0x3f', '--att-simd-select', '0', '--att-buffer-size', '67108864', '--att-gpu-index', '0',
      '--kernel-include-regex', k['name'], '-d', str(capture), '--', str(V / 'bin/python'), str(P / 'bench_real_harness.py'), str(kernels_path), str(idx)]
    run = subprocess.run(cmd, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    (capture / 'rocprof.stdout.log').write_text(run.stdout)
    files = sorted(capture.glob('ui_output*/se*_sm*_sl*_wv*.json'))
    if run.returncode: raise RuntimeError(f"{k['name']} failed rc={run.returncode}, waves={len(files)}: {run.stdout[-2000:]}")
    waves = []
    for f in files:
      w = json.loads(f.read_text())['wave']
      waves.append({'file': f.name, 'simd': int(w['simd']), 'slot': int(w['slot']), 'id': int(w['id']),
                    'times': [int(x[0]) + int(x[2]) for x in w['instructions']], 'raw': w['instructions']})
    result.append({'tag': k['tag'], 'name': k['name'], 'index': idx, 'repeat': repeat, 'waves': waves})
    print(k['tag'], k['name'], 'repeat', repeat, 'waves', len(waves), flush=True)
(out / 'real_captures.pkl').write_bytes(pickle.dumps(result))
check_host(); print(f'OUTPUT={out}', flush=True)
