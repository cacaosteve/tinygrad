import csv, ctypes, json, os, pathlib, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()

P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
LIBCOMPAT = P / 'profiler-venv/rocprofiler-compat'
os.environ.update({'PYTHONPATH': f'{P}:{V / "lib/python3.12/site-packages"}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
  'LD_LIBRARY_PATH': f'{LIBCOMPAT}:{L}:{L / "rocprofiler-sdk"}', 'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'),
  'CACHELEVEL': '0', 'PARALLEL': '0', 'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'})
sys.path.insert(0, str(P))
from rdna3_getreg_controls_common import build_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def check_host():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: vendor=(d/'device/vendor').read_text().strip().lower(); device=(d/'device/device').read_text().strip().lower(); profile=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor=='0x1002' and device=='0x744c': found.append((d.name, profile))
  if len(found)!=1 or found[0][1]!='auto': raise RuntimeError(f'expected RX 7900 XTX and profile auto; found={found}')
  print(f'GPU={found[0][0]} 1002:744c profile=auto', flush=True)

def model(case):
  code=b''.join(inst.to_bytes() for inst in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf),len(code),1,1,1,32,1,1,0,rsrc2=0x19c|(128<<15))
  es=_instruction_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions))
  return [e.time-es[0].time for e in es if e.wave==0]

check_host()
out=P/f'att-getreg-timing-controls-20261220-{time.time_ns()}'; out.mkdir()
MODE_LIST = ('wave_then_simd','simd_then_wave','wave_then_wave','simd_then_simd','wave_then_mov','simd_then_mov',
             'wave_mov_simd','simd_mov_wave','wave_mov2_simd','simd_mov2_wave','wave_mov3_simd','simd_mov3_wave',
             'wave_mov4_simd','simd_mov4_wave','wave_valu1_simd','wave_valu2_simd','wave_valu4_simd',
             'salu_chain0','salu_chain1','salu_chain2','salu_chain3','salu_chain4',
             'mixed_salu3_valu0','mixed_salu3_valu1','mixed_salu3_valu2','mixed_salu3_valu4')
if len(sys.argv) > 1: MODE_LIST = tuple(sys.argv[1:])
with (out/'summary.csv').open('w',newline='') as fp:
  writer=csv.writer(fp); writer.writerow(['mode','repeat','simd','slot','wave_id','model_vector','att_vector','full_vector_match','raw_instruction_timestamps','absolute_issue_timestamps','raw_att_files','att_wave_file'])
  for mode in MODE_LIST:
    case=build_case(mode); expected=model(case)
    for repeat in (1,2,3):
      capture=out/f'{case.name}-repeat{repeat}'; capture.mkdir()
      cmd=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0',
        '--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0',
        '--kernel-include-regex',f'sqtt_{case.name}','-d',str(capture),'--',str(V/'bin/python'),
        str(P/'rdna3_getreg_controls_harness.py'),mode]
      run=subprocess.run(cmd,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
      (capture/'rocprof.stdout.log').write_text(run.stdout)
      files=sorted(capture.glob('ui_output*/se*_sm0_sl0_wv*.json'))
      if run.returncode or len(files)!=1: raise RuntimeError(f'{case.name} capture failed: rc={run.returncode} waves={len(files)} output={run.stdout}')
      f=files[0]; wave=json.loads(f.read_text())['wave']; timestamps=[int(x[0])+int(x[2]) for x in wave['instructions']]
      att=[t-timestamps[0] for t in timestamps]
      if len(att)==len(expected)+1: att=att[:-1]
      if len(att)!=len(expected): raise RuntimeError(f'{case.name}: event count model={len(expected)} ATT={len(att)}')
      raw_att=sorted(str(x.relative_to(P)) for x in capture.rglob('*.att'))
      writer.writerow([mode,repeat,wave['simd'],wave['slot'],wave['id'],json.dumps(expected),json.dumps(att),expected==att,
        json.dumps([int(x[0]) for x in wave['instructions']]),json.dumps(timestamps),json.dumps(raw_att),str(f)])
      fp.flush(); print(mode,repeat,'model',expected,'ATT',att,'match',expected==att,flush=True)
check_host()
