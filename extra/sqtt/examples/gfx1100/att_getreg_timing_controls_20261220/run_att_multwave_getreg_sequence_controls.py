import csv, ctypes, json, os, pathlib, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()

P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
os.environ.update({'PYTHONPATH': f'/home/admin441766/.cache/uv/archive-v0/8EvBCLXQhSvjHC1w:{P}:{V / "lib/python3.12/site-packages"}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
  'LD_LIBRARY_PATH': f'{P / "profiler-venv/rocprofiler-compat"}:{L}:{L / "rocprofiler-sdk"}',
  'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'), 'CACHELEVEL': '0', 'PARALLEL': '0',
  'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'})
sys.path.insert(0, str(P))
from rdna3_multwave_getreg_field_controls_common import build_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def check_host():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: vendor=(d/'device/vendor').read_text().strip().lower(); device=(d/'device/device').read_text().strip().lower(); profile=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor=='0x1002' and device=='0x744c': found.append((d.name,profile))
  if len(found)!=1 or found[0][1]!='auto': raise RuntimeError(f'expected RX 7900 XTX and profile auto; found={found}')
  print(f'GPU={found[0][0]} 1002:744c profile=auto',flush=True)

def model(case):
  code=b''.join(inst.to_bytes() for inst in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf),len(code),1,1,1,case.local_size,1,1,0,rsrc2=0x19c|(128<<15))
  es=_instruction_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions)); ret={}
  for slot in sorted({e.wave for e in es if e.wave is not None}):
    wave=[e for e in es if e.wave==slot]; ret[slot]=[e.time-wave[0].time for e in wave]
  return ret

check_host()
out=P/f'att-multwave-getreg-sequence-controls-20261220-{time.time_ns()}'; out.mkdir()
orders=('wave_simd','simd_wave')
sequences=('salu_valu','valu_salu','salu_valu_interleave','valu_salu_interleave')
with (out/'summary.csv').open('w',newline='') as fp:
  writer=csv.writer(fp); writer.writerow(['order','salu_kind','salu_count','valu_count','sequence','repeat','simd','slot','wave_id','model_vector','att_vector','full_vector_match','first_mismatch_index','raw_instruction_timestamps','absolute_issue_timestamps','raw_att_files','att_wave_file'])
  for order in orders:
   for sequence in sequences:
    kind,salu_count,valu_count='chain',2,4
    case=build_case(order,kind,salu_count,valu_count,sequence); expected=model(case)
    for repeat in (1,2,3):
      capture=out/f'{case.name}-repeat{repeat}'; capture.mkdir()
      cmd=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0',
        '--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0',
        '--kernel-include-regex',f'sqtt_{case.name}','-d',str(capture),'--',str(V/'bin/python'),
        str(P/'rdna3_multwave_getreg_field_controls_harness.py'),order,kind,str(salu_count),str(valu_count),sequence]
      run=subprocess.run(cmd,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
      (capture/'rocprof.stdout.log').write_text(run.stdout)
      files=sorted(capture.glob('ui_output*/se*_sm0_sl*_wv*.json'))
      if run.returncode or len(files)!=2: raise RuntimeError(f'{case.name} failed rc={run.returncode}, waves={len(files)}: {run.stdout}')
      decoded=[]
      for file in files:
        wave=json.loads(file.read_text())['wave']; ts=[int(x[0])+int(x[2]) for x in wave['instructions']]
        decoded.append((int(wave['simd']),int(wave['slot']),int(wave['id']),[int(x[0]) for x in wave['instructions']],ts,file))
      if {(x[0],x[1]) for x in decoded}!={(0,0),(0,1)}: raise RuntimeError(f'{case.name}: unexpected waves {[(x[0],x[1],x[2]) for x in decoded]}')
      raw=sorted(str(x.relative_to(P)) for x in capture.rglob('*.att'))
      for simd,slot,wave_id,raw_ts,ts,file in decoded:
        att=[x-ts[0] for x in ts]; want=expected[slot]
        if len(att)==len(want)+1: att=att[:-1]
        if len(att)!=len(want): raise RuntimeError(f'{case.name} slot {slot}: model/ATT events {len(want)}/{len(att)}')
        first=next((i for i,(a,b) in enumerate(zip(want,att)) if a!=b), '')
        writer.writerow([order,kind,salu_count,valu_count,sequence,repeat,simd,slot,wave_id,json.dumps(want),json.dumps(att),want==att,first,
                         json.dumps(raw_ts),json.dumps(ts),json.dumps(raw),str(file)])
        fp.flush(); print('order',order,'sequence',sequence,'repeat',repeat,'slot',slot,'match',want==att,flush=True)
check_host()
print(f'OUTPUT={out}',flush=True)
