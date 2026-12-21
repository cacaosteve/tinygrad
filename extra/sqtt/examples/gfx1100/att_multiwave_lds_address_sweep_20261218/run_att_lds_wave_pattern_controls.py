import csv, ctypes, hashlib, json, os, pathlib, re, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()

P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
LIBCOMPAT = P / 'profiler-venv/rocprofiler-compat'
EXPECTED = {
  'test/amd/test_sqtt_cycle.py': 'b38687a1e6a46b2193c8b8d9c4a117ec6a08d02de018dcf052e7b9dadc52e5e6',
  'test/mockgpu/amd/emu.py': 'e09b3d16064c122302abc33e3fc101e4ea65330eaff1561aa161866a0621c477',
  'test/mockgpu/amd/sqtt_enc.py': '5ea48cfc7ae6a0278454dc528c2a86c09d83eda185c1e2a73cbb17a9e2cabe5b',
}
ENV = {**os.environ, 'PYTHONPATH': f'{P}:{V / "lib/python3.12/site-packages"}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
       'LD_LIBRARY_PATH': f'{LIBCOMPAT}:{L}:{L / "rocprofiler-sdk"}', 'ROCM_PATH': str(V / 'lib/python3.12/site-packages/_rocm_sdk_core'),
       'CACHELEVEL': '0', 'PARALLEL': '0', 'DEV': 'MOCK+AMD:AMD', 'SQTT_SIMD_SEL': '0', 'SQTT_SA_SEL': '0', 'SQTT_WGP_SEL': '0'}
os.environ.update(ENV)
sys.path.insert(0, str(P))
from rdna3_lds_wave_patterns_common import build_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def check_host():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: v=(d/'device/vendor').read_text().strip().lower(); x=(d/'device/device').read_text().strip().lower(); profile=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if v=='0x1002' and x=='0x744c': found.append((d.name,profile))
  if len(found)!=1 or found[0][1]!='auto': raise RuntimeError(f'expected one RX 7900 XTX with profile auto, found {found}; no setting changed')
  print(f'GPU={found[0][0]} 1002:744c profile=auto',flush=True)

if pathlib.Path(subprocess.check_output(['git','-C',str(P),'rev-parse','--show-toplevel'],text=True).strip()).resolve()!=P.resolve():
  raise RuntimeError('probe path is not the isolated snapshot')
if P.resolve()==pathlib.Path('/home/admin441766/tinygrad').resolve(): raise RuntimeError('refusing canonical checkout')
for name,want in EXPECTED.items():
  got=hashlib.sha256((P/name).read_bytes()).hexdigest()
  if got!=want: raise RuntimeError(f'{name} source hash mismatch: {got}')
check_host()

def model(case):
  code=b''.join(inst.to_bytes() for inst in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf),len(code),1,1,1,96,1,1,0,rsrc2=0x19c|(128<<15))
  events=_instruction_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions)); ret={}
  for slot in sorted({e.wave for e in events if e.wave is not None}):
    es=[e for e in events if e.wave==slot]
    ret[slot]=[e.time-es[0].time for e in es]
  return ret

outroot=P/'att-lds-wave-specific-controls-20261218'; outroot.mkdir(exist_ok=True)
summary=outroot/'summary.csv'
with summary.open('w',newline='') as fp:
  w=csv.writer(fp); w.writerow(['width','order','repeat','simd','slot','wave_id','att_raw_instruction_timestamps','att_absolute_issue_timestamps','model_per_wave','att_per_wave','full_vector_match','model_store_to_wait','att_store_to_wait','gap_match','raw_att_files','att_wave_file'])
  for repeat in (1,2):
    for width in (32,64,96,128):
      words=(width+31)//32; safe=(1<<((words-1).bit_length()))*4
      for order,a,b in [('safe_conflict',safe,128),('conflict_safe',128,safe),
                        ('safe_safe',safe,safe),('conflict_conflict',128,128)]:
        case=build_case(width,a,b,order); model_vectors=model(case)
        out=outroot/f'{case.name}-n96-repeat{repeat}-{time.time_ns()}'; out.mkdir()
        args=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0',
              '--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0',
              '--kernel-include-regex',f'sqtt_{case.name}','-d',str(out),'--',str(V/'bin/python'),
              str(P/'rdna3_lds_wave_patterns_harness.py'),str(width),str(a),str(b),order]
        try: run=subprocess.run(args,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
        except subprocess.TimeoutExpired as ex:
          (out/'rocprof.stdout.log').write_text(str(ex.stdout or '')); w.writerow([width,order,repeat,'','','','','TIMEOUT','','','','']); fp.flush(); continue
        (out/'rocprof.stdout.log').write_text(run.stdout)
        files=sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        if run.returncode or len(files)!=2:
          w.writerow([width,order,repeat,'','','','','CAPTURE_ERROR','','','',str(out)]); fp.flush(); continue
        decoded=[]
        for file in files:
          wave=json.loads(file.read_text())['wave']; simd=int(wave['simd']); slot=int(wave['slot'])
          raw_ts=[int(x[0]) for x in wave.get('instructions',[])]; ts=[int(x[0])+int(x[2]) for x in wave.get('instructions',[])]
          if not ts: continue
          decoded.append((simd,slot,int(wave['id']),raw_ts,ts,file))
        if len(decoded)!=2 or {(x[0],x[1]) for x in decoded}!={(0,0),(0,1)}:
          raise RuntimeError(f'{case.name}: expected two selected SIMD0 slots, got {[(x[0],x[1],x[2]) for x in decoded]}')
        raw_att=sorted(str(file.relative_to(P)) for file in out.rglob('*.att'))
        for simd,slot,wave_id,raw_ts,ts,file in decoded:
          att=[t-ts[0] for t in ts]; want=model_vectors[slot]
          if len(att)==len(want)+1: att=att[:-1]
          if len(att)!=len(want):
            w.writerow([width,order,repeat,simd,slot,wave_id,json.dumps(raw_ts),json.dumps(ts),json.dumps(want),json.dumps(att),'EVENT_COUNT_MISMATCH',
                         want[-1]-want[-2],'','',json.dumps(raw_att),str(file)])
            fp.flush(); print(width,order,'repeat',repeat,'slot',slot,'event-count model/ATT',len(want),len(att),flush=True); continue
          mg=want[-1]-want[-2]; ag=att[-1]-att[-2]
          w.writerow([width,order,repeat,simd,slot,wave_id,json.dumps(raw_ts),json.dumps(ts),json.dumps(want),json.dumps(att),want==att,mg,ag,mg==ag,json.dumps(raw_att),str(file)])
          fp.flush(); print(width,order,'repeat',repeat,'slot',slot,'wave',wave_id,'model-gap',mg,'ATT-gap',ag,'vector',want==att,flush=True)
check_host()
