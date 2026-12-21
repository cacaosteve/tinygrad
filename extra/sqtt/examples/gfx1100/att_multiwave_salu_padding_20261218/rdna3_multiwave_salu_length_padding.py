import csv, ctypes, hashlib, json, os, pathlib, re, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
V = P / 'profiler-venv'
L = V / 'lib/python3.12/site-packages/_rocm_sdk_core/lib'
for soname, versioned in (('librocprofiler-sdk.so','librocprofiler-sdk.so.1'),
                          ('libhsa-amd-aqlprofile64.so','libhsa-amd-aqlprofile64.so.1'),
                          ('librocprof-trace-decoder.so','librocprof-trace-decoder.so.0.2')):
  if (L/versioned).exists() and not (L/soname).exists(): (L/soname).symlink_to(versioned)
EXPECTED_SHA256 = {
  'test/amd/test_sqtt_cycle.py': '7f9b5f590d95a94dd50b6e50160191d13d3c665097bdba8fff983d3ec25f5eb3',
  'test/mockgpu/amd/emu.py': 'b08320b997591098dc657f25323320a921de0b9d49423f214bbf7e2c6f23347a',
  'test/mockgpu/amd/sqtt_enc.py': '70b35e67028cc4d1cf8dade3da32f12f1c06a20e4ee4be59ab19233048950f7a',
}
ENV = {**os.environ, 'PYTHONPATH': f'{P}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages',
       'LD_LIBRARY_PATH': f'{L}:{L/"rocprofiler-sdk"}', 'ROCM_PATH': str(V/'lib/python3.12/site-packages/_rocm_sdk_core'),
       'CACHELEVEL':'0','PARALLEL':'0','DEV':'MOCK+AMD:AMD','SQTT_SIMD_SEL':'0','SQTT_SA_SEL':'0','SQTT_WGP_SEL':'0'}
sys.path.insert(0, str(P))
from tinygrad.runtime.autogen.amd.rdna3.ins import s_add_u32, s_endpgm, s_mov_b32, s_nop
from test.amd.test_sqtt_cycle import TraceCase, s, normalize_mock_trace, _timed_events
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

def make_case(length, padded):
  instructions=[s_mov_b32(s[0],1)]
  for i in range(length):
    instructions.append(s_add_u32(s[0],s[0],1))
    if padded and i+1<length: instructions.append(s_nop(simm16=0))
  instructions.append(s_endpgm())
  name=f'salu{length}_dep_'+('nop0' if padded else 'raw')
  return TraceCase(name,instructions,local_size=160)

def check_gpu():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: vendor=(d/'device/vendor').read_text().strip().lower(); product=(d/'device/device').read_text().strip().lower(); level=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor=='0x1002' and product=='0x744c': found.append((d.name,level))
  if len(found)!=1 or found[0][1]!='auto': raise RuntimeError(f'expected one 1002:744c GPU with profile auto, found {found!r}; no setting changed')
  print(f'GPU={found[0][0]} 1002:744c profile=auto',flush=True)

def model_vectors(case):
  code=b''.join(x.to_bytes() for x in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf),len(code),1,1,1,case.local_size,1,1,0)
  if len(sqtt_traces)!=1: raise RuntimeError(f'expected one model trace; got {len(sqtt_traces)}')
  events=_timed_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions)); by={}
  for e in events:
    if e.wave is not None and e.kind in {'INST','VALUINST','IMMEDIATE'}: by.setdefault(e.wave,[]).append(e.time)
  base=min(v[0] for v in by.values())
  ab={w:[x-base for x in ts] for w,ts in by.items()}; rel={w:[x-ts[0] for x in ts] for w,ts in by.items()}
  if set(ab)!={0,1,2}: raise RuntimeError(f'{case.name}: expected slots 0/1/2, got {sorted(ab)}')
  return ab,rel

if pathlib.Path(subprocess.check_output(['git','-C',str(P),'rev-parse','--show-toplevel'],text=True).strip()).resolve()!=P.resolve(): raise RuntimeError('snapshot path is not git root')
if P.resolve()==pathlib.Path('/home/admin441766/tinygrad').resolve(): raise RuntimeError('refusing canonical checkout')
for f,h in EXPECTED_SHA256.items():
  if hashlib.sha256((P/f).read_bytes()).hexdigest()!=h: raise RuntimeError(f'{f} hash differs; no capture')
check_gpu()
outroot=P/'att-multiwave-salu-length-padding-20261218'; outroot.mkdir(exist_ok=True); summary=outroot/'summary.csv'
with summary.open('w',newline='') as fp:
  w=csv.writer(fp); w.writerow(['length','padding','repeat','se','simd','wave_slot','wave_id','model_absolute_cycles','att_absolute_cycles','model_per_wave_cycles','att_per_wave_cycles','absolute_status','per_wave_status','output'])
  for repeat in (1,2,3):
    for length in (3,4,5,6,7,8):
      for padded in (False,True):
        case=make_case(length,padded); want_abs,want_rel=model_vectors(case)
        out=outroot/f'{case.name}-n160-repeat{repeat}-{time.time_ns()}'; out.mkdir()
        args=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0',
              '--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0',
              '--kernel-include-regex',f'sqtt_{case.name}','-d',str(out),'--',str(V/'bin/python'),str(P/'rdna3_multiwave_salu_length_padding_harness.py'),str(length),str(int(padded))]
        try: run=subprocess.run(args,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
        except subprocess.TimeoutExpired as ex:
          (out/'rocprof.stdout.log').write_text(str(ex.stdout or ''))
          w.writerow([length,int(padded),repeat,'','','','',json.dumps(want_abs),'',json.dumps(want_rel),'','TIMEOUT','TIMEOUT',str(out)]); fp.flush()
          print('TIMEOUT',case.name,repeat,flush=True); continue
        (out/'rocprof.stdout.log').write_text(run.stdout); paths=sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        if run.returncode or not paths:
          w.writerow([length,int(padded),repeat,'','','','',json.dumps(want_abs),'',json.dumps(want_rel),'','CAPTURE_ERROR','CAPTURE_ERROR',str(out)]); fp.flush()
          print('CAPTURE_ERROR',case.name,repeat,run.returncode,run.stdout[-200:],flush=True); continue
        decoded=[]
        for path in paths:
          raw=json.loads(path.read_text()); wave=raw.get('wave',{})
          if int(wave.get('simd',-1))!=0: continue
          ts=[int(x[0])+int(x[2]) for x in wave.get('instructions',[])]
          if not ts: continue
          m=re.search(r'se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)',path.name)
          if not m: continue
          se,simd,name_slot,filename_wave=map(int,m.groups())
          decoded.append({'path':str(path),'se':se,'simd':int(wave['simd']),'slot':int(wave.get('slot',name_slot)),
                          'wave_id':int(wave.get('id',filename_wave)),'ts':ts})
        if len(decoded)!=3:
          w.writerow([length,int(padded),repeat,'','','','',json.dumps(want_abs),json.dumps([d['slot'] for d in decoded]),json.dumps(want_rel),'','SLOT_MISMATCH','SLOT_MISMATCH',str(out)]); fp.flush()
          print('SLOT_MISMATCH',case.name,repeat,[d['slot'] for d in decoded],flush=True); continue
        base=min(d['ts'][0] for d in decoded)
        for d in decoded:
          slot=d['slot']; got_abs=[x-base for x in d['ts']]; got_rel=[x-d['ts'][0] for x in d['ts']]
          exp_abs,exp_rel=want_abs[slot],want_rel[slot]
          if len(got_abs)==len(exp_abs)+1: got_abs,got_rel=got_abs[:-1],got_rel[:-1]
          sa='MATCH' if got_abs==exp_abs else 'MISMATCH'; sr='MATCH' if got_rel==exp_rel else 'MISMATCH'
          w.writerow([length,int(padded),repeat,d['se'],d['simd'],slot,d['wave_id'],json.dumps(exp_abs),json.dumps(got_abs),json.dumps(exp_rel),json.dumps(got_rel),sa,sr,d['path']]); fp.flush()
        print('CAPTURED',case.name,repeat,[(d['slot'],d['wave_id']) for d in decoded],flush=True)
check_gpu()
