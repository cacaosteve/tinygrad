import csv, ctypes, hashlib, json, os, pathlib, re, subprocess, sys, time
import rocm_sdk
rocm_sdk.initialize_process()
P=pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34'); V=P/'profiler-venv'; L=V/'lib/python3.12/site-packages/_rocm_sdk_core/lib'
for soname,versioned in (('librocprofiler-sdk.so','librocprofiler-sdk.so.1'),('libhsa-amd-aqlprofile64.so','libhsa-amd-aqlprofile64.so.1'),('librocprof-trace-decoder.so','librocprof-trace-decoder.so.0.2')):
  if (L/versioned).exists() and not (L/soname).exists(): (L/soname).symlink_to(versioned)
EXPECTED={'test/amd/test_sqtt_cycle.py':'7f9b5f590d95a94dd50b6e50160191d13d3c665097bdba8fff983d3ec25f5eb3','test/mockgpu/amd/emu.py':'b08320b997591098dc657f25323320a921de0b9d49423f214bbf7e2c6f23347a','test/mockgpu/amd/sqtt_enc.py':'70b35e67028cc4d1cf8dade3da32f12f1c06a20e4ee4be59ab19233048950f7a'}
ENV={**os.environ,'PYTHONPATH':f'{P}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages','LD_LIBRARY_PATH':f'{L}:{L/"rocprofiler-sdk"}','ROCM_PATH':str(V/'lib/python3.12/site-packages/_rocm_sdk_core'),'CACHELEVEL':'0','PARALLEL':'0','DEV':'MOCK+AMD:AMD','SQTT_SIMD_SEL':'0','SQTT_SA_SEL':'0','SQTT_WGP_SEL':'0'}
sys.path.insert(0,str(P))
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase, s, v, normalize_mock_trace, _timed_events
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context
STORE={32:(4,lambda:ds_store_b32(addr=v[8],data0=v[4])),64:(8,lambda:ds_store_b64(addr=v[8],data0=v[4:5])),96:(12,lambda:ds_store_b96(addr=v[8],data0=v[4:6])),128:(16,lambda:ds_store_b128(addr=v[8],data0=v[4:7]))}
def make_case(width,stride):
  size,store=STORE[width]
  body=[s_getreg_b32(s[0],(4<<11)|23),s_getreg_b32(s[1],(1<<11)|(8<<6)|23),s_lshl_b32(s[1],s[1],2),s_or_b32(s[0],s[0],s[1]),s_lshl_b32(s[0],s[0],12),
        *[v_mov_b32_e32(v[i],i+1) for i in range(4,8)],v_mul_lo_u32(v[8],v[0],stride),v_add_nc_u32_e32(v[8],s[0],v[8]),store(),s_waitcnt(simm16=0),s_endpgm()]
  return TraceCase(f'lds_store_b{width}_stride{stride}',body,local_size=32,vgpr_count=10)
def check_gpu():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try: vendor=(d/'device/vendor').read_text().strip().lower(); product=(d/'device/device').read_text().strip().lower(); level=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError: continue
    if vendor=='0x1002' and product=='0x744c':found.append((d.name,level))
  if len(found)!=1 or found[0][1]!='auto':raise RuntimeError(f'expected one RX 7900 XTX with profile auto, found {found}; no setting changed')
  print(f'GPU={found[0][0]} 1002:744c profile=auto',flush=True)
def model(case):
  code=b''.join(i.to_bytes() for i in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1):run_asm(ctypes.addressof(buf),len(code),1,1,1,32,1,1,0,rsrc2=0x19c|(128<<15))
  ev=_timed_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions)); times=[x.time for x in ev if x.wave==0 and x.kind in {'INST','VALUINST','IMMEDIATE'}]
  return times
if pathlib.Path(subprocess.check_output(['git','-C',str(P),'rev-parse','--show-toplevel'],text=True).strip()).resolve()!=P.resolve():raise RuntimeError('isolated snapshot is not git root')
if P.resolve()==pathlib.Path('/home/admin441766/tinygrad').resolve():raise RuntimeError('refusing canonical checkout')
for f,h in EXPECTED.items():
  if hashlib.sha256((P/f).read_bytes()).hexdigest()!=h:raise RuntimeError(f'{f} hash mismatch; aborting')
check_gpu(); outroot=P/'att-lds-store-stride-sweep-20261218';outroot.mkdir(exist_ok=True);summary=outroot/'summary.csv'
with summary.open('w',newline='') as fp:
  w=csv.writer(fp);w.writerow(['width','stride_bytes','repeat','model_store_to_wait','att_store_to_wait','model_absolute_cycles','att_absolute_cycles','status','output'])
  for repeat in (1,2):
    for width in (32,64,96,128):
      for stride in (0,4,8,12,16,24,32,64,96,128):
        case=make_case(width,stride);want=model(case);out=outroot/f'{case.name}-n32-repeat{repeat}-{time.time_ns()}';out.mkdir()
        args=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0','--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0','--kernel-include-regex',f'sqtt_{case.name}','-d',str(out),'--',str(V/'bin/python'),str(P/'rdna3_lds_store_stride_sweep_harness.py'),str(width),str(stride)]
        try:run=subprocess.run(args,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
        except subprocess.TimeoutExpired as ex:
          (out/'rocprof.stdout.log').write_text(str(ex.stdout or ''));w.writerow([width,stride,repeat,want[-2:],'','', '', 'TIMEOUT',str(out)]);fp.flush();print('TIMEOUT',case.name,repeat,flush=True);continue
        (out/'rocprof.stdout.log').write_text(run.stdout);paths=sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        if run.returncode or len(paths)!=1:
          w.writerow([width,stride,repeat,json.dumps(want[-2:]),'',json.dumps(want),'','CAPTURE_ERROR',str(out)]);fp.flush();print('CAPTURE_ERROR',case.name,repeat,run.returncode,run.stdout[-200:],flush=True);continue
        raw=json.loads(paths[0].read_text());wave=raw.get('wave',{});got=[int(x[0])+int(x[2]) for x in wave.get('instructions',[])];
        # ATT emits an additional s_endpgm point which the model omits.
        if len(got)==len(want)+1:got=got[:-1]
        if len(got)!=len(want):
          w.writerow([width,stride,repeat,json.dumps(want[-2:]),json.dumps(got[-2:]),json.dumps(want),json.dumps(got),'LENGTH_MISMATCH',str(paths[0])]);fp.flush();continue
        mg=want[-1]-want[-2];ag=got[-1]-got[-2];status='MATCH' if got==want else 'MISMATCH'
        w.writerow([width,stride,repeat,mg,ag,json.dumps(want),json.dumps(got),status,str(paths[0])]);fp.flush()
        print(status,case.name,repeat,'wave',wave.get('id'),'slot',wave.get('slot'),'model_gap',mg,'ATT_gap',ag,flush=True)
check_gpu()
