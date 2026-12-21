import csv,hashlib,json,os,pathlib,re,subprocess,sys,time
import rocm_sdk
rocm_sdk.initialize_process()
P=pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34');V=P/'profiler-venv';L=V/'lib/python3.12/site-packages/_rocm_sdk_core/lib'
for soname,versioned in (('librocprofiler-sdk.so','librocprofiler-sdk.so.1'),('libhsa-amd-aqlprofile64.so','libhsa-amd-aqlprofile64.so.1'),('librocprof-trace-decoder.so','librocprof-trace-decoder.so.0.2')):
  if (L/versioned).exists() and not (L/soname).exists():(L/soname).symlink_to(versioned)
EXPECTED={'test/amd/test_sqtt_cycle.py':'7f9b5f590d95a94dd50b6e50160191d13d3c665097bdba8fff983d3ec25f5eb3','test/mockgpu/amd/emu.py':'b08320b997591098dc657f25323320a921de0b9d49423f214bbf7e2c6f23347a','test/mockgpu/amd/sqtt_enc.py':'70b35e67028cc4d1cf8dade3da32f12f1c06a20e4ee4be59ab19233048950f7a'}
ENV={**os.environ,'PYTHONPATH':f'{P}:/home/admin441766/tinygrad/venv/lib/python3.12/site-packages','LD_LIBRARY_PATH':f'{L}:{L/"rocprofiler-sdk"}','ROCM_PATH':str(V/'lib/python3.12/site-packages/_rocm_sdk_core'),'CACHELEVEL':'0','PARALLEL':'0','DEV':'MOCK+AMD:AMD','SQTT_SIMD_SEL':'0','SQTT_SA_SEL':'0','SQTT_WGP_SEL':'0'}
def check_gpu():
  found=[]
  for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*'):
    try:v=(d/'device/vendor').read_text().strip().lower();p=(d/'device/device').read_text().strip().lower();l=(d/'device/power_dpm_force_performance_level').read_text().strip()
    except OSError:continue
    if v=='0x1002' and p=='0x744c':found.append((d.name,l))
  if len(found)!=1 or found[0][1]!='auto':raise RuntimeError(f'expected RX 7900 XTX profile auto; got {found}; no setting changed')
  print(f'GPU={found[0][0]} 1002:744c profile=auto',flush=True)
if pathlib.Path(subprocess.check_output(['git','-C',str(P),'rev-parse','--show-toplevel'],text=True).strip()).resolve()!=P.resolve():raise RuntimeError('snapshot is not isolated git root')
if P.resolve()==pathlib.Path('/home/admin441766/tinygrad').resolve():raise RuntimeError('refusing canonical checkout')
for f,h in EXPECTED.items():
  if hashlib.sha256((P/f).read_bytes()).hexdigest()!=h:raise RuntimeError(f'{f} hash mismatch; abort')
check_gpu();outroot=P/'att-lds-multiop-latency-20261218';outroot.mkdir(exist_ok=True);summary=outroot/'summary.csv'
with summary.open('w',newline='') as fp:
  w=csv.writer(fp);w.writerow(['width','pair','repeat','se','simd','wave_slot','wave_id','first_store','second_store','wait','gap_store1_to_store2','gap_store2_to_wait','gap_store1_to_wait','att_times','output'])
  for repeat in (1,2):
    for width in (32,64,96,128):
      span=1<<(((width+31)//32)-1).bit_length();safe=span*4
      for label,a,b in [('conflict_conflict',128,128),('conflict_safe',128,safe),('safe_conflict',safe,128),('broadcast_broadcast',0,0)]:
        name=f'lds_multi_b{width}_{label}';out=outroot/f'{name}-n32-repeat{repeat}-{time.time_ns()}';out.mkdir()
        args=[str(V/'bin/rocprofv3'),'--log-level','warning','--att','--att-library-path',str(L),'--att-target-cu','0','--att-shader-engine-mask','0x3f','--att-simd-select','0','--att-buffer-size','16777216','--att-gpu-index','0','--kernel-include-regex',f'sqtt_{name}','-d',str(out),'--',str(V/'bin/python'),str(P/'rdna3_lds_multiop_harness.py'),str(width),str(a),str(b),label]
        try:r=subprocess.run(args,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
        except subprocess.TimeoutExpired as ex:
          (out/'rocprof.stdout.log').write_text(str(ex.stdout or ''));w.writerow([width,label,repeat,'','','','','','','','','','','TIMEOUT',str(out)]);fp.flush();print('TIMEOUT',name,repeat,flush=True);continue
        (out/'rocprof.stdout.log').write_text(r.stdout);files=sorted(out.glob('ui_output*/se*_sm0_sl*_wv*.json'))
        if r.returncode or len(files)!=1:
          w.writerow([width,label,repeat,'','','','','','','','','','','CAPTURE_ERROR',str(out)]);fp.flush();print('CAPTURE_ERROR',name,repeat,r.returncode,r.stdout[-200:],flush=True);continue
        raw=json.loads(files[0].read_text());wave=raw['wave'];times=[int(x[0])+int(x[2]) for x in wave.get('instructions',[])];base=times[0];times=[x-base for x in times]
        # First/second DS stores are instruction entries 11 and 14; S_WAITCNT is entry 15.
        if len(times)<16:raise RuntimeError(f'{name}: expected 16+ instruction events, got {len(times)}')
        t1,t2,tw=times[11],times[14],times[15]
        w.writerow([width,label,repeat,files[0].name.split('_')[0][2:],wave.get('simd'),wave.get('slot'),wave.get('id'),t1,t2,tw,t2-t1,tw-t2,tw-t1,json.dumps(times),str(files[0])]);fp.flush()
        print(name,repeat,'wave',wave.get('id'),'slot',wave.get('slot'),'store1',t1,'store2',t2,'wait',tw,'gaps',t2-t1,tw-t2,tw-t1,flush=True)
check_gpu()
