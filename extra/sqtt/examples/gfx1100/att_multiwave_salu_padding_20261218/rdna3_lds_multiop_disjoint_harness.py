import ctypes,pathlib,sys,rocm_sdk
rocm_sdk.initialize_process();P=pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34');sys.path.insert(0,str(P))
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from test.amd.test_sqtt_cycle import TraceCase,s,v,_asm_source
from tinygrad.runtime.support.compiler_amd import HIPCompiler
width,first_stride,second_stride,label=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
store={32:(lambda:ds_store_b32(addr=v[8],data0=v[4])),64:(lambda:ds_store_b64(addr=v[8],data0=v[4:5])),96:(lambda:ds_store_b96(addr=v[8],data0=v[4:6])),128:(lambda:ds_store_b128(addr=v[8],data0=v[4:7]))}[width]
instructions=[s_getreg_b32(s[0],(4<<11)|23),s_getreg_b32(s[1],(1<<11)|(8<<6)|23),s_lshl_b32(s[1],s[1],2),s_or_b32(s[0],s[0],s[1]),s_lshl_b32(s[0],s[0],12),*[v_mov_b32_e32(v[i],i+1) for i in range(4,8)]]
instructions += [v_mul_lo_u32(v[8],v[0],first_stride),v_add_nc_u32_e32(v[8],s[0],v[8]),store()]
instructions += [s_add_u32(s[2],s[0],4096),v_mul_lo_u32(v[8],v[0],second_stride),v_add_nc_u32_e32(v[8],s[2],v[8]),store(),s_waitcnt(simm16=0),s_endpgm()]
name=f'lds_multi_disjoint_b{width}_{label}';case=TraceCase(name,instructions,local_size=32,vgpr_count=10);code=HIPCompiler('gfx1100').compile(_asm_source(case));image=ctypes.create_string_buffer(code);hip=ctypes.CDLL(str(P/'profiler-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7'))
def bind(n,a):f=getattr(hip,n);f.argtypes,f.restype=a,ctypes.c_int;return f
def check(rc,label):
  if rc:raise RuntimeError(f'{label}: HIP status {rc}')
init=bind('hipInit',[ctypes.c_uint]);load=bind('hipModuleLoadData',[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]);get=bind('hipModuleGetFunction',[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_char_p]);launch=bind('hipModuleLaunchKernel',[ctypes.c_void_p,*([ctypes.c_uint]*7),ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_void_p)]);sync=bind('hipDeviceSynchronize',[])
check(init(0),'hipInit');module=ctypes.c_void_p();check(load(ctypes.byref(module),ctypes.cast(image,ctypes.c_void_p)),'module load');function=ctypes.c_void_p();check(get(ctypes.byref(function),module,('sqtt_'+name).encode()),'function lookup');print(f'case={name} block=32 bytes={len(code)}',flush=True);check(launch(function,1,1,1,32,1,1,0,None,None,None),'launch');check(sync(),'synchronize')
