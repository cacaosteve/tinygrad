import ctypes, pathlib, sys, rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
sys.path.insert(0, str(P))
from tinygrad.runtime.autogen.amd.rdna3.ins import s_add_u32, s_endpgm, s_mov_b32, s_nop
from test.amd.test_sqtt_cycle import TraceCase, _asm_source, s
from tinygrad.runtime.support.compiler_amd import HIPCompiler

case_name = sys.argv[1]
padded = case_name.endswith('nop0')
instructions = [s_mov_b32(s[0], 1)]
for i in range(6):
  instructions.append(s_add_u32(s[0], s[0], 1))
  if padded and i < 5: instructions.append(s_nop(simm16=0))
instructions.append(s_endpgm())
case = TraceCase(case_name, instructions, local_size=160)
code = HIPCompiler('gfx1100').compile(_asm_source(case))
image = ctypes.create_string_buffer(code)
hip = ctypes.CDLL(str(P / 'profiler-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7'))
def bind(name, args):
  fn = getattr(hip, name); fn.argtypes, fn.restype = args, ctypes.c_int; return fn
def check(rc, action):
  if rc: raise RuntimeError(f'{action} returned HIP status {rc}')
init = bind('hipInit', [ctypes.c_uint])
load = bind('hipModuleLoadData', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
getfn = bind('hipModuleGetFunction', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p])
launch = bind('hipModuleLaunchKernel', [ctypes.c_void_p, *([ctypes.c_uint] * 7), ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)])
sync = bind('hipDeviceSynchronize', [])
check(init(0), 'hipInit')
module = ctypes.c_void_p()
check(load(ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p)), 'module load')
function = ctypes.c_void_p()
check(getfn(ctypes.byref(function), module, ('sqtt_' + case.name).encode()), 'function lookup')
print(f'case={case.name} block=160 bytes={len(code)}', flush=True)
check(launch(function, 1, 1, 1, 160, 1, 1, 0, None, None, None), 'launch')
check(sync(), 'device synchronize')
