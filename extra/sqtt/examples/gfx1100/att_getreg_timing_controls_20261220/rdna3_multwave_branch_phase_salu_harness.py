import ctypes, pathlib, sys, rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
sys.path.insert(0, str(P))
from rdna3_multwave_getreg_field_controls_common import build_multwave_branch_phase_salu_case
from test.amd.test_sqtt_cycle import _asm_source
from tinygrad.runtime.support.compiler_amd import HIPCompiler

target, count, kind = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
position = sys.argv[4] if len(sys.argv) > 4 else 'before'
extra_getreg = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
case = build_multwave_branch_phase_salu_case(target, count, kind, position, extra_getreg)
code = HIPCompiler('gfx1100').compile(_asm_source(case)); image = ctypes.create_string_buffer(code)
hip = ctypes.CDLL(str(P / 'profiler-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7'))

def bind(name, args):
  fn = getattr(hip, name); fn.argtypes, fn.restype = args, ctypes.c_int; return fn

def check(rc, action):
  if rc: raise RuntimeError(f'{action} returned HIP status {rc}')

check(bind('hipInit', [ctypes.c_uint])(0), 'hipInit')
module = ctypes.c_void_p()
check(bind('hipModuleLoadData', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])(ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p)), 'module load')
function = ctypes.c_void_p()
check(bind('hipModuleGetFunction', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p])(ctypes.byref(function), module, ('sqtt_' + case.name).encode()), 'function lookup')
launch = bind('hipModuleLaunchKernel', [ctypes.c_void_p, *([ctypes.c_uint] * 7), ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)])
print(f'case={case.name} block=96 bytes={len(code)}', flush=True)
check(launch(function, 1, 1, 1, 96, 1, 1, 0, None, None, None), 'launch')
check(bind('hipDeviceSynchronize', [])(), 'device synchronize')
