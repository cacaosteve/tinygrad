# Launch one recorded tinygrad kernel through HIP (for rocprofv3 --att). Usage: python remote_real_harness.py real_kernels.pkl <index>
import ctypes, pathlib, pickle, struct, sys, rocm_sdk
rocm_sdk.initialize_process()
P = pathlib.Path('/tmp/rdna3-sqtt-validation-20261217-227c06c34')
k = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())[int(sys.argv[2])]
hip = ctypes.CDLL(str(P / 'profiler-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7'))
def bind(name, args): fn = getattr(hip, name); fn.argtypes, fn.restype = args, ctypes.c_int; return fn
def check(rc, action):
  if rc: raise RuntimeError(f'{action} returned HIP status {rc}')
init, malloc = bind('hipInit', [ctypes.c_uint]), bind('hipMalloc', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])
memset = bind('hipMemset', [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t])
load = bind('hipModuleLoadData', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
getfn = bind('hipModuleGetFunction', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p])
launch = bind('hipModuleLaunchKernel', [ctypes.c_void_p, *([ctypes.c_uint] * 7), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_void_p)])
sync = bind('hipDeviceSynchronize', [])
check(init(0), 'hipInit')
ptrs = []
for sz in k['buf_sizes']:
  p = ctypes.c_void_p(); check(malloc(ctypes.byref(p), max(sz, 4) * 4), 'hipMalloc'); check(memset(p, 0x3c, max(sz, 4) * 4), 'hipMemset'); ptrs.append(p.value)
args = b''.join(struct.pack('<Q', p) for p in ptrs) + b''.join(struct.pack('<I', v) for v in k['vals'])
args = args.ljust(max(k['kernarg_size'], len(args)), b'\0')
arg_buf, arg_size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(arg_buf), 2, ctypes.addressof(arg_size), 3)
image = ctypes.create_string_buffer(k['lib']); module, function = ctypes.c_void_p(), ctypes.c_void_p()
check(load(ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p)), 'module load')
check(getfn(ctypes.byref(function), module, k['name'].encode()), 'function lookup')
print(f"kernel={k['name']} global={k['global_size']} local={k['local_size']}", flush=True)
check(launch(function, *k['global_size'], *k['local_size'], 0, None, None, extra), 'launch'); check(sync(), 'device synchronize')
