import csv, ctypes, json, pathlib
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from rdna3_lds_wave_patterns_common import build_case
from test.amd.test_sqtt_cycle import _instruction_events, normalize_mock_trace
from test.mockgpu.amd.emu import run_asm, sqtt_traces
from tinygrad.helpers import Context

ROOT = pathlib.Path(__file__).parent
INPUT = ROOT / 'hardware-captures-20261219-model-confirmed/current_local_model_comparison.csv'
OUTPUT = ROOT / 'hardware-captures-20261219-model-confirmed/global_issue_alignment_comparison.csv'

def model_vectors(case):
  code=b''.join(inst.to_bytes() for inst in case.instructions); buf=(ctypes.c_char*len(code))(*code); sqtt_traces.clear()
  with Context(PROFILE=1): run_asm(ctypes.addressof(buf),len(code),1,1,1,96,1,1,0,rsrc2=0x19c|(128<<15))
  events=_instruction_events(normalize_mock_trace(sqtt_traces.pop(),case.instructions)); ret={}
  for slot in (0,1): ret[slot]=[e.time for e in events if e.wave==slot]
  return ret

rows=list(csv.DictReader(INPUT.open())); groups={}
for row in rows: groups.setdefault((row['width'],row['order'],row['repeat']),[]).append(row)
out=[]
for (width,order,repeat), pair in sorted(groups.items()):
  safe={32:4,64:8,96:16,128:16}[int(width)]; stride={'safe':safe,'conflict':128}
  wave0,wave1=order.split('_'); case=build_case(int(width),stride[wave0],stride[wave1],order)
  model=model_vectors(case); model_base=min(v[0] for v in model.values())
  actual={int(r['slot']):json.loads(r['att_absolute_issue_timestamps']) for r in pair}
  att_base=min(v[0] for v in actual.values())
  for r in pair:
    slot=int(r['slot']); mv=[x-model_base for x in model[slot]]; av=[x-att_base for x in actual[slot]]
    if len(av)==len(mv)+1: av=av[:-1]
    if len(av)!=len(mv): raise RuntimeError(f'{width}/{order}/{repeat}/slot{slot}: model/ATT event counts {len(mv)}/{len(av)}')
    first=next((i for i,(x,y) in enumerate(zip(mv,av)) if x!=y),'')
    out.append({**{k:r[k] for k in ('width','order','repeat','simd','slot','wave_id')},
      'per_wave_rebased_match':r['full_vector_match'], 'global_issue_vector_match':first == '', 'first_global_mismatch_index':first,
      'model_first_issue_global':mv[0], 'att_first_issue_global':av[0],
      'model_global_issue_vector':json.dumps(mv), 'att_global_issue_vector':json.dumps(av),
      'att_absolute_issue_timestamps':r['att_absolute_issue_timestamps'], 'raw_att_files':r['raw_att_files'], 'att_wave_file':r['att_wave_file']})
with OUTPUT.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
print(f'Wrote {len(out)} records to {OUTPUT}')
print('Per-wave normalized matches:',sum(r['per_wave_rebased_match']=='True' for r in out),'/',len(out))
print('Global issue-vector matches:',sum(r['global_issue_vector_match'] for r in out),'/',len(out))
