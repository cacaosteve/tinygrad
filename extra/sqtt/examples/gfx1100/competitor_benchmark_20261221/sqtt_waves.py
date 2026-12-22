# Tree-independent extraction of per-wave instruction issue times from an RDNA3 SQTT blob.
# Imported inside each model's own worktree so every blob is decoded by the decoder that matches its encoder.
from tinygrad.renderer.amd.sqtt import decode, LAYOUT_HEADER, WAVESTART, WAVEEND, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK

def blob_waves(blob:bytes) -> list[dict]:
  """Selected-SIMD waves in start order: {"slot", "start", "end", "times", "kinds"}; instruction issue events only."""
  simd_sel, active, done = None, {}, []
  def add(slot:int, t:int, kind:str):
    if slot in active: active[slot]["times"].append(t); active[slot]["kinds"].append(kind)
  for pkt in decode(blob):
    if isinstance(pkt, LAYOUT_HEADER): simd_sel = getattr(pkt, "simd", 0)
    elif isinstance(pkt, WAVESTART):
      if simd_sel is not None and pkt.simd != simd_sel: continue
      if pkt.wave in active: done.append(active.pop(pkt.wave))
      active[pkt.wave] = {"slot": pkt.wave, "start": pkt._time, "end": None, "times": [], "kinds": []}
    elif isinstance(pkt, WAVEEND):
      if (simd_sel is not None and pkt.simd != simd_sel) or pkt.wave not in active: continue
      w = active.pop(pkt.wave); w["end"] = pkt._time; done.append(w)
    elif isinstance(pkt, INST):
      if not pkt.op.name.startswith("OTHER_"): add(pkt.wave, pkt._time, f"INST:{pkt.op.name}")
    elif isinstance(pkt, (VALUINST, IMMEDIATE)): add(pkt.wave, pkt._time, type(pkt).__name__)
    elif isinstance(pkt, IMMEDIATE_MASK):
      for slot in range(16):
        if pkt.mask & (1 << slot): add(slot, pkt._time, "IMMEDIATE")
  done.extend(active.values())
  return sorted(done, key=lambda w: (w["start"], w["slot"]))
