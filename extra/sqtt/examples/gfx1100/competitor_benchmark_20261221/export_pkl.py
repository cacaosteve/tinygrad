# Export the upstream extra/sqtt/examples/gfx1100/*.pkl hardware captures as model inputs plus decoded hardware waves.
# Run from a clean upstream tree (correct RDNA3 TS_DELTA_S8_W3 decode): cd <upstream> && PYTHONPATH=. python export_pkl.py <out.pkl>
import pathlib, pickle, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sqtt_waves import blob_waves
from tinygrad.renderer.amd.sqtt import decode, REG, INST, VALUINST, IMMEDIATE
from tinygrad.viz.serve import get_elf_section

EXAMPLES = pathlib.Path("extra/sqtt/examples/gfx1100")
# REG packets only record local size; the gemm example used a 32x32 grid, the others a single workgroup (as in PR #19862's tests).
GLOBAL = {"gemm": (32, 32, 1)}

def main():
  cases, hw = {}, {}
  for name in ("empty", "plus", "sync", "call", "gemm"):
    runs = [pickle.loads((EXAMPLES / f"profile_{name}_run_{r}.pkl").read_bytes()) for r in (0, 1)]
    for prg in (e for e in runs[0] if type(e).__name__ == "ProfileProgramEvent"):
      key = f"pkl_{name}:{prg.name}"
      per_run = []
      for evs in runs:
        sq = [e for e in evs if type(e).__name__ == "ProfileSQTTEvent" and e.kern == prg.tag and e.itrace]
        if not sq: break
        best = max(sq, key=lambda e: sum(isinstance(p, (INST, VALUINST, IMMEDIATE)) for p in decode(e.blob)))
        per_run.append(best)
      if len(per_run) != 2 or not any(isinstance(p, (INST, VALUINST, IMMEDIATE)) for p in decode(per_run[0].blob)): continue
      regs = {p.subop: p.val32 for p in decode(per_run[0].blob) if isinstance(p, REG) and p.hi_byte == 0x82}
      text = get_elf_section(prg.lib, ".text").content
      cases[key] = {"code": text, "global_size": GLOBAL.get(name, (1, 1, 1)), "local_size": (regs.get(7, 1), regs.get(8, 1), regs.get(9, 1)),
                    "rsrc1": regs.get(18, 0), "rsrc2": regs.get(19, 0x84), "vgpr_count": 16}
      hw[key] = [{"se": e.se, "waves": blob_waves(e.blob)} for e in per_run]
      print(key, cases[key]["local_size"], cases[key]["global_size"], f"rsrc1={cases[key]['rsrc1']:#x} rsrc2={cases[key]['rsrc2']:#x}",
            "hw waves", [len(h["waves"]) for h in hw[key]])
  pathlib.Path(sys.argv[1]).write_bytes(pickle.dumps({"cases": cases, "hw": hw}))

if __name__ == "__main__": main()
