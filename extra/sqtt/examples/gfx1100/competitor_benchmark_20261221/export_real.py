# Convert the rocprofv3 ATT real-kernel captures (att_real_kernels_20261221) into the score_pkl.py input format.
#   cd tinygrad2 && PYTHONPATH=. python export_real.py <out.pkl> [capture dir, default att_real_kernels_20261221]
import pathlib, pickle, sys
from tinygrad.viz.serve import get_elf_section

SRC = pathlib.Path(__file__).resolve().parent.parent / "att_real_kernels_20261221"

def main():
  src = SRC.parent / sys.argv[2] if len(sys.argv) > 2 else SRC
  kernels, captures = pickle.loads((src / "real_kernels.pkl").read_bytes()), pickle.loads((src / "real_captures.pkl").read_bytes())
  cases, hw = {}, {}
  for i, k in enumerate(kernels):
    key = f"real_{k['tag']}:{k['name']}"
    if key in cases: key += f"#{i}"
    cases[key] = {"code": get_elf_section(k["lib"], ".text").content, "global_size": k["global_size"], "local_size": k["local_size"],
                  "rsrc1": k["rsrc1"], "rsrc2": k["rsrc2"], "vgpr_count": 8 * ((k["rsrc1"] & 0x3f) + 1)}
    # ATT per-wave issue times include the trailing s_endpgm, which the SQTT decoders in every model tree do not report as an issue
    hw[key] = [{"repeat": c["repeat"], "waves": sorted(({"slot": w["slot"], "start": w["times"][0], "times": w["times"][:-1], "file": w["file"]}
                                                         for w in c["waves"] if len(w["times"]) > 1), key=lambda w: w["start"])}
               for c in captures if c["index"] == i]
    print(key, k["global_size"], k["local_size"], "hw waves", [len(r["waves"]) for r in hw[key]])
  pathlib.Path(sys.argv[1]).write_bytes(pickle.dumps({"cases": cases, "hw": hw}))

if __name__ == "__main__": main()
