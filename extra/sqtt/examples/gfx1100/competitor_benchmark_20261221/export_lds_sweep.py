# Convert the rocprofv3 ATT LDS controls into the score_pkl.py input format: lds_sweep = 2/3/4/8 waves (rules derived here),
# lds_heldout = 5/6/16 waves, lds_smem = SMEM-prefixed 2/4/8 waves, lds512/lds4096 = 2/4 waves with a smaller group segment.
#   cd tinygrad2 && PYTHONPATH=.:extra/sqtt/examples/gfx1100/competitor_benchmark_20261221 python export_lds_sweep.py <out.pkl> [heldout]
import pathlib, pickle, sys
from rdna3_lds_contention_common import build_case
from export_cases import RSRC2_64K_LDS

ROOT = pathlib.Path(__file__).resolve().parent.parent
SWEEPS = {"lds_sweep": ROOT / "att_lds_contention_20261221", "lds_heldout": ROOT / "att_lds_contention_heldout_20261221",
          "lds_smem": ROOT / "att_lds_contention_smem_20261221", "lds512": ROOT / "att_lds_contention_lds512_20261221",
          "lds4096": ROOT / "att_lds_contention_lds4096_20261221"}
# held-out post-SMEM controls captured 2026-12-22 (SIMD0): 2..16 waves, b64 stores, two SMEM loads, an unrelated SALU before SMEM
HELDOUT_SWEEPS = {"smem2": ROOT / "att_lds_contention_smem2_20261222"}
GROUP_SEGMENT_RSRC2 = {"lds512": 0x19c | (1 << 15), "lds4096": 0x19c | (8 << 15)}

def main():
  cases, hw = {}, {}
  for tag, src in (HELDOUT_SWEEPS if len(sys.argv) > 2 and sys.argv[2] == "heldout" else SWEEPS).items():
    for name, runs in pickle.loads((src / "lds_contention_captures.pkl").read_bytes()).items():
      kind, waves = name.removeprefix("lds_contention_").rsplit("_w", 1)
      case, key = build_case(kind, int(waves)), f"{tag}:{name}"
      cases[key] = {"code": b"".join(i.to_bytes() for i in case.instructions), "global_size": (1, 1, 1), "local_size": (case.local_size, 1, 1),
                    "rsrc2": GROUP_SEGMENT_RSRC2.get(tag, RSRC2_64K_LDS), "vgpr_count": 16}
      # ATT per-wave issue times include the trailing s_endpgm, which the SQTT decoders do not report as an issue
      hw[key] = [{"repeat": r["repeat"], "waves": [{"slot": w["slot"], "start": w["times"][0], "times": w["times"][:-1]} for w in r["waves"]]}
                 for r in runs]
  pathlib.Path(sys.argv[1]).write_bytes(pickle.dumps({"cases": cases, "hw": hw}))
  print(len(cases), "cases")

if __name__ == "__main__": main()
