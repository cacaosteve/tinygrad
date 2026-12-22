# Export every hardware-validated synthetic case (code bytes + launch shape) and its ATT issue vectors to cases.pkl.
# Run from the codex/rdna3-sqtt-emulator tree: PYTHONPATH=. python extra/sqtt/examples/gfx1100/competitor_benchmark_20261221/export_cases.py
import csv, json, pathlib, pickle, sys
HERE = pathlib.Path(__file__).resolve().parent
GFX = HERE.parent
CTRL, LDS = GFX / "att_getreg_timing_controls_20261220", GFX / "att_multiwave_lds_address_sweep_20261218"
sys.path[:0] = [str(CTRL), str(LDS)]
import rdna3_multwave_getreg_controls_common as c_base
import rdna3_multwave_getreg_field_controls_common as c_field
import rdna3_multwave_wave0_scalar_phase_common as c_phase
import rdna3_lds_wave_patterns_common as c_lds
import rdna3_getreg_controls_common as c_one

def field_72(r):
  # The original field-order capture placed the dependent SALU tail before the VALU block (verified from its code.json).
  fields, s, v = {"wave": c_field.WAVE_ID, "simd": c_field.SIMD_ID}, c_field.s, c_field.v
  body = [c_field.s_getreg_b32(s[i], fields[f]) for i, f in enumerate(r["order"].split("_"))]
  sc, vc = int(r["salu_count"]), int(r["valu_count"])
  body += [c_field.s_lshl_b32(s[1], s[1], 2) for _ in range(sc)] if r["salu_kind"] == "chain" else [c_field.s_mov_b32(s[10+i], i+7) for i in range(sc)]
  body += [c_field.s_or_b32(s[0], s[0], s[1]), c_field.s_lshl_b32(s[0], s[0], 12)]
  body += [c_field.v_mov_b32_e32(v[4+i], i+1) for i in range(vc)]
  body += [c_field.s_getreg_b32(s[3], c_field.WAVE_ID), c_field.s_cmpk_eq_i32(s[3], 0), c_field.s_mov_b32(s[4], 4), c_field.s_mov_b32(s[5], 128),
           c_field.s_cselect_b32(s[6], s[4], s[5]), c_field.v_mul_lo_u32(v[8], v[0], s[6]), c_field.v_add_nc_u32_e32(v[8], s[0], v[8]), c_field.s_endpgm()]
  guard = [c_field.s_getreg_b32(s[2], c_field.SIMD_ID), c_field.s_cmpk_eq_i32(s[2], 0), c_field.s_cbranch_scc0(simm16=sum(i.size() for i in body[:-1])//4)]
  return c_field.TraceCase(f"field72_{r['order']}_{r['salu_kind']}{sc}_v{vc}", guard + body, local_size=96, vgpr_count=16)

def lds_case(r):
  safe = {32: 4, 64: 8, 96: 16, 128: 16}[int(r["width"])]
  stride = {"safe": safe, "conflict": 128}
  w0, w1 = r["order"].split("_")
  return c_lds.build_case(int(r["width"]), stride[w0], stride[w1], r["order"])

D = CTRL / "hardware-captures-dependent-salu-20261220"
M = CTRL / "hardware-captures-minimal-branchpad-20261220"
I = lambda r, k: int(r[k])
SUITES = [
  ("lds_64", LDS / "hardware-captures-20261219-model-confirmed/summary.csv", lds_case),
  ("branch_delay_24", D / "att-multwave-getreg-branch-delay-controls-20261220-1797751981693494461/summary.csv",
   lambda r: c_field.build_wave_pad_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"))),
  ("dep_reg_12", D / "att-multwave-getreg-dependent-register-controls-20261220-1797754034961891409/summary.csv",
   lambda r: c_field.build_wave_pad_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"))),
  ("wavepad_orig_144", D / "att-multwave-getreg-wavepad-controls-20261220-1797749741984076817/summary.csv",
   lambda r: c_field.build_wave_pad_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"))),
  ("wavepad_dense_336", D / "att-multwave-getreg-wavepad-dense-controls-20261220-1797752604593699088/summary.csv",
   lambda r: c_field.build_wave_pad_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"))),
  ("salu_tail_264", D / "att-multwave-getreg-salu-tail-controls-20261220-1797753097818840253/summary.csv",
   lambda r: c_field.build_wave_pad_tail_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"), I(r, "tail_nops"))),
  ("pair_gap_96", D / "att-multwave-getreg-pair-gap-controls-20261220-1797748699957662347/summary.csv",
   lambda r: c_field.build_pair_gap_case(r["gap_kind"], I(r, "gap_count"))),
  ("pair_gap_ext_48", CTRL / "att-multwave-getreg-pair-gap-extension-1797888498001486915/summary.csv",
   lambda r: c_field.build_pair_gap_case(r["gap_kind"], I(r, "gap_count"))),
  ("wider_getreg_120", D / "att-multwave-getreg-controls-20261220-1797747270171755608/summary.csv",
   lambda r: c_base.build_case(I(r, "valu_count"), I(r, "salu_count"), r["salu_kind"])),
  ("field_72", D / "att-multwave-getreg-field-controls-20261220-1797747936273167414/summary.csv", field_72),
  ("postvalu_move2_v4_24", CTRL / "att-multwave-getreg-move2-valu4-postvalu-1797892394328792937/summary.csv",
   lambda r: c_field.build_case(r["order"], r["salu_kind"], I(r, "salu_count"), I(r, "valu_count"), r["sequence"], I(r, "guard_nops"))),
  ("sequence_48", D / "att-multwave-getreg-sequence-controls-20261220-1797748248237984287/summary.csv",
   lambda r: c_field.build_case(r["order"], r["salu_kind"], I(r, "salu_count"), I(r, "valu_count"), r["sequence"])),
  ("guard_24", D / "att-multwave-getreg-guard-controls-20261220-1797748479203210849/summary.csv",
   lambda r: c_field.build_case(r["order"], r["salu_kind"], I(r, "salu_count"), I(r, "valu_count"), r["sequence"], I(r, "guard_nops"))),
  ("branch_target_108", D / "att-multwave-branch-target-controls-20261220-1797754762005994640/summary.csv",
   lambda r: c_field.build_multwave_branch_target_case(I(r, "skip_count"), bool(I(r, "branch_taken")))),
  ("minimal_branchpad_468", M / "att-multwave-minimal-branchpad-controls-1797755658062788407/summary.csv",
   lambda r: c_field.build_multwave_minimal_branch_pad_case(I(r, "target_wave_id"), r["pad_kind"], I(r, "pad_count"))),
  ("uniform_branchpad_312", M / "att-multwave-uniform-branchpad-controls-1797756664888101365/summary.csv",
   lambda r: c_field.build_multwave_uniform_branch_pad_case(r["pad_kind"], I(r, "pad_count"))),
  ("branch_phase_salu_168", CTRL / "att-multwave-branch-phase-salu-controls-1797757506482283493/summary.csv",
   lambda r: c_field.build_multwave_branch_phase_salu_case(I(r, "target_wave_id"), I(r, "phase_nops"), r["salu_kind"])),
  ("branch_tail_salu_168", CTRL / "att-multwave-branch-tail-salu-controls-1797757781031370169/summary.csv",
   lambda r: c_field.build_multwave_branch_phase_salu_case(I(r, "target_wave_id"), I(r, "tail_nops"), r["salu_kind"], "after", False)),
  ("branch_getreg_salu_48", CTRL / "att-multwave-branch-getreg-salu-controls-1797758097226709623/summary.csv",
   lambda r: c_field.build_multwave_branch_phase_salu_case(I(r, "target_wave_id"), 1, r["salu_kind"], "after", bool(I(r, "extra_getreg")))),
  ("wave0_scalar_count_102", CTRL / "att-multwave-wave0-scalar-count-1797758994223158199/summary.csv",
   lambda r: c_field.build_multwave_wave0_scalar_count_case(I(r, "wave0_active_salu_count"))),
  ("wave0_scalar_phase_54", CTRL / "att-multwave-wave0-scalar-phase-1797888453409021895/summary.csv",
   lambda r: c_phase.build_multwave_wave0_scalar_phase_case(I(r, "prefix_nops"))),
]
ONE_WAVE = [D / "summary.csv", *D.glob("att-getreg-timing-controls-*/summary.csv")]
RSRC2_64K_LDS = 0x19c | (128 << 15)

def case_entry(case) -> dict:
  code = b"".join(i.to_bytes() for i in case.instructions)
  return {"code": code, "local_size": case.local_size, "global_size": 1, "vgpr_count": getattr(case, "vgpr_count", 16) or 16, "rsrc2": RSRC2_64K_LDS,
          "lds_store_pcs": [pc for pc, inst in zip(_pcs(case.instructions), case.instructions) if _name(inst).startswith("DS_STORE")],
          "wait_pcs": [pc for pc, inst in zip(_pcs(case.instructions), case.instructions) if _name(inst) == "S_WAITCNT"]}

def _name(inst) -> str: return getattr(getattr(inst, "op", None), "name", "")

def _pcs(insts):
  pc, out = 0, []
  for inst in insts: out.append(pc); pc += inst.size()
  return out

def main():
  cases, records = {}, []
  for suite, path, build in SUITES:
    rows = list(csv.DictReader(path.open()))
    ts_col = "att_absolute_issue_timestamps" if "att_absolute_issue_timestamps" in rows[0] else "absolute_issue_timestamps"
    for i in range(0, len(rows), 2):
      pair = sorted(rows[i:i+2], key=lambda r: int(r["slot"]))
      assert [int(r["slot"]) for r in pair] == [0, 1], (suite, i)
      case = build(pair[0])
      key = f"{suite}:{case.name}"
      cases.setdefault(key, case_entry(case))
      hw = [json.loads(r[ts_col])[:-1] for r in pair]  # drop the trailing S_ENDPGM timestamp
      for r, abs_ts in zip(pair, hw):
        records.append({"suite": suite, "case": key, "repeat": r.get("repeat", ""), "slot": int(r["slot"]), "wave_id": r.get("wave_id", ""),
                        "simd": r.get("simd", ""), "hw_abs": abs_ts, "hw_pair_base": min(h[0] for h in hw), "waves": 2})
  for path in ONE_WAVE:
    for r in csv.DictReader(path.open()):
      case = c_one.build_case(r["mode"])
      key = f"one_wave_81:{case.name}"
      cases.setdefault(key, case_entry(case))
      att = json.loads(r["att_vector"])
      records.append({"suite": "one_wave_81", "case": key, "repeat": r["repeat"], "slot": 0, "wave_id": r["wave_id"], "simd": r["simd"],
                      "hw_abs": att, "hw_pair_base": att[0], "waves": 1})
  out = HERE / "cases.pkl"
  out.write_bytes(pickle.dumps({"cases": cases, "records": records}))
  by_suite = {}
  for r in records: by_suite[r["suite"]] = by_suite.get(r["suite"], 0) + 1
  print(f"{len(cases)} unique cases, {len(records)} wave records -> {out}")
  for k, v in by_suite.items(): print(f"  {k}: {v}")

if __name__ == "__main__": main()
