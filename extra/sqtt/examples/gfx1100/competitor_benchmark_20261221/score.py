# Score each model's decoded per-wave issue times against the exported ATT vectors.
#   python score.py <cases.pkl> label=results.pkl [label=results.pkl ...]
# Writes synthetic_records.csv (every wave record x model) and synthetic_summary.csv (suite x model counts) next to this file.
import csv, json, pathlib, pickle, sys
HERE = pathlib.Path(__file__).resolve().parent

def gaps(v:list[int]) -> list[int]: return [b - a for a, b in zip(v, v[1:])]

def model_vectors(res:dict, waves:int) -> tuple[list[list[int]]|None, str]:
  if "error" in res: return None, res["error"]
  ws = [w for w in res["waves"] if w["times"]][:waves]
  if len(ws) < waves: return None, f"only {len(ws)} traced waves"
  return [w["times"] for w in ws], ""

def score_record(rec:dict, vecs:list[list[int]]|None) -> dict:
  hw = rec["hw_abs"]
  hw_pw, hw_gl = [t - hw[0] for t in hw], [t - rec["hw_pair_base"] for t in hw]
  out = {"hw_per_wave": hw_pw, "hw_global": hw_gl if rec["waves"] == 2 else None}
  if vecs is None:
    return {**out, "per_wave": None, "global": None, "per_wave_match": False, "global_match": False, "gap_matches": 0, "gaps": len(hw) - 1,
            "store_wait_match": False, "any_slot": False, "same_len": False}
  any_slot = any([t - v[0] for t in v] == hw_pw for v in vecs)
  mv = vecs[rec["slot"]]
  base = min(v[0] for v in vecs)
  pw, gl = [t - mv[0] for t in mv], [t - base for t in mv]
  hg, mg = gaps(hw), gaps(mv)
  gap_matches = sum(a == b for a, b in zip(hg, mg)) if len(hg) == len(mg) else 0
  store_wait = rec["suite"] == "lds_64" and len(mv) >= 2 and len(hw) >= 2 and mv[-1] - mv[-2] == hw[-1] - hw[-2] and len(mv) == len(hw)
  return {**out, "per_wave": pw, "global": gl if rec["waves"] == 2 else None, "per_wave_match": pw == hw_pw,
          "global_match": rec["waves"] == 2 and gl == hw_gl, "gap_matches": gap_matches, "gaps": len(hg), "store_wait_match": store_wait,
          "any_slot": any_slot, "same_len": len(mv) == len(hw)}

def main():
  data = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())
  models = dict(arg.split("=", 1) for arg in sys.argv[2:])
  results = {label: pickle.loads(pathlib.Path(p).read_bytes()) for label, p in models.items()}
  rows, summary = [], {}
  for rec in data["records"]:
    row = {k: rec[k] for k in ("suite", "case", "repeat", "slot", "wave_id", "simd")}
    for label, res in results.items():
      vecs, err = model_vectors(res.get(rec["case"], {"error": "case not run"}), rec["waves"])
      s = score_record(rec, vecs)
      row.setdefault("hw_per_wave", json.dumps(s["hw_per_wave"])); row.setdefault("hw_global", json.dumps(s["hw_global"]))
      row.update({f"{label}_per_wave": json.dumps(s["per_wave"]), f"{label}_global": json.dumps(s["global"]),
                  f"{label}_per_wave_match": s["per_wave_match"], f"{label}_global_match": s["global_match"], f"{label}_error": err})
      agg = summary.setdefault((rec["suite"], label), {"records": 0, "per_wave": 0, "global": 0, "gap_matches": 0, "gaps": 0, "store_wait": 0, "errors": 0, "any_slot": 0, "same_len": 0})
      agg["records"] += 1; agg["per_wave"] += s["per_wave_match"]; agg["global"] += s["global_match"]
      agg["gap_matches"] += s["gap_matches"]; agg["gaps"] += s["gaps"]; agg["store_wait"] += s["store_wait_match"]; agg["errors"] += bool(err)
      agg["any_slot"] += s["any_slot"]; agg["same_len"] += s["same_len"]
    rows.append(row)
  with (HERE / "synthetic_records.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
  suites = list(dict.fromkeys(rec["suite"] for rec in data["records"]))
  summary_rows = []
  for label in results:
    tot = {"records": 0, "per_wave": 0, "global": 0, "gap_matches": 0, "gaps": 0, "errors": 0, "any_slot": 0, "same_len": 0}
    for suite in suites:
      a = summary[(suite, label)]
      summary_rows.append({"model": label, "suite": suite, **a})
      if suite != "one_wave_81":
        for k in tot: tot[k] += a[k]
    summary_rows.append({"model": label, "suite": "TOTAL_two_wave_21", **tot, "store_wait": ""})
  with (HERE / "synthetic_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "suite", "records", "per_wave", "global", "gap_matches", "gaps", "store_wait", "errors", "any_slot", "same_len"])
    w.writeheader(); w.writerows(summary_rows)
  print(f"{'suite':24s}" + "".join(f"{label:>22s}" for label in results))
  for suite in suites + ["TOTAL_two_wave_21"]:
    line = f"{suite:24s}"
    for label in results:
      a = next(r for r in summary_rows if r["model"] == label and r["suite"] == suite)
      cell = f"{a['per_wave']}/{a['global']}/{a['records']}" if suite != "one_wave_81" else f"{a['per_wave']}/{a['records']}"
      if suite == "lds_64": cell += f" sw{a['store_wait']}"
      line += f"{cell:>22s}"
    print(line)
  print("cells: per-wave exact / shared-origin exact / records  (lds: sw = store-to-wait gap matches)")
  for label in results:
    a = next(r for r in summary_rows if r["model"] == label and r["suite"] == "TOTAL_two_wave_21")
    print(f"{label}: issue-gap exact {a['gap_matches']}/{a['gaps']} = {100 * a['gap_matches'] / max(1, a['gaps']):.1f}%, errors {a['errors']}, slot-agnostic per-wave exact {a['any_slot']}, same-length vectors {a['same_len']}")

if __name__ == "__main__": main()
