# Score each model against real hardware captures (the upstream gfx1100 *.pkl profiles or the ATT real-kernel captures).
#   python score_pkl.py <cases.pkl> <out.csv> label=results.pkl [label=results.pkl ...]
# Waves are paired in start order ("paired"), and separately each hardware wave is matched to the model wave with the most equal
# issue-to-issue gaps ("best"). "hw_repeat" scores every later capture repeat against repeat 0: the hardware repeatability ceiling.
import csv, pathlib, pickle, sys
HERE = pathlib.Path(__file__).resolve().parent

def rel(v:list[int]) -> list[int]: return [t - v[0] for t in v]
def gaps(v:list[int]) -> list[int]: return [b - a for a, b in zip(v, v[1:])]
def gap_eq(h:list[int], m:list[int]) -> int: return sum(a == b for a, b in zip(gaps(h), gaps(m)))

def score(hw_waves:list[dict], model_waves:list[dict]) -> dict:
  hw_t, mo_t = [w["times"] for w in hw_waves if w["times"]], [w["times"] for w in model_waves if w["times"]]
  pairs = list(zip(hw_t, mo_t))
  total = sum(len(h) - 1 for h in hw_t)
  return {"hw_waves": len(hw_t), "model_waves": len(mo_t), "first_wave_exact": bool(pairs) and rel(pairs[0][0]) == rel(pairs[0][1]),
          "paired_exact": sum(rel(h) == rel(m) for h, m in pairs), "paired_gap_matches": sum(gap_eq(h, m) for h, m in pairs),
          "paired_gaps": sum(len(h) - 1 for h, _ in pairs),
          "best_exact": sum(any(rel(h) == rel(m) for m in mo_t) for h in hw_t),
          "best_gap_matches": sum(max((gap_eq(h, m) for m in mo_t), default=0) for h in hw_t), "hw_gaps": total,
          "same_len": sum(any(len(m) == len(h) for m in mo_t) for h in hw_t)}

FIELDS = ["model", "case", "run", "hw_waves", "model_waves", "first_wave_exact", "paired_exact", "paired_gap_matches", "paired_gaps",
          "best_exact", "best_gap_matches", "hw_gaps", "same_len", "error"]

def main():
  data = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())
  results = {label: pickle.loads(pathlib.Path(p).read_bytes()) for label, p in (a.split("=", 1) for a in sys.argv[3:])}
  rows = []
  for case, hw_runs in data["hw"].items():
    for run, hw in enumerate(hw_runs):
      if run > 0: rows.append({"model": "hw_repeat", "case": case, "run": run, "error": "", **score(hw["waves"], hw_runs[0]["waves"])})
      for label, res in results.items():
        r = res.get(case, {"error": "case not run"})
        if "error" in r: rows.append({"model": label, "case": case, "run": run, "error": r["error"][:160]}); continue
        rows.append({"model": label, "case": case, "run": run, "error": "", **score(hw["waves"], r["waves"])})
  with (HERE / sys.argv[2]).open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
  def pct(a, b): return f"{a}/{b} = {100 * a / max(1, b):.1f}%"
  for label in ["hw_repeat", *results]:
    rs = [r for r in rows if r["model"] == label]
    s = lambda k: sum(r.get(k, 0) for r in rs)  # noqa: E731
    print(f"{label:10s} paired gap {pct(s('paired_gap_matches'), s('paired_gaps'))}  best gap {pct(s('best_gap_matches'), s('hw_gaps'))}  "
          f"first-wave exact {sum(bool(r.get('first_wave_exact')) for r in rs)}/{len(rs)}  best exact {s('best_exact')}/{s('hw_waves')}  "
          f"errors {sum(bool(r['error']) for r in rs)}")
    for case in data["hw"]:
      cr = [r for r in rs if r["case"] == case]
      if not cr: continue
      if all(r["error"] for r in cr): print(f"   {case:40s} ERROR {cr[0]['error']}"); continue
      t = lambda k: sum(r.get(k, 0) for r in cr)  # noqa: E731
      print(f"   {case:40s} waves hw {cr[0].get('hw_waves')} model {cr[0].get('model_waves')}  paired gap {pct(t('paired_gap_matches'), t('paired_gaps'))}"
            f"  best gap {pct(t('best_gap_matches'), t('hw_gaps'))}  same-len {t('same_len')}/{t('hw_waves')}")

if __name__ == "__main__": main()
