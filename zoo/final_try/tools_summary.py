"""Table of all screening runs: validation R² of the averaged members (and per session), sorted."""
import json, glob, os
rows = []
for f in glob.glob("runs/*/result.json"):
    r = json.load(open(f)); v = r["final"]["val"]; a = r["args"]
    rows.append((v.get("ens_mean", float("nan")), os.path.basename(os.path.dirname(f)), v.get("ens", []), a["steps"], round(r["train_seconds"])))
for m, tag, e, st, sec in sorted(rows, reverse=True):
    print(f"{tag:22s} steps {st:5d}  val ens {m:.4f}  ({' '.join(f'{x:.3f}' for x in e)})  {sec}s")
