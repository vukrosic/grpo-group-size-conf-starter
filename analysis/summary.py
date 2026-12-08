"""Best pass rate per (start, group size) over the learning-rate sweep; writes runs/summary.json and prints the tables."""
import json, collections
rows = [json.loads(l) for l in open("runs/new.jsonl")]
rows = [r for r in rows if r["wall_s"] <= 10]
best = collections.defaultdict(lambda: (-1, None)); p0 = {}
for r in rows:
    if r["tag"].startswith("dec"): continue
    a = r["args"]; k = (a["sft"], a["G"]); p0[a["sft"]] = r["pass0"]
    if r["pass"] > best[k][0]: best[k] = (r["pass"], a["lr"])
out = {}
for s in (200, 300, 500, 1000):
    out[s] = {G: dict(pass_=best[(s, G)][0], lr=best[(s, G)][1]) for G in (2, 4, 8, 16, 32, 64)}
    top = max(v["pass_"] for v in out[s].values())
    print(f"start {s} pass0 {p0[s]:.3f}: " + "  ".join(f"G{G} {v['pass_']:.3f}@{v['lr']:g} ({v['pass_'] - top:+.3f})" for G, v in out[s].items()))
dec = {r["tag"]: r["pass"] for r in rows if r["tag"].startswith("dec")}
print(dec)
json.dump(dict(p0=p0, best={str(s): {str(G): v for G, v in d.items()} for s, d in out.items()}, decomposition=dec), open("runs/summary.json", "w"), indent=1)
