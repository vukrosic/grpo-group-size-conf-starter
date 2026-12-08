"""Figures 1-2 from runs/new.jsonl and runs/summary.json."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = json.load(open("runs/summary.json")); rows = [json.loads(l) for l in open("runs/new.jsonl")]
Gs = [2, 4, 8, 16, 32, 64]; C = {"200": "#9aa7b8", "300": "#e67e22", "500": "#1f5fa8", "1000": "#1e8449"}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
ax = axs[0]
for s, c in C.items():
    p0 = S["p0"][s]; ys = [S["best"][s][str(G)]["pass_"] - p0 for G in Gs]
    ax.plot(Gs, ys, "o-", c=c, label=f"start pass rate {p0:.2f}")
ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels(Gs); ax.axhline(0, c="k", lw=0.5)
ax.set_xlabel("samples per prompt G (prompts per step = 128 / G)"); ax.set_ylabel("pass-rate gain from RL\n(best learning rate per point)")
ax.set_title("(a) fixed 128 samples per step, 100 steps", fontsize=10); ax.legend(fontsize=7.5)
ax = axs[1]; cm = plt.get_cmap("viridis")
for i, G in enumerate(Gs):
    pts = sorted((r["args"]["lr"], r["pass"]) for r in rows if not r["tag"].startswith("dec") and r["args"]["sft"] == 500 and r["args"]["G"] == G)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", c=cm(i / 5), label=f"G = {G}")
ax.axhline(S["p0"]["500"], ls="--", c="k", lw=0.8); ax.text(3.2e-5, S["p0"]["500"] - 0.05, "SFT start", fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("learning rate"); ax.set_ylabel("pass rate after RL"); ax.set_title("(b) start pass rate 0.55", fontsize=10)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig("figs/fig1_main.png", dpi=150)
D = S["decomposition"]
def b(B, G): return max(v for k, v in D.items() if f"-B{B}-G{G}-" in k)
fig, ax = plt.subplots(figsize=(5.5, 2.8))
for j, G in enumerate((4, 16)):
    Bs = [2, 8] + ([32] if G == 4 else [])
    ax.bar([i + (j - 0.5) * 0.38 for i in range(len(Bs))], [b(B, G) for B in Bs], 0.38, label=f"G = {G}", color=["#7fb0e0", "#1f5fa8"][j])
ax.set_xticks(range(3)); ax.set_xticklabels(["2 prompts", "8 prompts", "32 prompts"]); ax.set_ylim(0.5, 0.67)
ax.axhline(S["p0"]["500"], ls="--", c="k", lw=0.8); ax.set_ylabel("pass rate after 100 steps"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figs/fig2_decomp.png", dpi=150)
