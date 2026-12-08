<!-- starter-top:start -->
# At a Fixed Sample Budget, GRPO Groups Larger Than 16 Learn Less

**Paper starter** · RL post-training (GRPO) · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At a fixed number of samples per step, how many answers per prompt should GRPO sample?

**Result:** Groups of 2-16 tie within 0.03 pass rate; 32 and 64 lose 0.02-0.04 and collapse at learning rates where small groups stay stable.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/grpo-group-size-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/grpo-group-size-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/grpo-group-size-conf-starter
cd grpo-group-size-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 2-10 s on one CPU thread. Base command: `python3 testbed/grpo.py --sft 500 --steps 100 --B 32 --G 4 --lr 3e-4 --tag NAME --out runs/ideas.jsonl`.

**Other budgets.** Repeat the G sweep with B×G = 32 and B×G = 512 (`--B`, `--G`). Cheng et al. (2026) predict the best G grows with the budget; the test is whether G=32 stops losing at 512.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "At a Fixed Sample Budget, GRPO Groups Larger Than 16 Learn Less".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
With 128 samples per GRPO step, group sizes from 2 to 16 answers per prompt end within 0.03 pass rate of each other on 2-digit addition, while 32 and 64 lose 0.02-0.04 at every start that learns and collapse at learning rates where small groups stay stable. Splitting the effect shows that prompts and group members trade evenly until fewer than 8 prompts per step remain. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: when you can only afford 128 answers per step, ask about many different questions with a few answers each, not two questions with 64 answers each.

| Path | What it is |
|---|---|
| `testbed/game.py` | The addition task: problem splits, exact reward, optional calculator tool. |
| `testbed/grpo.py` | 84k-parameter transformer, cached SFT start, GRPO-family RL loop with one flag per knob; one JSON row per run. |
| `runs/new.jsonl` | All 108 runs (106 under 10 s); `runs/jobs1.jsonl` and `runs/jobs2.jsonl` list the sweep and the prompts-against-group split. |
| `runs/summary.json` | Best pass rate per start and group size, and the split runs. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py` (Table 1), `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published group sizes and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` (6-7 s each on one CPU thread, plus the SFT starts on a fresh clone) and checks pass rate and loss. |

```bash
pip install -r requirements.txt
./reproduce.sh                                   # 12 runs, about 50 s
python3 analysis/run_many.py runs/jobs1.jsonl runs/new.jsonl && python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                # PAPER.md -> PAPER.pdf
```

Small scale: one 84k-parameter model, 2-digit addition, 100 RL steps, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
