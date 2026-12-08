# Research direction

- Question (one sentence): At a fixed number of samples per step, how many answers per prompt should GRPO sample?
- One-sentence result: Groups of 2-16 tie within 0.03 pass rate; 32 and 64 lose 0.02-0.04 and collapse at learning rates where small groups stay stable.
- Findings (numbers, runs, how they were checked): 106 runs under 10 s: G in {2, 4, 8, 16, 32, 64} with B = 128/G, learning rate in {3e-5, 1e-4, 3e-4, 1e-3}, four SFT starts (pass 0.06, 0.22, 0.55, 0.78), plus 12 runs splitting prompts and group size. G=64 is 0.033-0.040 below the best group at the three starts above 0.2; at learning rate 1e-3 it falls to 0.04 while G=2 and G=4 keep 0.52 and 0.56. At equal samples, 8x16 and 32x4 tie (0.637, 0.640). 12 runs rerun exactly by `reproduce.sh`; pass-rate standard error about 0.01.
- Who it is for (one sentence): Anyone setting the group size of GRPO-style RL under a fixed sampling budget.
- What is not shown yet: other budgets, longer runs, std normalisation, harder tasks, larger models.
