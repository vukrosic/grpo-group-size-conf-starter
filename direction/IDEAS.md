# Open questions

Each run takes 2-10 s on one CPU thread. Base command: `python3 testbed/grpo.py --sft 500 --steps 100 --B 32 --G 4 --lr 3e-4 --tag NAME --out runs/ideas.jsonl`.

1. **Other budgets.** Repeat the G sweep with B×G = 32 and B×G = 512 (`--B`, `--G`). Cheng et al. (2026) predict the best G grows with the budget; the test is whether G=32 stops losing at 512.
2. **Longer runs.** `--steps 300` at the 0.55 start for G = 4 and 64. If G=64 catches up, the loss is speed, not final quality.
3. **Std normalisation.** `--std_norm 1` for every G. Dividing by the group standard deviation changes the weight of low-spread groups, which are most common at small G.
4. **Drop agreeing groups.** `--filter_zero 1` (DAPO's filter). If it lifts G=2 and G=4 most, the wasted groups were the cost of small G.
5. **Harder task.** `--digits 3` with `--sft 1000`. With rarer correct answers, small groups see fewer disagreeing prompts and the best G may move up.
6. **Learning rate scaled by G.** Scale `--lr` by sqrt(B / 32) and repeat Figure 1b: does a prompt-count rule remove the collapse at large G?
