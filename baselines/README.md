# Baselines: 5 published group sizes at 128 samples per step

Every row runs `testbed/grpo.py` with the same loss (mean-centred advantage, PPO clip 0.2, no KL) and only the group size G changed, with prompts per step B = 128 / G. Pass rate at the 0.55 start after 100 steps, best of four learning rates (Table 1 of the paper has all four starts).

| # | Method | Source | G (prompts per step) | pass at 0.55 start |
|---|---|---|---|---|
| 1 | 2-GRPO: two answers per prompt | Wu et al. 2025, arXiv:2510.00977 | 2 (64) | 0.636 |
| 2 | RLOO, leave-one-out baseline with small groups | Ahmadian et al. 2024, arXiv:2402.14740 | 4 (32) | 0.640 |
| 3 | Dr. GRPO loss (no std or length normalisation), used in every row | Liu et al. 2025, arXiv:2503.20783 | 8 (16) | 0.628 |
| 4 | DAPO group size | Yu et al. 2025, arXiv:2503.14476 | 16 (8) | 0.637 |
| 5 | GRPO as in DeepSeekMath | Shao et al. 2024, arXiv:2402.03300 | 64 (2) | 0.600 |

The SFT start without RL scores 0.549.
