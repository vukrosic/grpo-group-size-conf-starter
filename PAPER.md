# At a Fixed Sample Budget, GRPO Groups Larger Than 16 Learn Less

## Abstract

GRPO samples G answers per prompt; at a fixed number of samples per step, a larger group means fewer prompts. Cheng et al. (2026) report that the compute-optimal number of rollouts per problem grows with the budget, then saturates. We measure this trade-off in a setting small enough to sweep: an 84k-parameter transformer learns 2-digit addition by supervised fine-tuning, then by GRPO with 128 samples per step for 100 steps. We vary G from 2 to 64, the learning rate over four values and the starting pass rate from 0.06 to 0.78 (106 runs, 2-10 s each). Groups of 2 to 16 end within 0.03 of each other at every start. G=64 is 0.03-0.04 below the best at every start above 0.2, and it collapses from 0.55 to 0.04 at a learning rate where G=2 and G=4 stay above 0.52. At equal samples, 8 prompts of 16 and 32 prompts of 4 tie (0.637 and 0.640). The loss appears when fewer than about four prompts per step have answers that disagree.

![](figs/fig1_main.png)

**Figure 1.** (a) Pass-rate gain from 100 GRPO steps against group size G, with 128 samples per step, so G=2 uses 64 prompts and G=64 uses 2. Each point is the best of four learning rates; one line per supervised start. (b) Pass rate against learning rate for every G at the 0.55 start: large groups need a lower learning rate and collapse at 1e-3.

## 1 Introduction

Group-relative policy gradients (GRPO and its relatives) replace a learned value function with the mean reward of a group of answers to the same prompt. Published recipes use very different group sizes: 64 answers per prompt in DeepSeekMath (Shao et al. 2024), 16 in DAPO (Yu et al. 2025), 4 in RLOO (Ahmadian et al. 2024), and Wu et al. (2025) argue that 2 is enough. When the number of samples per step is fixed by the hardware, each extra answer per prompt costs one prompt.

Cheng et al. (2026) fit compute-optimal allocations on large language models: the best number of rollouts per problem grows with the budget and then saturates, and the number of problems per batch matters mainly for stability. Those runs cost many GPU hours per point. We ask the same question in a testbed where one run takes 2-10 s on one CPU thread, so the full grid of group size, learning rate and starting skill fits in a few minutes, and we separate the two effects of a larger group: more answers per prompt and fewer prompts per step.

Contributions. (1) At 128 samples per step, group sizes 2-16 tie within 0.03 and 32-64 lose 0.02-0.04 at every start that learns. (2) Large groups narrow the stable learning-rate range: at 1e-3, G=64 falls to 0.04 while G=2 and G=4 stay above 0.52. (3) At equal samples per step, trading prompts for group members between G=4 and G=16 changes nothing; the loss at large G tracks the number of prompts per step whose answers disagree.

## 2 Setup

Task (`testbed/game.py`). The prompt is "a+b=" with a and b below 100; the model writes the sum followed by an end token, and the reward is 1 for the exact answer and 0 otherwise. The 10,000 problems are split by a fixed shuffle into supervised problems (25%), RL problems (40%) and report problems (1,000 used for scoring).

Model and start (`testbed/grpo.py`). A 2-layer transformer with width 64, 4 heads, rotary positions, RMSNorm and a gated MLP, 84,352 parameters. Supervised fine-tuning on the supervised split for 200, 300, 500 or 1,000 steps (batch 128, learning rate 3e-3) gives four starts with pass rates 0.061, 0.218, 0.549 and 0.785.

RL. Each step draws B prompts from the RL split and samples G answers per prompt at temperature 1, with B×G = 128. The advantage is the reward minus the group mean, with no division by the group standard deviation (Liu et al. 2025); the loss is the clipped policy-gradient objective of PPO with clip 0.2, one gradient step per batch, Adam with betas (0.9, 0.99), no KL term, 100 steps (12,800 samples). Learning rate in {3e-5, 1e-4, 3e-4, 1e-3}.

Score. Pass rate over 4 sampled answers (temperature 1) to each of 1,000 report problems; its standard error is about 0.01. Runs that took more than 10 s are dropped (2 of 108).

## 3 Results

| G (prompts per step) | start 0.06 | start 0.22 | start 0.55 | start 0.78 |
|---|---|---|---|---|
| SFT start, no RL | 0.061 | 0.218 | 0.549 | 0.785 |
| 2 (64), Wu et al. 2025 | 0.067 | 0.249 | 0.636 | 0.848 |
| 4 (32), RLOO, Ahmadian et al. 2024 | 0.070 | **0.271** | **0.640** | **0.853** |
| 8 (16), Dr. GRPO loss, Liu et al. 2025 | **0.074** | 0.260 | 0.628 | 0.844 |
| 16 (8), DAPO, Yu et al. 2025 | 0.069 | 0.247 | 0.637 | 0.833 |
| 32 (4) | 0.066 | 0.235 | 0.617 | 0.829 |
| 64 (2), GRPO, Shao et al. 2024 | 0.065 | 0.238 | 0.600 | 0.820 |

**Table 1.** Pass rate after 100 GRPO steps with 128 samples per step, best of four learning rates per cell (the chosen rate is in `runs/summary.json`). Bold: best per start. The named rows use the group size of the cited method inside the same loss; the SFT row is the start.

### 3.1 Small and medium groups tie, large groups lose

From the 0.22 start upward, every group size from 2 to 16 ends within 0.03 of the best, and the order inside that range changes from start to start, as expected with a standard error near 0.01. G=32 and G=64 are below the best at all three of these starts, by 0.023-0.036 and 0.033-0.040. At the 0.06 start, 100 steps add at most 0.013 for any group size: most groups have no correct answer, so there is little to learn from.

### 3.2 Large groups narrow the learning-rate range

At the 0.55 start, all group sizes give 0.59-0.64 at learning rates 3e-5 and 1e-4 (Figure 1b). At 3e-4, G=64 drops to 0.50; at 1e-3, the final pass rate falls in the order of G: 0.52 for G=2, 0.56 for G=4, 0.35 for G=8, 0.27 for G=16, 0.20 for G=32 and 0.04 for G=64. With only 2 prompts per step, each gradient step fits two problems, and a large step pushes the model away from everything else. At the 0.78 start, G=32 and G=64 are best at the lowest rate, 3e-5, while G ≤ 16 are best at 1e-4.

### 3.3 Prompts and group members at equal samples

We vary the number of prompts B and the group size G separately at the 0.55 start (best of 1e-4 and 3e-4; Figure 2). At G=4, raising B from 2 to 8 to 32 lifts the pass rate from 0.592 to 0.607 to 0.640. At B=8, raising G from 4 to 16 lifts it from 0.607 to 0.637. At equal samples per step the two trade evenly: 2×16 against 8×4 gives 0.601 against 0.607, and 8×16 against 32×4 gives 0.637 against 0.640. The penalty of Table 1 starts only when B falls below 8. A group gives a learning signal only if its answers disagree; the share of such groups in the last 10 steps at 1e-4 rises with G (0.35 at G=2 to 1.0 at G=64 at the 0.55 start), but the number of disagreeing prompts per step falls from 22 at G=2 to 7 at G=16, 4 at G=32 and 2 at G=64. The two losing sizes are the two with about four or fewer.

## 4 Related work

Shao et al. (2024) introduced GRPO with 64 samples per prompt; RLOO (Ahmadian et al. 2024) uses leave-one-out baselines with small groups; DAPO (Yu et al. 2025) uses 16 and drops groups whose answers all agree; Liu et al. (2025) remove the length and standard-deviation normalisation we also leave out; Wu et al. (2025) show 2 answers per prompt keep most of the gain of 16. Cheng et al. (2026) fit compute-optimal rollout counts for language-model RL, Kim et al. (2026) allocate rollouts per prompt adaptively, and Chang et al. (2026) study when more rollouts stop helping. We add a full sweep with learning rate and starting skill at a scale where each point costs seconds.

## 5 Limits and open questions

One task (2-digit addition), one 84k-parameter model, 100 steps, 128 samples per step, one run per cell. A longer run or a larger budget may move the best group size upward, as Cheng et al. (2026) predict. `direction/IDEAS.md` lists next runs: budgets of 32 and 512 samples per step, standard-deviation normalisation, zero-spread filtering, and 3-digit addition.

## References

- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Zhang, M., Li, Y. K., Wu, Y., and Guo, D. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.
- Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., and Hooker, S. Back to basics: Revisiting REINFORCE style optimization for learning from human feedback in LLMs. arXiv:2402.14740, 2024.
- Yu, Q. et al. DAPO: An open-source LLM reinforcement learning system at scale. arXiv:2503.14476, 2025.
- Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., and Lin, M. Understanding R1-Zero-like training: A critical perspective. arXiv:2503.20783, 2025.
- Wu et al. It takes two: Your GRPO is secretly DPO. arXiv:2510.00977, 2025.
- Cheng et al. IsoCompute playbook: Optimally scaling sampling compute for LLM RL. arXiv:2603.12151, 2026.
- Kim et al. Spend your rollouts where it counts: Rollout allocation for group-based RL post-training. arXiv:2605.26606, 2026.
- Chang et al. SALT: When more rollouts don't help in group-based policy optimization and how to make them matter. arXiv:2606.05800, 2026.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
- Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. arXiv:1412.6980, 2014.

## Appendix A: Prompts against group members

![](figs/fig2_decomp.png)

**Figure 2.** Pass rate after 100 steps at the 0.55 start for 2, 8 and 32 prompts per step with groups of 4 and 16 (best of learning rates 1e-4 and 3e-4). The 32×16 cell took over 10 s and is left out. Dashed: the start.
