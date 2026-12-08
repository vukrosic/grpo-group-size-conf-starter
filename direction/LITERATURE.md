# Closest published work

Closest paper: Cheng et al. 2026, arXiv 2603.12151 (IsoCompute Playbook): on LLM RL, the compute-optimal number of parallel rollouts per problem grows with the sampling budget and then saturates; problems per batch matters mainly for stability.

Gap this starter takes: Cheng et al. fit allocations at GPU scale with a few points per budget; nobody has swept group size against learning rate and starting skill at a fixed sample budget in a testbed where one point costs seconds, nor split the group-size effect into prompts per step and answers per prompt. Also close: Wu et al. 2025 (2510.00977, 2 answers per prompt keep 98% of the gain of 16), Kim et al. 2026 (2605.26606, adaptive rollout allocation), Chang et al. 2026 (2606.05800, when more rollouts stop helping).

Verdict: PARTLY KNOWN.
