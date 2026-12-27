# agentstats

[![Listed on olud.ai](https://olud.ai/badge.svg)](https://olud.ai/community/agentstats.html)

**Run-to-run variance, significance tests and minimum-runs planning for AI agent benchmarks**
(SWE-bench, WebArena, OSWorld, and anything else that scores tasks as success or failure).

Agent leaderboards rank systems by gaps of 1–3 pp, usually from one run. `agentstats` tells you
whether a gap is real, how many runs you need before it can be, and whether your noise is the kind
that breaks standard tests.

## What it shows

![Ten repeated runs of the same 12 agent configurations on SWE-bench Verified: the top spot changes between runs](https://raw.githubusercontent.com/RishabhPande/agentstats/main/docs/leaderboard_uncertainty.png)

Real data: 12 configurations x 10 runs on SWE-bench Verified, from
[ASSERT-KTH](https://huggingface.co/datasets/ASSERT-KTH/agentic-evals-artifacts) (CC-BY-4.0). "Repeated" means the same configurations, tasks and settings, run again; outcomes differ run to run. The two leaders sit in
the same statistical tier, and which one tops a published leaderboard depends on which run you happened to pick.
Regenerate with `python examples/leaderboard_uncertainty.py` (needs `matplotlib`, about 25 s).

## Install

```bash
pip install agent-eval-stats                # core
pip install "agent-eval-stats[swebench]"    # + SWE-bench leaderboard loader
```

The PyPI name is `agent-eval-stats`; you still `import agentstats`. The `agentstats` package on PyPI is unrelated, so don't install both in one environment.

## Input: a run table

One row per (agent, task, run). Extra columns are treated as nuisance factors.

| agent | task | run | success | api_date | env_version | latency |
|---|---|---|---|---|---|---|
| openhands | django-11099 | 0 | 1 | 2026-07-01 | v1.3 | p50 |
| openhands | django-11099 | 1 | 0 | 2026-08-01 | v1.3 | p95 |

`success` can be 0/1 or a score in [0, 1]. Each `run` should be one complete pass over the benchmark.
Missing values in `agent`, `task`, `run` or `success` are rejected instead of silently
changing which outcomes enter the analysis. Optional factor columns may contain missing values.

## Python

```python
import agentstats as ast
df = ast.load("runs.csv")

ast.agent_scores(df)                     # score, SE from run noise, CI
ast.design_effect(df)                    # is noise correlated within runs? (DEFF >> 1 -> use level="run")
ast.compare(df, "A", "B")                # studentized stratified run-permutation test
ast.compare(df, "A", "B", level="run")   # run-level Welch test, robust to API drift / env breakage
ast.pairwise(df, adjacent_only=True)     # Holm-corrected adjacent leaderboard gaps
ast.tiers(df)                            # statistically tied groups (report these, not ranks)
ast.flip_statistics(df)                  # Kendall tau / P(#1 changes) between single-run leaderboards
ast.decompose(df)                        # variance components: seed vs api_date vs env_version ...
ast.plan(pilot_df, delta=0.02)           # minimum runs per agent to detect a 2 pp gap
print(ast.report(df))                    # all of the above, as markdown
```

`compare()` validates its options before selecting a test: `alpha` must be a finite real number strictly between 0 and 1, `n_perm` a positive integer, `studentize` a boolean, and `run_test` either `"welch"` or `"permutation"`. These checks apply even when the chosen test path does not use an option. Misspellings do not select a different test. Valid-input formulas and results are unchanged.

`flip_statistics()` counts pair flips one draw at a time, without retaining
pairwise arrays for every draw. It keeps the same tie handling and statistics;
work still grows quadratically with the number of agents. The score draws stay
in memory, while temporary pair storage no longer grows with the draw count.

## CLI

The sample files in `examples/` let you run every command from a clone:

```bash
git clone https://github.com/RishabhPande/agentstats && cd agentstats
pip install .
agentstats report examples/runs.csv
agentstats compare examples/runs.csv devstral-temp0 devstral --level run
agentstats plan examples/pilot.csv --delta 0.02
agentstats plan-generic --tasks 500 --delta 0.02 --flakiness 0.1
agentstats audit examples/leaderboard.json --sd 1.5      # audit published numbers without re-running

# audit the live SWE-bench leaderboard (pip install agent-eval-stats[swebench])
git clone --depth 1 https://github.com/SWE-bench/experiments
agentstats swebench-audit experiments --pass1 --top 20
```

`runs.csv` holds five SWE-bench Verified runs of three close configurations and `pilot.csv` the first three of them. `leaderboard.json` holds the mean score of twelve configurations. All come from [ASSERT-KTH](https://huggingface.co/datasets/ASSERT-KTH/agentic-evals-artifacts) (CC-BY-4.0); `examples/make_samples.py` rebuilds them.

## The minimum-runs protocol

1. **Pilot, then plan.** Run each agent at least 3 times; `agentstats plan` gives *k* for the smallest gap you want to claim. With no pilot, use *k* = 5.
2. **Spread runs over conditions you don't control**: at least 2 API dates or environment builds. Interleave competing agents so you can block on those conditions (`strata=`).
3. **Diagnose correlation.** If median DEFF > 1.5, use `level="run"`.
4. **Test pairs and correct for multiplicity** (Holm; built in).
5. **Report tiers, not ranks.**
6. **Log conditions**: snapshot ids, provider fingerprints, image digests, latency, and per-task outcomes.
7. **State the estimand**: this benchmark (`inference="benchmark"`) or the task population (`"population"`).

`k_min_from_components()` rejects unknown inference modes, non-finite inputs,
negative variance components, nonpositive gaps, alpha/power outside (0, 1), and
nonpositive or non-integer run floors/task counts. Booleans are not numeric
planner options. Population inference requires a task count. Valid inputs use
the same formula; an unattainable population gap still returns infinity.

## Which test?

| Situation | Use |
|---|---|
| 1 run per agent | `inference="population"` (paired sign-flip over tasks); collect more runs |
| ≥2 runs, DEFF ≈ 1 | default: studentized stratified run-permutation (`level="task"`) |
| ≥3 runs, DEFF > 1.5 | `level="run"` (Welch on complete-run scores) |
| agents run on the same API dates / images | add `strata=[...]` to block on them |

## Validation

`pytest` checks type-I error under sharp and weak nulls and under run-correlated noise, the power of the planner, variance-component recovery, Monte Carlo resolution under Holm correction, and the CLI.

## Reproducing the paper

See [`reproduce/`](https://github.com/RishabhPande/agentstats/blob/main/reproduce/README.md).

## Citation

> R. Pande. *Within the Noise: The Reproducibility Crisis in Agent Benchmarks.* 2026.

MIT license.
