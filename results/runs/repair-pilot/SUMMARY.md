# Repair-loop pilot (execution-feedback patches)

Untrained Qwen2.5-Coder-7B-Instruct (4-bit), round-9 edit prompt, 146 held-out task-goals, k=8 samples each (1168 chains), T=0.8. GPU stage 1.387 h (all lock time). Checker v3.1 (2,000 inputs; wins also 5,000).

A candidate counts only if it passes every test AND v3.1. A win also beats the compiler bar and passes the 5,000-input recheck. Equal budget: the same number of fresh samples as repair calls, allocated to the same failing chains.

**Verdict: drop.**

## Pass rates (chain level, counts and %)

| Arm | Verified pass (tests + v3.1) | Verified wins (beat the bar) |
|---|---:|---:|
| Baseline (k initial samples) | 318.0/1168 (27.23%) | 6.0/1168 (0.51%) |
| Repair (up to 2 patches per failing sample) | 358.6/1168 (30.7%) | 8.5/1168 (0.73%) |
| Equal budget (fresh samples, same calls) | 615.3/1168 (52.68%) | 18.7/1168 (1.6%) |

Repair and equal-budget counts are estimates for all 1168 chains: 320 of the 813 failing chains were repaired (random subset, cap 320) and weighted up. Among the attempted failing chains, raw counts: {'base_ok': 0, 'base_win': 0, 'rep_ok': 16, 'rep_win': 1, 'eq_ok': 117, 'eq_win': 5, 'rep_calls': 622, 'rep_tests_pass': 20, 'rep_new_ok': 16, 'rep_new_win': 1, 'eq_new_ok': 117, 'eq_new_win': 5}; rescue rate repair 5.0% vs equal budget 36.56%.

Assemble+test pass rate of the baseline samples alone: 355/1168 (30.39%). Repair minus baseline: 3.47 pp. Repair minus equal budget: -21.98 pp.

User-spec equal budget (k + R fresh per task-goal, per-sample verified rate): 454.0/1790 (25.36%) vs baseline 27.23%.

## Task-goal level (any candidate)

| Arm | Task-goals with a verified pass | Task-goals with a verified win |
|---|---:|---:|
| Baseline | 110/146 | 5 |
| Repair | 113/146 | 6 |
| Equal budget (k + R fresh) | 124/146 | 6 |

## Per call

- Failing initial samples (assemble or tests): 813 of 1168; kinds {'abi': 103, 'assemble': 278, 'fault': 155, 'wrong_output': 277}.
- Repair calls 622 (attempt 1: 320, attempt 2: 302): tests pass 20 (3.22%), verified 16 (2.57%), verified wins 1 (0.16%).
- Fresh equal-budget calls 622: tests pass 149, verified 136 (21.86%), verified wins 5 (0.8%).
- By attempt: {1: {'calls': 320, 'tests_pass': 18, 'verified': 14, 'wins': 1}, 2: {'calls': 302, 'tests_pass': 2, 'verified': 2, 'wins': 0}}.

## Repaired wins (secondary)

- Chains whose initial sample was not a win but a repaired version is a verified win: 2.5 (equal-budget fresh samples: 12.7).
- Distinct repaired win claims 1; audit (5,000 fresh v3.1 + holdout checkers 5,000 + 2,000) passed 1, failed 0.
- Task-goals with a repaired win and no baseline win: 1; also absent from the equal-budget arm: 1.

## Kill rules

- Literal rule (repair minus equal budget < 5 pp of verified pass rate): -21.98 pp -> DROP.
- Concept note 10.4 (fewer than 3 new audited wins, or any false accept): 1 audited wins, 0 false accepts -> DROP.
- Repaired-win chains minus equal-budget new-win chains: -10.2.

## Caveats

- Failing test inputs shown to the model come from the task's own test set, which the final test run also uses. Verification beyond that (v3.1, 2,000 inputs) uses different inputs, so hard-coding the shown input would be caught.
- Candidates byte-identical (after normalisation) to the compiler-bar listing are counted as verified without re-running v3.1.
- Repair stops after a tests-passing patch even if v3.1 later rejects it; patches of tests-passing but v3.1-failing candidates were not attempted.
- A passing candidate need not beat the bar (it can be a correct but not smaller or faster listing); the win columns are what matter for the project.
- Task-goal-level numbers use all baseline samples plus the repair or extra samples of the attempted chains only.
