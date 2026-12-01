# Round 9 brief: checker v3.1, then teach the model the search's tricks

> Cleaned planning note for this round. Machine-specific operating rules, launch commands and
> GPU-scheduling details were removed. Results are in `results/`.

Written Fri Nov 27, 2026, before the run. Queued to keep the 3090 busy (Boyd's Nov 25 standing ask); the direction
question is open with Boyd, and `touch round9.hold` pauses it. GPU: one lock hold for training plus model
edits, capped at 3.0 GPU hours with a hard stop.

## Why
Round 8 was Partial: 42 held-out verified wins, but 2 claims failed the held-back audit and only 2 speed wins were
better on llvm-mca for both CPUs (5 needed). The untrained 7B added 3 unique wins in 1.01 GPU h = 2.97 per GPU h,
just under the keep line of 3. Round 9 closes the two checker holes inside acceptance and tests whether fine-tuning the
same 7B on the search's verified rewrites lifts its unique-win rate.

## Stages (e2m/loop/round9_run.sh)
- **A. Checker v3.1 gate** (CPU). e2m/harness/diff31.py = v3 plus:
  - an extreme-value family: element-type MIN/MAX in arrays, type MIN/MAX in scalars
  - a larger-input family: scalars up to 4,096, arrays of 300-2,048 elements; the oracle runs them with a 3,000,000-instruction limit
  - a stress set: up to 32 of these inputs always in the acceptance selection
  - a deterministic time policy: a candidate may use at most 20x the oracle's instructions on each input (cap
    60,000,000). The wall clock is no longer a verdict (10 s, then a 60 s retry).

  The gate passes only if v3.1 rejects all 19 known-wrong round-7 wins and both round-8 audit failures
  (he114_min_subarray_sum INT64_MIN; mbpp256_count_primes, 24x the oracle at n=4,000), and accepts all 10
  equivalent pairs. If the gate fails, the run stops after B. A pre-run probe already rejected both round-8 failures
  and accepted gcc -Os, clang -Oz and clang -O2 compiles.
- **B. Bars under v3.1** (CPU). This is round 8's stage B code re-run with v3.1, so every bar is a compile that v3.1 accepts.
- **T. Training data** (CPU, about 1.25 h wall).
  - Search on 200 ExeBench training tasks (the scaled pool minus val and held-out). Picked with seed 9: at least 3 tests, a gcc -O2 body of
    5-80 instructions with a conditional branch, no SSE.
  - Every v3.1-accepted improvement is logged: the intermediate steps as well as the final listing. Each step needs v3.1 at 2,000 inputs.
  - The val-split listings from the round 7-8 search and model logs are re-checked under v3.1.
  - No held-out task is used. The pair builder and the trainer both assert this.
- **P. Pairs** (CPU). Each pair is a compiler listing (any of the five settings, when worse) -> a verified smaller
  or faster listing. There are also previous-step -> next-step pairs. Counts are in pairs_stats.json.
- **D1. Fine-tune** (GPU, at most 1.0 h). QLoRA on Qwen2.5-Coder-7B-Instruct, the round-8 model, in 4-bit NF4:
  r=32, alpha=64, lr 1e-4, 2 epochs or the cap. The prompt is round9_common.edit_messages.
- **D2. Model edits** (GPU, the rest of the 3.0 h). The fine-tuned model runs on held-out task-goals that have no
  verified round-8 search win (near-misses first), then val, then the remaining held-out ones.
  - Each job: k=8 samples, one refinement round with test feedback, then v3.1 acceptance (2,000 inputs, final 5,000) on a CPU pool.
  round-7 survivors, the round-8 search best and the model's best.
- **E. Audit and summary** (CPU).
  - Every claim is re-checked on 5,000 fresh v3.1 inputs, on 5,000 inputs from diff_holdout.py, and on
    2,000 inputs from **e2m/harness/diff_holdout9.py**. diff_holdout9.py is a new held-back generator, written before any round-9 candidate and
    used only here; it is not published until round 9 ends. llvm-mca runs on znver3 and skylake.
  - A round-8 search win is carried in as a claim ("search-r8") only if v3.1 accepts it at 5,000 inputs and it still
    beats the round-9 bar.
  - Outputs: RESULTS.json, SUMMARY.md, audit.json, failure_analysis.md, a STATUS.md section, then logs/round9.done.

## Decision (fixed before the run)
- **Win:** at least 30 held-out verified wins (any source), no held-out claim failing the audit, and at least 5 held-out
  speed wins that llvm-mca also rates better on both CPUs.
- **No win:** fewer than 10.
- **Partial:** anything else.
- **Fine-tuned model success:** both of these must hold:
  - Model-unique held-out verified wins per GPU hour beat round 8's untrained 2.97 and reach at least 3. The hours
    count training (D1 plus D2, the whole lock hold). A model-unique win is one that no search won: not a verified
    round-8 search win, not a carried search-r8 claim and not a round-9 search win.
  - None of the model's held-out claims fails the audit.
- The model is worth keeping if it reaches at least 3 unique wins per GPU hour.

## Pause
