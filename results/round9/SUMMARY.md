# Round 9 summary

Generated 2026-11-30T21:18:25.620949-08:00 (PT). Checker v3.1. GPU hours 5.129 (training 0.36).

**Decision: Partial.** Held-out verified wins (task-goals, any source): 52; held-out claims that failed the audit: 1; held-out speed wins that also improve llvm-mca on znver3 and skylake: 2.

> **Caveats (added by hand).** Round 9 is partial. The pilot fine-tune gate failed (untrained 7B 22/96 vs pilot LoRA 17/96, -5.21 pp), so the full fine-tune (D1) never ran and the results are for the untrained 7B. The model-edits stage (D2) crashed with CUDA out-of-memory at 5:32 PM PT Nov 28 after 5.13 GPU h, so edits are partial (pass 1 plus whatever finished). The per-GPU-hour rate counts all lock-hold hours. The audit was rerun on CPU alone on Nov 30 with per-task workers, so held-out inputs are shared across claims.

**Model (untrained 7B (pilot gate failed or no adapter)): not a success.** Pilot gate: False; first-pass-only rate 2.67 per GPU h. Model-unique held-out verified wins 10 in 5.129 GPU h (training included) = 1.95 per GPU h (round 8 untrained: 2.97; the bar is > 2.97 and >= 3, with 0 audit failures among the model's held-out claims: 0).

## Checker v3.1 gate (stage A)

Known-wrong round-7 wins rejected 19/19; round-8 audit failures rejected 2/2; equivalent pairs accepted 10/10; audited round-7 wins still accepted 43/45. Pass: True.

## Training data (stages T and P)

```
{
 "train_tasks_searched": 144,
 "train_tasks_with_steps": 106,
 "train_steps": {
  "size": 211,
  "speed": 188
 },
 "val_listings": 65,
 "val_accepted": 53,
 "pairs": {
  "train/train-search/size/intermediate": 568,
  "train/train-search/size/final": 304,
  "train/train-search/size/step": 137,
  "train/train-search/speed/intermediate": 249,
  "train/train-search/speed/step": 112,
  "train/train-search/speed/final": 163,
  "val/r8-search/size/final": 48,
  "val/r8-search/speed/final": 19,
  "val/r7-search/size/final": 29,
  "val/r7-search/speed/final": 28,
  "val/r7-model/size/final": 13,
  "val/r7-model/speed/final": 2
 },
 "held_out_tasks_in_pairs": 0,
 "total_pairs": 1672,
 "by_split": {
  "train": 1533,
  "val": 139
 },
 "by_goal": {
  "size": 1099,
  "speed": 573
 },
 "tasks": 132
}
```

## Fine-tune

```
{
 "train_examples": null,
 "train_loss": null,
 "elapsed_s": null,
 "global_steps": null,
 "epochs": null,
 "stopped": null,
 "max_len": null
}
```

## heldout: beating the best compiler bar

| Goal | Tasks | Model | Search (r9) | Search (r8, carried) | Any | Model-unique | Median ratio | llvm-mca better (both) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| size | 73 | 15 | 6 | 35 | 48 | 9 | 0.913 | 5 |
| speed | 73 | 1 | 0 | 3 | 4 | 1 | 0.888 | 2 |

## val: beating the best compiler bar

| Goal | Tasks | Model | Search (r9) | Search (r8, carried) | Any | Model-unique | Median ratio | llvm-mca better (both) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| size | 77 | 8 | 3 | 12 | 21 | 7 | 0.909 | 5 |
| speed | 77 | 6 | 2 | 1 | 7 | 4 | 0.705 | 0 |

Model-unique held-out wins: he121_sum_odd_even_idx (size), he155_even_odd_count (size), he23_strlen (size), he24_largest_divisor (size), he36_fizz_buzz (size), he56_correct_bracketing (size), he77_iscube (size), mbpp17_square_perimeter (size), mbpp234_cube_volume (size), he121_sum_odd_even_idx (speed)

## Audit

93 claims checked; 1 failed. Round-8 search wins carried: 54, accepted by v3.1 52, still beat the bar 52.

- search-r8 heldout he82_prime_length size: mismatch: ref ret=0 cand ret=512 status=ok
