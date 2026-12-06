# smallmodel-r2: is a small fine-tuned model competitive with the untrained 7B?

Generated 2026-12-06 12:48 PST. Qwen2.5-Coder-0.5B-Instruct, full fine-tune (bf16 autocast), trained on runs/smallmodel-r2/train.jsonl, then evaluated with the repair-pilot baseline protocol.

**Verdict: not close: no case for a from-scratch run yet.**

## Training data (no held-out tasks)

- Edit pairs (round-9 verified): 1672 ({'train': 1533, 'val': 139}).
- English->asm (passes all tests in Unicorn): 391427 examples from 83484 unique programs, variants {'gcc-O0': 83484, 'gcc-O1': 83458, 'gcc-O2': 58616, 'gcc-Os': 83417, 'clang-O2': 82452}.
- Synthetic (English, program, input, output) from Unicorn runs: 42349 over 42349 tasks.
- Held-out task ids in train: 0; leakage drops (name, C exact, C difflib >= 0.92, spec >= 0.9): {'variant_dup_or_heldout_asm': 24868}.
- Training: 11979 steps of 11979, 1.0 epochs, loss 1.0539 -> 0.1154, time cap hit: False.

## Held-out edit task (146 task-goals, k=8)

| | Small 0.5B FT | Untrained 7B (repair pilot) |
|---|---:|---:|
| Verified pass (chains) | 102/1168 (8.73%) | 318/1168 (27.23%) |
| Task-goals with a verified pass | 49/146 | 110/146 |
| Verified wins (chains) | 9 | 6 |
| Task-goals with a verified win | 9 | 5 |
| GPU-h train | 4.9437 | 0 |
| GPU-h eval (edit) | 0.2034 | 0.5161 |
| Verified samples / eval GPU-h | 501.47 | 616.16 |
| Verified samples / GPU-h incl. train | 19.82 | 616.16 |
| Win task-goals / GPU-h incl. train | 1.75 | 9.69 |

Small-model wins: he152_compare_scores/size, he26_remove_duplicates/size, he3_below_zero/size, he43_pairs_sum_to_zero/size, he56_correct_bracketing/size, he72_will_it_fly/size, mbpp17_square_perimeter/size, mbpp224_count_set_bits/speed, mbpp234_cube_volume/size. Tests-only pass: 141; empty replies: 0.

## Direct English->asm held-out (78 tasks, eval_generate, tests only)

- Small: pass@1 0.08974358974358974, pass@5 0.10256410256410256, GPU-h 0.3786. Untrained 7B (runs/base7b): pass@1 0.0, pass@5 0.0385.
- Small greedy categories: {'wrong_answer': 47, 'pass': 7, 'doesnt_assemble': 8, 'crash': 7, 'timeout': 9}.

## Versus smallmodel-r1 (9,126 examples, 2,936 tasks)

| | r1 0.5B | this run 0.5B | untrained 7B |
|---|---:|---:|---:|
| Verified pass (chains) | 69/1168 (5.91%) | 102/1168 (8.73%) | 318/1168 (27.23%) |
| Task-goals with a verified pass | 25 | 49 | 110 |
| Task-goals with a verified win | 1 | 9 | 5 |
| GPU-h total | 1.0142 | 5.5257 | 0.5161 |
| Verified samples / GPU-h incl. train | 135.4 | 19.82 | 616.16 |
| Win task-goals / GPU-h incl. train | 1.96 | 1.75 | 9.69 |
| English->asm pass@1 / pass@5 | 0.017241379310344827 / 0.034482758620689655 | 0.08974358974358974 / 0.10256410256410256 | 0.0 / 0.0385 |

## Caveats

- The 7B's GPU-hours are eval only (it was not trained); the small model's include training. Both are lock-held wall-clock hours on the same RTX 3090; the 7B ran 4-bit, the 0.5B bf16 with batched generation, so per-hour speed is partly an implementation difference.
- Wins are verified + beat the compiler bar + 5,000-input v3.1 recheck; the round-9 holdout-checker audit was not re-run here.
- Val task ids in training: 26, only via round-9 edit pairs (val is not used in this eval).
