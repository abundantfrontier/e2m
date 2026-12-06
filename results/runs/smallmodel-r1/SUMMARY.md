# smallmodel-r1: is a small fine-tuned model competitive with the untrained 7B?

Generated 2026-12-05 18:35 PST. Qwen2.5-Coder-0.5B-Instruct, full fine-tune (bf16 autocast), trained on runs/smallmodel-r1/train.jsonl, then evaluated with the repair-pilot baseline protocol.

**Verdict: not close: no case for a from-scratch run yet.**

## Training data (no held-out tasks)

- Edit pairs (round-9 verified): 1672 ({'train': 1533, 'val': 139}).
- English->asm (gcc -O2, passes all tests in Unicorn): 2910 train-split tasks.
- Synthetic (English, program, input, output) from Unicorn runs: 4544 over 2272 tasks.
- Held-out task ids in train: 0; leakage drops (name, C exact, C difflib >= 0.92, spec >= 0.9): {'name_in_heldout': 0, 'c_exact_heldout': 0, 'c_difflib>=0.92': 0, 'spec_difflib>=0.9': 0}.
- Training: 588 steps of 588, 2.0 epochs, loss 0.6448 -> 0.1912, time cap hit: False.

## Held-out edit task (146 task-goals, k=8)

| | Small 0.5B FT | Untrained 7B (repair pilot) |
|---|---:|---:|
| Verified pass (chains) | 69/1168 (5.91%) | 318/1168 (27.23%) |
| Task-goals with a verified pass | 25/146 | 110/146 |
| Verified wins (chains) | 1 | 6 |
| Task-goals with a verified win | 1 | 5 |
| GPU-h train | 0.2567 | 0 |
| GPU-h eval (edit) | 0.2529 | 0.5161 |
| Verified samples / eval GPU-h | 272.84 | 616.16 |
| Verified samples / GPU-h incl. train | 135.4 | 616.16 |
| Win task-goals / GPU-h incl. train | 1.96 | 9.69 |

Small-model wins: he43_pairs_sum_to_zero/size. Tests-only pass: 98; empty replies: 0.

## Direct English->asm held-out (78 tasks, eval_generate, tests only)

- Small: pass@1 0.017241379310344827, pass@5 0.034482758620689655, GPU-h 0.5046. Untrained 7B (runs/base7b): pass@1 0.0, pass@5 0.0385.
- Small greedy categories: {'wrong_answer': 27, 'doesnt_assemble': 13, 'timeout': 11, 'crash': 6, 'pass': 1}.

## Caveats

- The 7B's GPU-hours are eval only (it was not trained); the small model's include training. Both are lock-held wall-clock hours on the same RTX 3090; the 7B ran 4-bit, the 0.5B bf16 with batched generation, so per-hour speed is partly an implementation difference.
- Wins are verified + beat the compiler bar + 5,000-input v3.1 recheck; the round-9 holdout-checker audit was not re-run here.
- The 26 val task ids in training come only from round-9 edit pairs (val is not used in this eval).
