# bigmodel-r3: does a bigger fine-tuned model beat the untrained 7B?

Generated 2026-12-07 15:59 PST.

| | Untrained 7B (4-bit) | r1 0.5B (9k ex) | r2 0.5B (83k programs) | 7B QLoRA | 1.5B full FT |
|---|---:|---:|---:|---:|---:|
| Verified chains | 318/1168 (27.23%) | 69/1168 (5.91%) | 102/1168 (8.73%) | 56/1168 (4.79%) | 90/1168 (7.71%) |
| Task-goals with a verified pass | 110 | 25 | 49 | 36 | 47 |
| Win task-goals | 5 | 1 | 9 | 9 | 7 |
| GPU-h train | 0.0 | 0.2567 | 4.9437 | 10.1873 | 11.2627 |
| GPU-h edit eval | 0.5161 | 0.2529 | 0.2034 | 1.3734 | 0.455 |
| Verified samples / GPU-h incl. train | 616.16 | 135.4 | 19.82 | 4.84 | 7.68 |
| Win task-goals / GPU-h incl. train | 9.69 | 1.96 | 1.75 | 0.78 | 0.6 |
| English->asm pass@1 / pass@5 | 0.0 / 0.0385 | 0.017241379310344827 / 0.034482758620689655 | 0.08974358974358974 / 0.10256410256410256 | 0.05128205128205128 / 0.10256410256410256 | 0.07692307692307693 / 0.16666666666666666 |

## Gates (>= 15% verified chains AND more win task-goals per GPU-h incl. train than the untrained 7B)

- 7B QLoRA: FAIL (verified chains 4.79% vs untrained 7B 27.23%; >=15%: False; wins/GPU-h beats 7B 9.69: False)
- 1.5B full FT: FAIL (verified chains 7.71% vs untrained 7B 27.23%; >=15%: False; wins/GPU-h beats 7B 9.69: False)

## Training per arm

- 7B QLoRA: probe 937.3 tok/s; selection {"budget_tokens": 33658443, "tokens": 33657450, "examples": 104244, "tiers": {"edit": {"kept": 1632, "available": 1632}, "synthetic_io": {"kept": 10000, "available": 10000}, "variant1": {"kept": 83246, "available": 83246}, "variant2": {"kept": 9366, "available": 83134}}, "by_src": {"edit": 1632, "english_asm:clang-O2": 24694, "english_asm:gcc-O1": 407, "english_asm:gcc-O2": 58090, "english_asm:gcc-Os": 9421, "synthetic_io": 10000}, "programs": 83246, "dropped_over_max_len": 3551, "seed": 1234, "train_hours_target": 10.5, "probe_tokens_per_s": 937.3, "src": "runs/smallmodel-r2/train.jsonl"}; train {"arm": "a7b", "label": "7B QLoRA", "base": "runs/models/Qwen2.5-Coder-7B-Instruct", "mode": "qlora", "examples": 104244, "tokens": 33657450, "epochs": 1, "lr": 0.0001, "schedule": "linear warmup (total/30 steps) then cosine to 0.1x", "max_len": 2048, "tok_budget_per_step": 16384, "micro_tokens": 4096, "steps_planned": 2787, "grad_clip": 1.0, "gradient_checkpointing": true, "lora_rank": 64, "lora_alpha": 128, "lora_dropout": 0.0, "quant": "nf4 double-quant, bf16 compute", "target_modules": "all attention + MLP projections", "optimizer": "AdamW (0.9, 0.999), LoRA params only", "trainable_params": 161480704, "steps_done": 2787, "time_cap_hit": false, "first_loss_avg25": 0.7285, "final_loss_avg25": 0.1971, "train_hours": 10.1873, "resumed_from_step": 0}
- 1.5B full FT: probe 2805.3 tok/s; selection {"budget_tokens": 110332448, "tokens": 110332379, "examples": 341110, "tiers": {"edit": {"kept": 1632, "available": 1632}, "synthetic_io": {"kept": 20000, "available": 20000}, "variant1": {"kept": 83246, "available": 83246}, "variant2": {"kept": 83134, "available": 83134}, "variant3plus": {"kept": 139354, "available": 139354}, "synthetic_io_rest": {"kept": 13744, "available": 22312}}, "by_src": {"edit": 1632, "english_asm:clang-O2": 81433, "english_asm:gcc-O1": 83093, "english_asm:gcc-O2": 58090, "english_asm:gcc-Os": 83118, "synthetic_io": 33744}, "programs": 83246, "dropped_over_max_len": 3551, "seed": 1234, "train_hours_target": 11.5, "probe_tokens_per_s": 2805.3, "src": "runs/smallmodel-r2/train.jsonl"}; train {"arm": "b15", "label": "1.5B full FT", "base": "runs/models/Qwen2.5-Coder-1.5B-Instruct", "mode": "full8bit", "examples": 341110, "tokens": 110332379, "epochs": 1, "lr": 1e-05, "schedule": "linear warmup (total/30 steps) then cosine to 0.1x", "max_len": 2048, "tok_budget_per_step": 16384, "micro_tokens": 2048, "steps_planned": 9114, "grad_clip": 1.0, "gradient_checkpointing": true, "optimizer": "bitsandbytes PagedAdamW8bit (0.9, 0.95)", "weights": "fp32 master, bf16 autocast", "trainable_params": 1543714304, "steps_done": 9114, "time_cap_hit": false, "first_loss_avg25": 0.9168, "final_loss_avg25": 0.1521, "train_hours": 11.2627, "resumed_from_step": 0}
- Wins, r1 0.5B (9k ex): he43_pairs_sum_to_zero/size
- Wins, r2 0.5B (83k programs): he152_compare_scores/size, he26_remove_duplicates/size, he3_below_zero/size, he43_pairs_sum_to_zero/size, he56_correct_bracketing/size, he72_will_it_fly/size, mbpp17_square_perimeter/size, mbpp224_count_set_bits/speed, mbpp234_cube_volume/size
- Wins, 7B QLoRA: he146_special_filter/size, he36_fizz_buzz/size, he3_below_zero/size, he66_digit_sum_upper/size, he82_prime_length/size, he8_sum_product/size, mbpp17_square_perimeter/size, mbpp244_next_square/size, mbpp32_max_prime_factor/size
- Wins, 1.5B full FT: he121_sum_odd_even_idx/size, he121_sum_odd_even_idx/speed, he43_pairs_sum_to_zero/size, he78_hex_key/size, he85_sum_even_odd_idx/size, mbpp17_square_perimeter/size, mbpp8_square_nums/size

## Caveats

- The untrained 7B's GPU-hours are eval only. All runs are lock-held wall-clock hours on the same RTX 3090.
- The 7B QLoRA arm generates with 4-bit base + unmerged adapter (like the untrained 7B baseline's 4-bit), so its eval is slower per sample than bf16 small models.
- 7B QLoRA edit gen: the first attempt (Dec 7 00:58-01:05 PT, 3 task-goals x k=8 per batch) ran out of GPU memory after 12/146 task-goals. Boyd approved a rerun (Dec 7 2:35 PM PT) that resumed from those 12, one task-goal per call with k=8, falling back to 2x4 or 8x1 sample sub-calls on OOM. Sampling settings are unchanged (T=0.8, top_p 0.95, 1024 new tokens, k=8). The seed per task-goal is 1000 + its job index, not the seed of its original 3-task-goal batch, and each sub-call gets its own seed. Samples per generate call for the rerun task-goals: 134 task-goals at 8 samples/call.
