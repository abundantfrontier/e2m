# Data that is not in git

Files larger than the repository limits are left out. Each can be rebuilt from this repository.

| File (working-tree path) | Size | How to get it |
|---|---:|---|
| `data/pairs.jsonl` | 867.6 KB | starter sweep output; `python -m e2m.data.sweep` (docs/DATA.md) |
| `data/scale/avx-recover.jsonl` | 265.4 KB | training data or cache; regenerate (docs/DATA.md) |
| `data/scale/filter-cache.jsonl` | 1.1 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scale/llm-cache.jsonl` | 1.1 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scale/rewrite-cache.jsonl` | 2.8 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scale/verify-cache.jsonl` | 13.1 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/pairs.jsonl` | 108.6 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/qemu-insn.jsonl` | 698.3 KB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/qemu-recover.jsonl` | 62.0 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/reject.jsonl` | 716.8 KB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/rewritten.jsonl` | 2.8 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/sft.jsonl` | 9.0 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/sft_c_then_asm.jsonl` | 11.4 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/sft_lora2.jsonl` | 6.1 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/sweep-cache.jsonl` | 512.1 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/scaled/variants.jsonl` | 135.7 MB | training data or cache; regenerate (docs/DATA.md) |
| `data/sweep-cache.jsonl` | 79.7 MB | starter sweep output; `python -m e2m.data.sweep` (docs/DATA.md) |
| `data/variants.jsonl` | 19.5 MB | starter sweep output; `python -m e2m.data.sweep` (docs/DATA.md) |
| `e2m/big/run_big.sh` | 3.0 KB | workstation launch wrapper; not published |
| `e2m/big/run_r2.sh` | 6.0 KB | workstation launch wrapper; not published |
| `e2m/big/run_r3.sh` | 6.2 KB | workstation launch wrapper; not published |
| `e2m/big/run_r3_a7bgen.sh` | 3.4 KB | workstation launch wrapper; not published |
| `e2m/loop/smallmodel_run.sh` | 2.3 KB | workstation launch wrapper; not published |
| `runs/asm-distill-7b-v2/eval.jsonl` | 701.4 KB | per-task outputs; kept with the run, not published |
| `runs/asm-distill-7b-v2/loss.jsonl` | 5.7 KB | per-task outputs; kept with the run, not published |
| `runs/asm-distill-7b/eval.jsonl` | 677.8 KB | per-task outputs; kept with the run, not published |
| `runs/asm-distill-7b/loss.jsonl` | 20.7 KB | per-task outputs; kept with the run, not published |
| `runs/c-only-7b/eval.jsonl` | 323.1 KB | per-task outputs; kept with the run, not published |
| `runs/c-only-7b/loss.jsonl` | 36.1 KB | per-task outputs; kept with the run, not published |
| `runs/c-then-asm/eval.jsonl` | 1.0 MB | per-task outputs; kept with the run, not published |
| `runs/c-then-asm/loss.jsonl` | 35.9 KB | per-task outputs; kept with the run, not published |
| `runs/dpo/eval.jsonl` | 1.7 MB | per-task outputs; kept with the run, not published |
| `runs/dpo/loss.jsonl` | 848.9 KB | per-task outputs; kept with the run, not published |
| `runs/dpo2/collapse.jsonl` | 1.0 KB | per-task outputs; kept with the run, not published |
| `runs/dpo2/eval.jsonl` | 747.3 KB | per-task outputs; kept with the run, not published |
| `runs/dpo2/loss.jsonl` | 308.8 KB | per-task outputs; kept with the run, not published |
| `runs/loop-asm-distill-7b-v2-heldout-c-then-asm/loop.jsonl` | 241.7 KB | per-task outputs; kept with the run, not published |
| `runs/loop-asm-distill-heldout-c-then-asm/loop.jsonl` | 514.5 KB | per-task outputs; kept with the run, not published |
| `runs/loop-base-c-heldout/loop.jsonl` | 541.5 KB | per-task outputs; kept with the run, not published |
| `runs/loop-c-only-7b-heldout/loop.jsonl` | 378.4 KB | per-task outputs; kept with the run, not published |
| `runs/loop-c-only-7b-val/loop.jsonl` | 353.5 KB | per-task outputs; kept with the run, not published |
| `runs/loop-c-then-asm-heldout/loop.jsonl` | 2.5 MB | per-task outputs; kept with the run, not published |
| `runs/loop-dpo-heldout/loop.jsonl` | 4.8 MB | per-task outputs; kept with the run, not published |
| `runs/loop-lora1-heldout/loop.jsonl` | 2.6 MB | per-task outputs; kept with the run, not published |
| `runs/loop-lora1-val/loop.jsonl` | 1.3 MB | per-task outputs; kept with the run, not published |
| `runs/loop-lora2-heldout/loop.jsonl` | 2.3 MB | per-task outputs; kept with the run, not published |
| `runs/loop-lora2-val/loop.jsonl` | 1.0 MB | per-task outputs; kept with the run, not published |
| `runs/loop-pipeline/stage.txt` | 19 B | pipeline resume state; not a result |
| `runs/loop-pipeline/wrapper.pid` | 8 B | pipeline resume state; not a result |
| `runs/loop-qlora7b-v2-heldout/loop.jsonl` | 2.2 MB | per-task outputs; kept with the run, not published |
| `runs/loop-reject-rewritten/loop.jsonl` | 3.5 MB | per-task outputs; kept with the run, not published |
| `runs/loop-reject-train/loop.jsonl` | 7.3 MB | per-task outputs; kept with the run, not published |
| `runs/loop-smoke/loop.jsonl` | 4.2 KB | per-task outputs; kept with the run, not published |
| `runs/lora1/eval.jsonl` | 1.7 MB | per-task outputs; kept with the run, not published |
| `runs/lora1/loss.jsonl` | 15.4 KB | per-task outputs; kept with the run, not published |
| `runs/lora2/eval.jsonl` | 712.9 KB | per-task outputs; kept with the run, not published |
| `runs/lora2/loss.jsonl` | 35.8 KB | per-task outputs; kept with the run, not published |
| `runs/qlora7b-v2/eval.jsonl` | 721.9 KB | per-task outputs; kept with the run, not published |
| `runs/qlora7b-v2/loss.jsonl` | 35.9 KB | per-task outputs; kept with the run, not published |
| `runs/qlora7b/eval.jsonl` | 923.6 KB | per-task outputs; kept with the run, not published |
| `runs/qlora7b/loss.jsonl` | 15.5 KB | per-task outputs; kept with the run, not published |
| `runs/r9-lora-pilot/loss.jsonl` | 1008 B | per-task outputs; kept with the run, not published |
| `runs/repair-pilot/cands.jsonl` | 1.4 MB | per-task outputs; kept with the run, not published |
| `runs/repair-pilot/extras.jsonl` | 444.5 KB | per-task outputs; kept with the run, not published |
| `runs/repair-pilot/repairs.jsonl` | 1.2 MB | per-task outputs; kept with the run, not published |
| `runs/repair-pilot/tasks.jsonl` | 44.3 KB | per-task outputs; kept with the run, not published |
| `runs/repair-pilot/verify.jsonl` | 48.0 KB | per-task outputs; kept with the run, not published |
| `runs/round2/stage.txt` | 17 B | pipeline resume state; not a result |
| `runs/round2b/stage.txt` | 24 B | pipeline resume state; not a result |
| `runs/round2b/wrapper.pid` | 8 B | pipeline resume state; not a result |
| `runs/round3/stage.txt` | 24 B | pipeline resume state; not a result |
| `runs/round4/hybrid.jsonl` | 3.0 MB | per-task outputs; kept with the run, available on request |
| `runs/round4/stage.txt` | 17 B | pipeline resume state; not a result |
| `runs/round5/distill.jsonl` | 1.1 MB | per-task outputs; kept with the run, available on request |
| `runs/round5/embed_cache.jsonl` | 100.2 MB | per-task outputs; kept with the run, available on request |
| `runs/round5/embed_kept.jsonl` | 7.1 MB | per-task outputs; kept with the run, available on request |
| `runs/round5/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round5/sft.jsonl` | 5.6 MB | per-task outputs; kept with the run, available on request |
| `runs/round5/stage.txt` | 17 B | pipeline resume state; not a result |
| `runs/round5/state.json` | 1.4 KB | pipeline resume state; not a result |
| `runs/round5/text_kept.jsonl` | 7.6 MB | per-task outputs; kept with the run, available on request |
| `runs/round5b/distill.jsonl` | 1.8 MB | per-task outputs; kept with the run, available on request |
| `runs/round5b/embed_cache.jsonl` | 101.1 MB | per-task outputs; kept with the run, available on request |
| `runs/round5b/embed_kept.jsonl` | 7.8 MB | per-task outputs; kept with the run, available on request |
| `runs/round5b/gate_state.json` | 80 B | pipeline resume state; not a result |
| `runs/round5b/lower_state.json` | 46.0 KB | pipeline resume state; not a result |
| `runs/round5b/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round5b/sft.jsonl` | 1.5 MB | per-task outputs; kept with the run, available on request |
| `runs/round5b/stage.txt` | 17 B | pipeline resume state; not a result |
| `runs/round5b/state.json` | 1.7 KB | pipeline resume state; not a result |
| `runs/round5b/text_kept.jsonl` | 8.3 MB | per-task outputs; kept with the run, available on request |
| `runs/round6/heldout_interleaved.jsonl` | 61.1 KB | derived held-out task order; rebuilt by round6_run.sh |
| `runs/round6/heldout_order.json` | 1.7 KB | derived held-out task order; rebuilt by round6_run.sh |
| `runs/round6/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round6/stage.txt` | 8 B | pipeline resume state; not a result |
| `runs/round7/diff_selftest.json` | 8.1 KB | round 7 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round7/edits.jsonl` | 93.5 KB | round 7 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round7/fasterc.jsonl` | 4.0 KB | round 7 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round7/pipeline-cpu.pid` | 7 B | pipeline resume state; not a result |
| `runs/round7/pipeline-gpu.pid` | 7 B | pipeline resume state; not a result |
| `runs/round7/portfolio.jsonl` | 1.3 MB | round 7 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round7/search.jsonl` | 111.5 KB | round 7 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round7/stage.txt` | 8 B | pipeline resume state; not a result |
| `runs/round8/audit.json` | 33.4 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/bars.jsonl` | 302.3 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/diff_selftest.json` | 25.0 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/edits.jsonl` | 26.5 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/erratum_round7.json` | 6.3 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round8/search.jsonl` | 341.5 KB | round 8 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round8/stage.txt` | 5 B | pipeline resume state; not a result |
| `runs/round9-gate-attempt1/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round9-gate-attempt1/stage.txt` | 13 B | pipeline resume state; not a result |
| `runs/round9/audit.json` | 66.5 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/audit_rows.jsonl` | 47.2 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/bars.jsonl` | 302.2 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/carried.jsonl` | 6.8 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/diff_selftest.json` | 26.0 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/edits.jsonl` | 183.4 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/erratum_round7.json` | 8.3 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/pairs.jsonl` | 2.1 MB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/pipeline.pid` | 8 B | pipeline resume state; not a result |
| `runs/round9/search.jsonl` | 243.1 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/stage.txt` | 5 B | pipeline resume state; not a result |
| `runs/round9/train_search.jsonl` | 644.6 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/round9/val_log_pairs.jsonl` | 251.5 KB | round 9 per-task rows (assembly, counterexamples); kept with the run |
| `runs/search-r10/audit_rows.jsonl` | 73.1 KB | per-task outputs; kept with the run, not published |
| `runs/search-r10/kc_verify.jsonl` | 338.4 KB | per-task outputs; kept with the run, not published |
| `runs/smallmodel-r1/train.jsonl` | 12.0 MB | training data not published (ExeBench-derived functions keep mixed per-repo licenses) |
| `runs/smallmodel-r2/train.jsonl` | 490.5 MB | training data not published (ExeBench-derived functions keep mixed per-repo licenses) |
| `tasks/scaled.jsonl` | 5.0 MB | ExeBench/AnghaBench-derived pool; rebuild with `python -m e2m.scale` (docs/DATA.md) |

## Rebuilding

1. Starter sweep: `python -m e2m.data.sweep --tasks tasks/starter.jsonl --out data --jobs 16`.
2. Download ExeBench `train_real_simple_io` (https://huggingface.co/datasets/jordiae/exebench) to `datasets/exebench/` and an AnghaBench sample (https://github.com/brenocfg/AnghaBench) to `datasets/angha/`.
3. Scaled pool: `python -m e2m.scale --target 3000 --jobs 16` (needs a local Ollama with `qwen3:14b`), then `python -m e2m.data.sweep --tasks tasks/scaled.jsonl --out data/scaled --compilers gcc,clang --grid reduced --jobs 16 --llvm-seeds 0`.
4. Spec rewrites and the training mix: `python -m e2m.loop rewrite` and `python -m e2m.loop mix`; round pipelines build their own derived files (see the README).
5. Per-task model outputs (`eval.jsonl`, `loop.jsonl`, `hybrid.jsonl`) are regenerated by the eval and loop commands.
6. The 0.5B small-model training set (ExeBench-derived C, assembly, English specs, and `train.jsonl`) and the fine-tuned weights are not published. ExeBench function bodies keep their original GitHub licenses, which are mixed. See docs/big75k-licenses.md and reports/report-12.
