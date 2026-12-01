"""Round 9 GPU stages (run only while ~/gpu.lock is an e2m lock taken by round9_run.sh).

  python -m e2m.loop.round9_gpu train --max-hours H   # D1: QLoRA on runs/round9/pairs.jsonl -> runs/r9-lora/adapter
  python -m e2m.loop.round9_gpu edits --max-hours H   # D2: fine-tuned 7B (4-bit + adapter) edits on held-out, then val
Model: Qwen2.5-Coder-7B-Instruct (the round-8 model), 4-bit NF4. The edit prompt is round9_common.edit_messages for both.
D2 generates k samples, runs the tests in-process, sends tests-passing candidates that beat the bar threshold to a
CPU pool (spawned, no CUDA) for v3.1 acceptance (2,000 inputs, final 5,000), and refines once with test feedback.
Job order: held-out task-goals without a verified round-8 search win, then val ones, then the rest of held-out.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from e2m.loop.guard import check_gpu_lock, hold_requested
from e2m.loop.round7_common import append_jsonl, measure, read_jsonl, strip_asm
from e2m.loop.round9_common import LORA, LORA_PILOT, MODEL, OUT, R8, all_tasks, edit_messages, heldout_ids, r8_verified_search_wins

FAKE = os.environ.get("E2M_R9_FAKE_GEN") == "1"


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}", flush=True)


# ================================================================ D1: train
def train(args) -> int:
    if not FAKE:
        check_gpu_lock()
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from e2m.train.sft_lora import _JsonDataset, _LossJsonl, _PadCollator, _StopCallback, _percentile, _write_svg
    pilot = bool(getattr(args, "pilot", False))
    out = LORA_PILOT if pilot else LORA
    out.mkdir(parents=True, exist_ok=True)
    if (out / "adapter" / "adapter_config.json").is_file() and (not pilot or (out / "pilot.json").is_file()):
        log("train: adapter already exists; skip"); return 0
    rows = read_jsonl(OUT / "pairs.jsonl")
    ho = heldout_ids()
    assert not any(r["task_id"] in ho for r in rows), "held-out leak"
    random.Random(0).shuffle(rows)
    if pilot:
        rows = rows[: args.pilot_n]
        args.epochs = 1.0
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    T = all_tasks()
    items, lengths = [], []
    for r in rows:
        msgs = edit_messages(T[r["task_id"]], r["goal"], r["src_asm"], r["src_val"])
        tgt = f"```asm\n{strip_asm(r['tgt_asm']).strip()}\n```"
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": tgt}], tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if f_ids[: len(p_ids)] != p_ids:
            f_ids = p_ids + tok(tgt + tok.eos_token, add_special_tokens=False)["input_ids"]
        items.append({"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):], "attention_mask": [1] * len(f_ids)})
        lengths.append(len(f_ids))
    max_len = args.max_len
    keep = [x for x in items if len(x["input_ids"]) <= max_len]
    stats = {"model": str(MODEL), "pairs_file": str(OUT / "pairs.jsonl"), "train_examples": len(keep), "dropped_over_max_len": len(items) - len(keep),
             "token_p50": _percentile(lengths, 0.5), "token_p90": _percentile(lengths, 0.9), "max_len": max_len, "epochs": args.epochs,
             "lr": args.lr, "lora_r": 32, "lora_alpha": 64, "lora_dropout": 0.05, "batch_size": 1, "grad_accum": 16,
             "load_4bit": True, "max_hours": args.max_hours, "pilot": pilot, "prompt": "round9_common.edit_messages", "target": "asm"}
    (out / "train_config.json").write_text(json.dumps(stats, indent=2) + "\n")
    log(f"train config {json.dumps(stats)}")
    if FAKE:
        return 0
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.enable_input_require_grads()
    steps = max(1, int(((len(keep) + 15) // 16) * args.epochs))
    targs = TrainingArguments(output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.lr,
                              per_device_train_batch_size=1, gradient_accumulation_steps=16, warmup_steps=max(1, int(0.05 * steps)),
                              weight_decay=0.01, lr_scheduler_type="cosine", bf16=True, logging_steps=5, eval_strategy="no",
                              save_strategy="steps", save_steps=50, save_total_limit=1, report_to=[], seed=0, max_grad_norm=1.0,
                              dataloader_num_workers=0, remove_unused_columns=False, gradient_checkpointing=True, optim="adamw_torch")
    started = time.time()
    stopper = _StopCallback(None, args.max_hours, started)
    trainer = Trainer(model=model, args=targs, train_dataset=_JsonDataset(keep), data_collator=_PadCollator(tok.pad_token_id),
                      processing_class=tok, callbacks=[_LossJsonl(out / "loss.jsonl"), stopper])
    result = trainer.train()
    if stopper.reason == "held":
        log("train: held; checkpoint saved, adapter not written"); return 3
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(out / "adapter")
    _write_svg(out / "loss.jsonl", out / "loss.svg")
    if pilot:
        try:
            pilot_eval(model, tok, out, args)
        except Exception as exc:  # noqa: BLE001
            import traceback; traceback.print_exc()
            (out / "pilot.json").write_text(json.dumps({"pass": False, "error": repr(exc)[:300]}))
            log(f"pilot gate: error {exc!r}; counts as not passed")
    summ = {**stats, "train_loss": float(result.training_loss), "elapsed_s": round(time.time() - started, 1),
            "global_steps": int(result.global_step), "stopped": stopper.reason}
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    log(f"train done {json.dumps(summ)}")
    return 0


def _gen_cached(model, tok, msgs, n, temperature, max_new):
    import torch
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        o = model.generate(**inp, max_new_tokens=max_new, num_return_sequences=n, do_sample=True, temperature=temperature,
                           top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
    return [tok.decode(r[inp["input_ids"].shape[1]:], skip_special_tokens=True) for r in o]


def pilot_eval(model, tok, out, args) -> None:
    """D0 gate: pilot adapter vs the untrained 7B (adapter disabled) on val task-goals. Metrics: assemble+test pass rate per
    sample, and task-goals with a tests-passing sample past the win threshold (v3.1 acceptance is not run here: tests-level)."""
    from e2m.train.format import extract_asm
    bars = {r["task_id"]: r for r in read_jsonl(OUT / "bars.jsonl")}
    T = all_tasks()
    jobs = [j for j in _jobs() if j["split"] == "val"][: args.pilot_val]
    model.eval()
    model.config.use_cache = True
    res = {}
    for name in ("untrained", "pilot"):
        n_s = n_pass = wins = 0
        t0 = time.time()
        for j in jobs:
            task, goal = T[j["task_id"]], j["goal"]
            key = "size" if goal == "size" else "insn"
            bv = j["bar"][key]
            msgs = edit_messages(task, goal, j["bar"]["asm"], bv)
            if name == "untrained":
                with model.disable_adapter():
                    raws = _gen_cached(model, tok, msgs, args.pilot_k, 0.8, 1024)
            else:
                raws = _gen_cached(model, tok, msgs, args.pilot_k, 0.8, 1024)
            won = False
            for raw in raws:
                n_s += 1
                asm = extract_asm(raw)
                m = measure(task, asm, timeout_s=0.5) if asm.strip() else {"passed": False}
                if m["passed"]:
                    n_pass += 1
                    won = won or (m[key] < bv if goal == "size" else m[key] <= 0.9 * bv)
            wins += won
        res[name] = {"samples": n_s, "pass": n_pass, "pass_rate": round(n_pass / max(1, n_s), 4), "qualifying_task_goals": wins,
                     "seconds": round(time.time() - t0, 1)}
        log(f"pilot eval {name}: {res[name]}")
    d_pp = 100 * (res["pilot"]["pass_rate"] - res["untrained"]["pass_rate"])
    uw, pw = res["untrained"]["qualifying_task_goals"], res["pilot"]["qualifying_task_goals"]
    ok = bool(d_pp >= 10.0 and pw >= 1 and pw >= 1.5 * uw)
    res.update({"val_task_goals": len(jobs), "delta_pass_pp": round(d_pp, 2), "rule": ">= +10 pp assemble+test and >= 1.5x qualifying val task-goals (and >= 1)",
                "pass": ok})
    (out / "pilot.json").write_text(json.dumps(res, indent=1))
    log(f"pilot gate: pass={ok} {json.dumps(res)}")


# ================================================================ D2: edits
def _pool_init():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _accept_job(job):
    from e2m.loop import round8_common as rc
    from e2m.loop.round8_common import N_FINAL, N_V3, accept3, tasks_by_id
    rc._CHECKERS.clear()
    tid, goal, cands, bar = job
    t = tasks_by_id()[tid]
    key = "size" if goal == "size" else "insn"
    tallies: dict[str, int] = {}
    best = None
    for c in cands:  # sorted best-first; stop at the first accepted
        a = accept3(t, c["asm"], n=N_V3, seed=c["round"])
        tallies[a["stage"]] = tallies.get(a["stage"], 0) + 1
        if a["accepted"]:
            f = accept3(t, c["asm"], n=N_FINAL, seed=7)
            tallies["final_" + f["stage"]] = tallies.get("final_" + f["stage"], 0) + 1
            if f["accepted"]:
                best = {"asm": c["asm"], "size": f["size"], "insn": f["insn"], "round": c["round"]}
                break
        if len(tallies) and sum(tallies.values()) >= 6:
            break
    return tid, goal, best, tallies


def _jobs(pass_no: int = 1) -> list[dict[str, Any]]:
    bars = {r["task_id"]: r for r in read_jsonl(OUT / "bars.jsonl")}
    r8w = r8_verified_search_wins()
    nm = {(r["task_id"], r["goal"]) for r in read_jsonl(R8 / "search.jsonl") if r.get("near_miss")}
    erows = read_jsonl(OUT / "edits.jsonl")
    done = {(r["task_id"], r["goal"]) for r in erows}
    won_any = {(r["task_id"], r["goal"]) for r in erows if r.get("win")}
    last_pass: dict = {}
    for r in erows:
        k = (r["task_id"], r["goal"]); last_pass[k] = max(last_pass.get(k, 0), int(r.get("pass", 1)))
    tiers: list[list] = [[], [], []]
    for tid, r in bars.items():
        for goal in ("size", "speed"):
            b = r.get(goal)
            if not b or b.get("none_accepted") or not b.get("asm"):
                continue
            if pass_no == 1 and (tid, goal) in done:
                continue
            if pass_no > 1 and ((tid, goal) in won_any or last_pass.get((tid, goal)) != pass_no - 1):
                continue
            won = (tid, goal) in r8w
            tier = (0 if r["split"] == "heldout" else 1) if not won else (2 if r["split"] == "heldout" else 3)
            if tier < 3:
                tiers[tier].append({"split": r["split"], "task_id": tid, "goal": goal, "bar": b, "nm": (tid, goal) in nm})
    for t in tiers:
        t.sort(key=lambda j: (not j["nm"], j["task_id"], j["goal"]))
    out = tiers[0] + tiers[1] + tiers[2]
    lim = int(os.environ.get("E2M_R9_LIMIT", "0") or 0)
    return out[:lim] if lim else out


def edits(args) -> int:
    from e2m.train.format import extract_asm
    if not FAKE:
        check_gpu_lock()
        from e2m.train.eval_generate import _generate, _load_model
    out = OUT / "edits.jsonl"
    r8w = r8_verified_search_wins()
    T = all_tasks()
    log(f"edits: passes={args.passes}, k={args.k} (x pass number), rounds={args.rounds}, cap {args.max_hours} h, untrained={args.untrained}, fake={FAKE}")
    t0 = time.time()
    if FAKE:
        import re
        def gen(msgs, n):
            blocks = re.findall(r"```asm\n(.*?)```", msgs[1]["content"], re.S)
            return [f"```asm\n{blocks[-1]}```" for _ in range(n)]
    else:
        adapter = None if args.untrained else LORA / "adapter"
        if adapter is not None and not (adapter / "adapter_config.json").is_file():
            log("edits: no adapter (training did not finish); refusing to run without --untrained"); return 1
        model, tok = _load_model(MODEL, adapter, load_4bit=True)
        model.eval()
        log(f"model (+adapter unless untrained) loaded in {time.time()-t0:.0f}s")
        def gen(msgs, n):
            return _generate(model, tok, msgs, n=n, temperature=args.temperature, max_new=args.max_new)
    pool = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_pool_init)
    pending = {}
    stats = {"jobs": 0, "submitted": 0}

    def drain(block: bool):
        for k in list(pending):
            f, meta = pending[k]
            if block or f.done():
                try:
                    tid, goal, best, tallies = f.result()
                except Exception as exc:  # noqa: BLE001
                    best, tallies = None, {"error": repr(exc)[:200]}
                key = "size" if meta["goal"] == "size" else "insn"
                bv = meta["bar"][key]
                win = bool(best) and (best[key] < bv if meta["goal"] == "size" else best[key] <= 0.9 * bv)
                row = {**{k2: meta[k2] for k2 in ("split", "task_id", "goal", "n_pass", "n_qual", "gen_seconds", "test_best", "pass")},
                       "bar": bv, "best": best, "best_val": best[key] if best else None, "win": win,
                       "unique_vs_r8": win and (meta["task_id"], meta["goal"]) not in r8w, "accept_tallies": tallies}
                append_jsonl(out, row)
                log(f"  {row['split']} {row['task_id']} {row['goal']}: bar={bv} best={row['best_val']} win={win} unique_vs_r8={row['unique_vs_r8']} {tallies}")
                del pending[k]

    rc = 0
    for pass_no in range(1, args.passes + 1):
        jobs = _jobs(pass_no)
        log(f"edits: pass {pass_no}: {len(jobs)} jobs, k={args.k * pass_no}")
        stop = False
        for j in jobs:
            el = time.time() - t0
            if args.max_hours and el > args.max_hours * 3600:
                log("edits: GPU-hour cap reached; stopping generation"); stop = True; break
            if hold_requested():
                log("edits: hold requested; stopping at task boundary"); rc = 3; stop = True; break
            if not FAKE:
                check_gpu_lock()
            task = T[j["task_id"]]
            goal = j["goal"]
            key = "size" if goal == "size" else "insn"
            bv = j["bar"][key]
            thr_ok = (lambda v: v < bv) if goal == "size" else (lambda v: v <= 0.9 * bv)
            msgs = edit_messages(task, goal, j["bar"]["asm"], bv)
            ts = time.time()
            passing: dict[str, dict] = {}
            n_pass = 0
            for rnd in range(args.rounds + 1):
                best_fail = None
                for raw in gen(msgs, args.k * pass_no):
                    asm = extract_asm(raw)
                    if not asm.strip():
                        continue
                    m = measure(task, asm, timeout_s=0.5)
                    if m["passed"]:
                        n_pass += 1
                        if asm not in passing:
                            passing[asm] = {"asm": asm, "size": m["size"], "insn": m["insn"], "round": rnd}
                    elif best_fail is None:
                        best_fail = (asm, m.get("assemble_error") or m.get("fail") or "")
                qual = [c for c in passing.values() if thr_ok(c[key])]
                if qual or rnd == args.rounds:
                    break
                bp = min(passing.values(), key=lambda c: c[key]) if passing else None
                fb = (f"Your best tests-passing version has {bp[key]} ({'bytes' if goal == 'size' else 'instructions'}); the target is "
                      f"{'below ' + str(bv) if goal == 'size' else 'at most ' + str(int(0.9 * bv))}.\n" if bp else "") + \
                     (f"An attempt failed: {best_fail[1][:300]}\n" if best_fail else "") + \
                     "Try again. Reply with only the complete assembly in one ```asm block."
                shown = bp["asm"] if bp else (best_fail[0] if best_fail else "")
                msgs = msgs + [{"role": "assistant", "content": f"```asm\n{strip_asm(shown).strip()[:3000]}\n```"},
                               {"role": "user", "content": fb}]
            qual = sorted([c for c in passing.values() if thr_ok(c[key])], key=lambda c: c[key])[:4]
            tb = min([c[key] for c in passing.values()], default=None)
            meta = {**j, "pass": pass_no, "n_pass": n_pass, "n_qual": len(qual), "gen_seconds": round(time.time() - ts, 1), "test_best": tb}
            stats["jobs"] += 1
            if qual:
                stats["submitted"] += 1
                pending[(j["task_id"], goal)] = (pool.submit(_accept_job, (j["task_id"], goal, qual, j["bar"])), meta)
            else:
                row = {**{k2: meta[k2] for k2 in ("split", "task_id", "goal", "n_pass", "n_qual", "gen_seconds", "test_best", "pass")},
                       "bar": bv, "best": None, "best_val": None, "win": False, "unique_vs_r8": False, "accept_tallies": {}}
                append_jsonl(out, row)
                log(f"  {j['split']} {j['task_id']} {goal}: bar={bv} tests-best={tb} no candidate past the bar ({n_pass} passing, {row['gen_seconds']}s)")
            drain(False)
        drain(True)
        if pass_no == 1:
            (OUT / "edits_pass1_end.json").write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "complete": not stop}))
        if stop:
            break
    log(f"edits: generation done ({stats}); waiting for {len(pending)} acceptance checks")
    drain(True)
    pool.shutdown()
    log(f"edits: done in {time.time()-t0:.0f}s")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--max-hours", type=float, default=1.0); t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--max-len", type=int, default=3072)
    t.add_argument("--pilot", action="store_true"); t.add_argument("--pilot-n", type=int, default=600)
    t.add_argument("--pilot-val", type=int, default=24); t.add_argument("--pilot-k", type=int, default=4)
    e = sub.add_parser("edits")
    e.add_argument("--max-hours", type=float, default=1.9); e.add_argument("--k", type=int, default=8)
    e.add_argument("--rounds", type=int, default=1); e.add_argument("--temperature", type=float, default=0.8)
    e.add_argument("--max-new", type=int, default=1024); e.add_argument("--workers", type=int, default=6)
    e.add_argument("--passes", type=int, default=3); e.add_argument("--untrained", action="store_true")
    args = p.parse_args(argv)
    return train(args) if args.cmd == "train" else edits(args)


if __name__ == "__main__":
    sys.exit(main())
