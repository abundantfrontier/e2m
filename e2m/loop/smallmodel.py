"""smallmodel-r1: full fine-tune of Qwen2.5-Coder-0.5B-Instruct on runs/smallmodel-r1/train.jsonl, then the repair-pilot
baseline eval (146 held-out task-goals, k=8, T=0.8, 1024 new tokens, round-9 edit prompt) and the direct English->asm
held-out eval. Stages: train | gen | check | verify | english | summary. GPU stages call check_gpu_lock()."""
from __future__ import annotations
import json, math, multiprocessing as mp, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(".")
TAG = os.environ.get("E2M_SM_TAG", "smallmodel-r1")
OUT = ROOT / "runs" / TAG
SAVE_STEPS = int(os.environ.get("E2M_SM_SAVE_STEPS", "1000"))   # resumable partial checkpoint (reboot safety)
os.environ["E2M_RP_OUT"] = str(OUT / "edit")          # repair_pilot verify reads/writes here
BASE = ROOT / "runs" / "models" / "Qwen2.5-Coder-0.5B-Instruct"
CKPT = OUT / "ckpt"
TRAIN_CAP_H = float(os.environ.get("E2M_SM_TRAIN_H", "1.1"))
GEN_CAP_H = float(os.environ.get("E2M_SM_GEN_H", "0.7"))
EPOCHS = float(os.environ.get("E2M_SM_EPOCHS", "2"))
LR = 2e-5
MAX_LEN = 2048
TOK_BUDGET = 16384
MICRO_BUDGET = int(os.environ.get("E2M_SM_MICRO", "4096"))


def log(m):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} [smallmodel] {m}", flush=True)


def gpu_time(stage, sec):
    p = OUT / "gpu_hours.json"
    d = json.loads(p.read_text()) if p.is_file() else {}
    d[stage] = round(sec / 3600, 4)
    p.write_text(json.dumps(d, indent=1) + "\n")


def train(_):
    import torch, numpy as np
    from e2m.loop.guard import check_gpu_lock
    from transformers import AutoModelForCausalLM, AutoTokenizer
    check_gpu_lock()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    items, drop = [], 0
    for l in (OUT / "train.jsonl").open():
        r = json.loads(l)
        msgs = r["messages"]
        p = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        t_ids = tok(msgs[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        if len(ids) > MAX_LEN:
            drop += 1; continue
        items.append((np.asarray(ids, dtype=np.int32), len(p_ids)))   # int32 arrays: ~0.5M examples fit in RAM
    ntok = int(sum(len(i) for i, _ in items))
    log(f"train examples {len(items)} (dropped >{MAX_LEN}: {drop}), tokens/epoch {ntok}")
    PART = OUT / "ckpt-partial"; st0 = json.loads((PART / "state.json").read_text()) if (PART / "state.json").is_file() else None
    model = AutoModelForCausalLM.from_pretrained(PART if st0 else BASE, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(); model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    resume_step, hours_before = 0, 0.0
    if st0:
        opt.load_state_dict(torch.load(PART / "opt.pt", map_location="cuda")); resume_step = st0["step"]; hours_before = st0["hours"]
        log(f"resuming from partial checkpoint at step {resume_step} ({hours_before:.2f} h already)")
    t0 -= hours_before * 3600

    def batches(seed):
        rng = random.Random(seed)
        idx = list(range(len(items))); rng.shuffle(idx)
        out = []
        for c in range(0, len(idx), 256):                 # sort within chunks for low padding
            chunk = sorted(idx[c:c + 256], key=lambda i: len(items[i][0]))
            cur = []
            for i in chunk:
                L = max([len(items[j][0]) for j in cur + [i]])
                if cur and L * (len(cur) + 1) > TOK_BUDGET:
                    out.append(cur); cur = []
                cur.append(i)
            if cur: out.append(cur)
        rng.shuffle(out)
        return out

    nep = math.ceil(EPOCHS)
    plan = [batches(e) for e in range(nep)]
    total = int(sum(len(p) for p in plan[:int(EPOCHS)]) + (EPOCHS - int(EPOCHS)) * len(plan[-1]))
    warm = max(10, total // 30)
    step, losses, stats = 0, [], {"examples": len(items), "dropped_over_max_len": drop, "tokens_per_epoch": ntok, "epochs": EPOCHS,
                                  "lr": LR, "max_len": MAX_LEN, "tok_budget_per_step": TOK_BUDGET, "steps_planned": total,
                                  "full_finetune": True, "base": str(BASE)}
    model.train(); stopped = False
    for ep in range(nep):
        for b in plan[ep]:
            if step >= total: break
            if step < resume_step:
                step += 1; continue
            if time.time() - t0 > TRAIN_CAP_H * 3600:
                stopped = True; break
            nlab = sum(len(items[i][0]) - items[i][1] for i in b)
            micro, cur = [], []
            for i in sorted(b, key=lambda i: len(items[i][0])):
                if cur and max(len(items[j][0]) for j in cur + [i]) * (len(cur) + 1) > MICRO_BUDGET:
                    micro.append(cur); cur = []
                cur.append(i)
            micro.append(cur)
            lr = LR * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
            for g in opt.param_groups: g["lr"] = lr
            tot = 0.0
            for mb in micro:
                L = max(len(items[i][0]) for i in mb)
                ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
                lab = torch.full((len(mb), L), -100, dtype=torch.long)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for k, i in enumerate(mb):
                    x, pl = items[i]
                    ids[k, :len(x)] = torch.tensor(x); att[k, :len(x)] = 1
                    lab[k, pl:len(x)] = torch.tensor(x[pl:])
                w = sum(len(items[i][0]) - items[i][1] for i in mb) / nlab
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss * w
                loss.backward(); tot += loss.item()
                del loss, ids, lab, att
            loss = torch.tensor(tot)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item()); step += 1
            if step % 25 == 0:
                log(f"ep {ep} step {step}/{total} loss {sum(losses[-25:]) / 25:.4f} lr {lr:.2e} {time.time() - t0:.0f}s")
            if step % 300 == 0:
                check_gpu_lock()
            if SAVE_STEPS and step % SAVE_STEPS == 0 and step < total:
                PART.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(PART, safe_serialization=True); torch.save(opt.state_dict(), PART / "opt.pt")
                (PART / "state.json").write_text(json.dumps({"step": step, "hours": (time.time() - t0) / 3600}))
                log(f"partial checkpoint at step {step}")
        model.save_pretrained(CKPT, safe_serialization=True); tok.save_pretrained(CKPT)   # incremental save each epoch
        log(f"saved epoch {ep} checkpoint at step {step}")
        if stopped or step >= total: break
    stats.update({"steps_done": step, "time_cap_hit": stopped, "final_loss_avg25": round(sum(losses[-25:]) / max(1, len(losses[-25:])), 4),
                  "first_loss_avg25": round(sum(losses[:25]) / max(1, len(losses[:25])), 4), "train_hours": round((time.time() - t0) / 3600, 4)})
    (OUT / "train_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    gpu_time("train", time.time() - t0)
    return 0


def gen(_):
    import torch
    from e2m.loop.guard import check_gpu_lock
    from e2m.loop.repair_pilot import K, MAX_NEW, TEMP, jobs
    from e2m.loop.round9_common import all_tasks, edit_messages
    from transformers import AutoModelForCausalLM, AutoTokenizer
    check_gpu_lock()
    t0 = time.time()
    (OUT / "edit").mkdir(parents=True, exist_ok=True)
    raw_f = OUT / "edit" / "raw.jsonl"
    done = set()
    if raw_f.is_file():
        done = {(json.loads(l)["task_id"], json.loads(l)["goal"]) for l in raw_f.open()}
    tok = AutoTokenizer.from_pretrained(CKPT); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(CKPT, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    T = all_tasks(); J = jobs()
    log(f"gen: {len(J)} task-goals k={K} (done {len(done)})")
    todo = [(n, j) for n, j in enumerate(J) if (j["task_id"], j["goal"]) not in done]
    PER = 6                                                   # task-goals per batch -> 48 sequences
    complete = True
    for b in range(0, len(todo), PER):
        if time.time() - t0 > GEN_CAP_H * 3600:
            complete = False; log("gen time cap hit"); break
        check_gpu_lock()
        grp = todo[b:b + PER]
        prompts = []
        for n, j in grp:
            bar = j["bar"]
            msgs = edit_messages(T[j["task_id"]], j["goal"], bar["asm"], bar["size"] if j["goal"] == "size" else bar["insn"])
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        torch.manual_seed(1000 + grp[0][0])
        inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=0.95,
                                 num_return_sequences=K, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        with raw_f.open("a") as f:
            for q, (n, j) in enumerate(grp):
                f.write(json.dumps({"task_id": j["task_id"], "goal": j["goal"], "raws": texts[q * K:(q + 1) * K]}) + "\n")
        log(f"gen {b + len(grp)}/{len(todo)} ({time.time() - t0:.0f}s)")
    gpu_time("gen_edit", time.time() - t0)
    return 0 if complete else 5


def _check_one(row):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from e2m.loop.repair_pilot import jobs, run_candidate, sha
    from e2m.loop.round9_common import all_tasks
    from e2m.train.format import extract_asm
    bars = {(j["task_id"], j["goal"]): j["bar"] for j in jobs()}
    t = all_tasks()[row["task_id"]]
    out = []
    for i, raw in enumerate(row["raws"]):
        asm = extract_asm(raw)
        out.append({"task_id": row["task_id"], "goal": row["goal"], "i": i, "asm": asm, "raw_chars": len(raw), "sha": sha(asm),
                    **run_candidate(t, asm, row["goal"], bars[(row["task_id"], row["goal"])], False)})
    return out


def check(_):
    rows = [json.loads(l) for l in (OUT / "edit" / "raw.jsonl").open()]
    f = OUT / "edit" / "cands.jsonl"
    f.unlink(missing_ok=True)
    with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn")) as pool, f.open("w") as fh:
        for res in pool.map(_check_one, rows):
            for r in res:
                fh.write(json.dumps(r) + "\n")
    log(f"check: {sum(1 for _ in f.open())} candidates")
    return 0


def verify(_):
    from e2m.loop import repair_pilot
    return repair_pilot.verify(None)


def english(_):
    import subprocess
    from e2m.loop.guard import check_gpu_lock
    check_gpu_lock()
    t0 = time.time()
    d = OUT / "english-eval"; d.mkdir(parents=True, exist_ok=True)
    rc = subprocess.call([sys.executable, "-m", "e2m.train.eval_generate", "--model", str(CKPT), "--name", TAG,
                          "--mode", "asm", "--split", "heldout", "--out", str(d / "eval.jsonl"), "--max-hours", "0.5"],
                         stdout=(d / "log").open("a"), stderr=subprocess.STDOUT)
    gpu_time("gen_english", time.time() - t0)
    return rc


def main(argv=None):
    stage = (argv or sys.argv[1:])[0]
    return {"train": train, "gen": gen, "check": check, "verify": verify, "english": english}[stage](None)



# ---------------------------------------------------------------- summary (CPU)
R7B = {"chain_pass": 318, "chains": 1168, "taskgoals_pass": 110, "taskgoals": 146, "chain_wins": 6, "taskgoal_wins": 5,
       "gen_gpu_h": round((1842 + 16) / 3600, 4), "train_gpu_h": 0.0,
       "src": "runs/repair-pilot (baseline arm; phase 1 1842 s + 16 s model load, logs/repair-pilot.log)",
       "english_pass_at_1": 0.0, "english_pass_at_5": 0.0385, "english_src": "runs/base7b/log (78 held-out, untrained 7B)"}


def summary(_):
    from e2m.loop.repair_pilot import jobs
    from e2m.loop.round7_common import read_jsonl
    E = OUT / "edit"
    J = jobs()
    c1 = read_jsonl(E / "cands.jsonl")
    ver = {(r["task_id"], r["sha"]): r for r in read_jsonl(E / "verify.jsonl")}

    def ok(r):
        v = ver.get((r["task_id"], r["sha"]))
        return bool(r["tests_pass"] and v and v["accepted"])

    def win(r):
        return ok(r) and r["qualifies"] and ver[(r["task_id"], r["sha"])].get("final_ok") is True

    tg = {}
    for r in c1:
        d = tg.setdefault((r["task_id"], r["goal"]), {"ok": False, "win": False})
        d["ok"] |= ok(r); d["win"] |= win(r)
    gh = json.loads((OUT / "gpu_hours.json").read_text()) if (OUT / "gpu_hours.json").is_file() else {}
    ts = json.loads((OUT / "train_stats.json").read_text()) if (OUT / "train_stats.json").is_file() else {}
    card = json.loads((OUT / "data_card.json").read_text())
    n = len(c1)
    sm = {"chains": n, "taskgoals": len(J), "taskgoals_generated": len(tg),
          "tests_pass": sum(r["tests_pass"] for r in c1), "chain_pass": sum(ok(r) for r in c1), "chain_wins": sum(win(r) for r in c1),
          "taskgoals_pass": sum(d["ok"] for d in tg.values()), "taskgoal_wins": sum(d["win"] for d in tg.values()),
          "win_taskgoals": sorted(f"{k[0]}/{k[1]}" for k, d in tg.items() if d["win"]),
          "empty_asm": sum(1 for r in c1 if r.get("empty")),
          "train_gpu_h": gh.get("train", 0.0), "gen_gpu_h": gh.get("gen_edit", 0.0), "english_gpu_h": gh.get("gen_english", 0.0)}
    sm["chain_pass_pct"] = round(100 * sm["chain_pass"] / n, 2) if n else 0.0
    sm["total_gpu_h"] = round(sm["train_gpu_h"] + sm["gen_gpu_h"] + sm["english_gpu_h"], 4)
    eng = {}
    try:
        from e2m.train.eval_generate import summarize
        p = OUT / "english-eval" / "eval.jsonl"
        if p.is_file():
            s = summarize(p, TAG, "asm", "heldout")
            eng = {k: s.get(k) for k in ("n", "pass_at_1", "pass_at_5", "size_ratio_vs_gcc_o2", "greedy_categories", "sample_categories")}
    except Exception as exc:  # noqa: BLE001
        eng = {"error": repr(exc)[:200]}

    def per_h(x, h):
        return round(x / h, 2) if h else None
    cmp = {
        "verified_samples_per_eval_gpu_h": {"small": per_h(sm["chain_pass"], sm["gen_gpu_h"]), "7b": per_h(R7B["chain_pass"], R7B["gen_gpu_h"])},
        "verified_samples_per_gpu_h_incl_train": {"small": per_h(sm["chain_pass"], sm["gen_gpu_h"] + sm["train_gpu_h"]),
                                                  "7b": per_h(R7B["chain_pass"], R7B["gen_gpu_h"])},
        "win_taskgoals_per_gpu_h_incl_train": {"small": per_h(sm["taskgoal_wins"], sm["gen_gpu_h"] + sm["train_gpu_h"]),
                                               "7b": per_h(R7B["taskgoal_wins"], R7B["gen_gpu_h"])},
        "chain_wins_per_eval_gpu_h": {"small": per_h(sm["chain_wins"], sm["gen_gpu_h"]), "7b": per_h(R7B["chain_wins"], R7B["gen_gpu_h"])},
    }
    # verdict: does the small model come close (>= 80% of 7B task-goal coverage, or more verified samples per GPU-h incl. train)?
    close = sm["taskgoals_pass"] >= 0.8 * R7B["taskgoals_pass"] or (cmp["verified_samples_per_gpu_h_incl_train"]["small"] or 0) > cmp["verified_samples_per_gpu_h_incl_train"]["7b"]
    verdict = "close: worth a bigger train-our-own test" if close else "not close: no case for a from-scratch run yet"
    res = {"generated": time.strftime("%Y-%m-%d %H:%M %Z"), "model": "Qwen2.5-Coder-0.5B-Instruct, full fine-tune (bf16 autocast)",
           "eval": "repair-pilot baseline protocol: 146 held-out task-goals, k=8, T=0.8, top_p 0.95, 1024 new tokens, round-9 edit prompt; "
                   "verified = all tests + v3.1 (2,000 inputs); win = verified + beats bar + 5,000-input recheck",
           "data_card": card, "train": ts, "small": sm, "untrained_7b": R7B, "english_heldout": eng, "per_gpu_hour": cmp, "verdict": verdict}
    (OUT / "RESULTS.json").write_text(json.dumps(res, indent=1) + "\n")
    r1 = {}
    if TAG != "smallmodel-r1" and (ROOT / "runs" / "smallmodel-r1" / "RESULTS.json").is_file():
        r1 = json.loads((ROOT / "runs" / "smallmodel-r1" / "RESULTS.json").read_text())
        res["smallmodel_r1"] = {"small": r1.get("small"), "english_heldout": r1.get("english_heldout"), "per_gpu_hour": r1.get("per_gpu_hour")}
        (OUT / "RESULTS.json").write_text(json.dumps(res, indent=1) + "\n")
    L = [f"# {TAG}: is a small fine-tuned model competitive with the untrained 7B?", "",
         f"Generated {res['generated']}. {res['model']}, trained on runs/{TAG}/train.jsonl, then evaluated with the repair-pilot baseline protocol.", "",
         f"**Verdict: {verdict}.**", "",
         "## Training data (no held-out tasks)", "",
         f"- Edit pairs (round-9 verified): {card['A_edit_pairs']['kept']} ({card['A_edit_pairs']['by_split']}).",
         f"- English->asm (passes all tests in Unicorn): {card['B_english_asm']['kept']} examples" + (f" from {card['B_english_asm'].get('programs')} unique programs, variants {card['B_english_asm'].get('variants')}." if card['B_english_asm'].get('programs') else " (train-split tasks)."),
         f"- Synthetic (English, program, input, output) from Unicorn runs: {card['C_synthetic_io']['kept']} over {card['C_synthetic_io']['tasks']} tasks.",
         f"- Held-out task ids in train: {card['final_checks']['heldout_task_ids_in_train']}; leakage drops (name, C exact, C difflib >= 0.92, spec >= 0.9): {card['B_english_asm']['leak_dropped']}.",
         f"- Training: {ts.get('steps_done')} steps of {ts.get('steps_planned')}, {ts.get('epochs')} epochs, loss {ts.get('first_loss_avg25')} -> {ts.get('final_loss_avg25')}, time cap hit: {ts.get('time_cap_hit')}.", "",
         "## Held-out edit task (146 task-goals, k=8)", "",
         "| | Small 0.5B FT | Untrained 7B (repair pilot) |", "|---|---:|---:|",
         f"| Verified pass (chains) | {sm['chain_pass']}/{n} ({sm['chain_pass_pct']}%) | 318/1168 (27.23%) |",
         f"| Task-goals with a verified pass | {sm['taskgoals_pass']}/{len(J)} | 110/146 |",
         f"| Verified wins (chains) | {sm['chain_wins']} | 6 |",
         f"| Task-goals with a verified win | {sm['taskgoal_wins']} | 5 |",
         f"| GPU-h train | {sm['train_gpu_h']} | 0 |", f"| GPU-h eval (edit) | {sm['gen_gpu_h']} | {R7B['gen_gpu_h']} |",
         f"| Verified samples / eval GPU-h | {cmp['verified_samples_per_eval_gpu_h']['small']} | {cmp['verified_samples_per_eval_gpu_h']['7b']} |",
         f"| Verified samples / GPU-h incl. train | {cmp['verified_samples_per_gpu_h_incl_train']['small']} | {cmp['verified_samples_per_gpu_h_incl_train']['7b']} |",
         f"| Win task-goals / GPU-h incl. train | {cmp['win_taskgoals_per_gpu_h_incl_train']['small']} | {cmp['win_taskgoals_per_gpu_h_incl_train']['7b']} |", "",
         f"Small-model wins: {', '.join(sm['win_taskgoals']) or 'none'}. Tests-only pass: {sm['tests_pass']}; empty replies: {sm['empty_asm']}.", "",
         "## Direct English->asm held-out (78 tasks, eval_generate, tests only)", "",
         f"- Small: pass@1 {eng.get('pass_at_1')}, pass@5 {eng.get('pass_at_5')}, GPU-h {sm['english_gpu_h']}. Untrained 7B (runs/base7b): pass@1 0.0, pass@5 0.0385.",
         f"- Small greedy categories: {eng.get('greedy_categories')}.", "",
         *([ "## Versus smallmodel-r1 (9,126 examples, 2,936 tasks)", "",
             "| | r1 0.5B | this run 0.5B | untrained 7B |", "|---|---:|---:|---:|",
             f"| Verified pass (chains) | {r1['small']['chain_pass']}/{r1['small']['chains']} ({r1['small']['chain_pass_pct']}%) | {sm['chain_pass']}/{n} ({sm['chain_pass_pct']}%) | 318/1168 (27.23%) |",
             f"| Task-goals with a verified pass | {r1['small']['taskgoals_pass']} | {sm['taskgoals_pass']} | 110 |",
             f"| Task-goals with a verified win | {r1['small']['taskgoal_wins']} | {sm['taskgoal_wins']} | 5 |",
             f"| GPU-h total | {r1['small']['total_gpu_h']} | {sm['total_gpu_h']} | {R7B['gen_gpu_h']} |",
             f"| Verified samples / GPU-h incl. train | {r1['per_gpu_hour']['verified_samples_per_gpu_h_incl_train']['small']} | {cmp['verified_samples_per_gpu_h_incl_train']['small']} | {cmp['verified_samples_per_gpu_h_incl_train']['7b']} |",
             f"| Win task-goals / GPU-h incl. train | {r1['per_gpu_hour']['win_taskgoals_per_gpu_h_incl_train']['small']} | {cmp['win_taskgoals_per_gpu_h_incl_train']['small']} | {cmp['win_taskgoals_per_gpu_h_incl_train']['7b']} |",
             f"| English->asm pass@1 / pass@5 | {r1['english_heldout'].get('pass_at_1')} / {r1['english_heldout'].get('pass_at_5')} | {eng.get('pass_at_1')} / {eng.get('pass_at_5')} | 0.0 / 0.0385 |", ""] if r1 else []),
         "## Caveats", "",
         "- The 7B's GPU-hours are eval only (it was not trained); the small model's include training. Both are lock-held wall-clock hours on the same RTX 3090; the 7B ran 4-bit, the 0.5B bf16 with batched generation, so per-hour speed is partly an implementation difference.",
         "- Wins are verified + beat the compiler bar + 5,000-input v3.1 recheck; the round-9 holdout-checker audit was not re-run here.",
         f"- Val task ids in training: {card['final_checks']['val_task_ids_in_train']}, only via round-9 edit pairs (val is not used in this eval).", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L))
    log("summary written")
    return 0


_STAGES = {"summary": summary}
_old_main = main


def main(argv=None):  # noqa: F811
    stage = (argv or sys.argv[1:])[0]
    return _STAGES[stage](None) if stage in _STAGES else _old_main(argv)


if __name__ == "__main__":
    sys.exit(main())
