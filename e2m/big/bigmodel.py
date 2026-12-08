"""bigmodel-r3: bigger models on the smallmodel-r2 data (runs/smallmodel-r2/train.jsonl).
Arm a7b: Qwen2.5-Coder-7B-Instruct QLoRA (nf4, bf16 compute). Arm b15: Qwen2.5-Coder-1.5B-Instruct full fine-tune
(fp32 master weights, bf16 autocast, gradient checkpointing, bitsandbytes paged AdamW 8-bit).
Stages (python -m e2m.big.bigmodel <stage> [arm]):
  prep            CPU: tokenize the r2 train set once -> runs/bigmodel-r3/tok.npz
  probe <arm>     GPU: N training steps on real batches, reports non-pad tokens/s and peak memory (no checkpoint kept)
  select <arm>    CPU: pick the training subset that fits E2M_BIG_TRAIN_H at the probed tokens/s -> <arm>/select.json, data_card.json
  train <arm>     GPU: train on the selection; resumable from <arm>/ckpt-partial (time-based saves)
  gen <arm>       GPU: repair-pilot baseline edit eval (146 task-goals, k=8, T=0.8, top_p .95, 1024 new) -> <arm>/edit/raw.jsonl
  english <arm>   GPU: eval_generate asm heldout (78 tasks)
  check <arm>     CPU: tests per candidate -> <arm>/edit/cands.jsonl
  verify <arm>    CPU: v3.1 (2,000 inputs) + 5,000-input recheck for qualifying -> <arm>/edit/verify.jsonl
  summary         CPU: SUMMARY.md / RESULTS.json comparing untrained 7B, r1 0.5B, r2 0.5B, a7b, b15
GPU stages call check_gpu_lock()."""
from __future__ import annotations
import json, math, multiprocessing as mp, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(".")
R3 = ROOT / "runs" / "bigmodel-r3"
SRC = ROOT / "runs" / "smallmodel-r2" / "train.jsonl"
MODELS = ROOT / "runs" / "models"
MAX_LEN = 2048
ARMS = {
    "a7b": {"base": MODELS / "Qwen2.5-Coder-7B-Instruct", "mode": "qlora", "lr": 1e-4, "rank": 64, "alpha": 128,
            "tok_budget": 16384, "micro": int(os.environ.get("E2M_BIG_MICRO_A", "4096")), "label": "7B QLoRA"},
    "b15": {"base": MODELS / "Qwen2.5-Coder-1.5B-Instruct", "mode": "full8bit", "lr": 1e-5,
            "tok_budget": 16384, "micro": int(os.environ.get("E2M_BIG_MICRO_B", "2048")), "label": "1.5B full FT"},
}


def arm_dir(arm):
    return R3 / arm


def log(m):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} [bigmodel-r3] {m}", flush=True)


def gpu_time(arm, stage, sec, add=False):
    p = arm_dir(arm) / "gpu_hours.json"
    d = json.loads(p.read_text()) if p.is_file() else {}
    d[stage] = round((d.get(stage, 0.0) if add else 0.0) + sec / 3600, 4)
    p.write_text(json.dumps(d, indent=1) + "\n")


# ---------------------------------------------------------------- prep (CPU)
def prep(_arm=None):
    import numpy as np
    from transformers import AutoTokenizer
    f = R3 / "tok.npz"
    if f.is_file():
        log("prep: tok.npz exists"); return 0
    tok = AutoTokenizer.from_pretrained(ARMS["a7b"]["base"])
    ids, offs, plen, src, tid = [], [0], [], [], []
    n = 0
    for l in SRC.open():
        r = json.loads(l); msgs = r["messages"]
        p = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        t_ids = tok(msgs[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        x = p_ids + t_ids
        ids.append(np.asarray(x, dtype=np.int32)); offs.append(offs[-1] + len(x)); plen.append(len(p_ids))
        src.append(r["src"]); tid.append(r["task_id"]); n += 1
        if n % 50000 == 0: log(f"prep {n}")
    np.savez(R3 / "tok.tmp.npz", ids=np.concatenate(ids), offs=np.asarray(offs, dtype=np.int64), plen=np.asarray(plen, dtype=np.int32),
             src=np.asarray(src), tid=np.asarray(tid))
    os.replace(R3 / "tok.tmp.npz", f)
    log(f"prep: {n} examples, {offs[-1]} tokens"); return 0


def load_tok():
    import numpy as np
    z = np.load(R3 / "tok.npz")
    return z["ids"], z["offs"], z["plen"], z["src"], z["tid"]


# ---------------------------------------------------------------- selection (CPU)
def _select_indices(arm, budget_tokens, seed=1234):
    """deterministic subset under a token budget (real tokens, examples <= MAX_LEN).
    a7b: all edit pairs, 10k synthetic I/O, then per program 1 variant (gcc-O2 > clang-O2 > gcc-O1 > gcc-Os), then a 2nd (gcc-Os, or
         the next O2-family one), each tier over programs in random order, until the budget is used; never -O0.
    b15: everything except tiers dropped from the end: gcc-O0 first, then synthetic beyond 20k, then 3rd+ variants."""
    import numpy as np
    _, offs, plen, src, tid = load_tok()
    L = np.diff(offs)
    ok = L <= MAX_LEN
    rng = random.Random(seed)
    by_prog = {}
    edits, synth = [], []
    for i in range(len(L)):
        if not ok[i]: continue
        s = str(src[i])
        if s == "edit": edits.append(i)
        elif s == "synthetic_io": synth.append(i)
        else: by_prog.setdefault(str(tid[i]), {})[s.split(":", 1)[1]] = i
    rng.shuffle(synth)
    progs = sorted(by_prog); rng.shuffle(progs)
    pref1 = ["gcc-O2", "clang-O2", "gcc-O1", "gcc-Os"]
    v1, v2, v3, v0 = [], [], [], []
    for p in progs:
        d = by_prog[p]
        first = next((v for v in pref1 if v in d), None)
        if first: v1.append(d[first])
        second = "gcc-Os" if first != "gcc-Os" and "gcc-Os" in d else next((v for v in pref1 if v in d and v != first), None)
        if second: v2.append(d[second])
        for v in pref1:
            if v in d and v not in (first, second): v3.append(d[v])
        if "gcc-O0" in d: v0.append(d["gcc-O0"])
    if arm == "a7b":
        tiers = [("edit", edits), ("synthetic_io", synth[:10000]), ("variant1", v1), ("variant2", v2)]
    else:
        tiers = [("edit", edits), ("synthetic_io", synth[:20000]), ("variant1", v1), ("variant2", v2), ("variant3plus", v3),
                 ("synthetic_io_rest", synth[20000:]), ("gcc-O0", v0)]
    sel, used, card = [], 0, {}
    for name, idx in tiers:
        k = 0
        for i in idx:
            if used + L[i] > budget_tokens: break
            sel.append(int(i)); used += int(L[i]); k += 1
        card[name] = {"kept": k, "available": len(idx)}
        if k < len(idx): break
    from collections import Counter
    vc = Counter(str(src[i]) for i in sel)
    return sel, {"budget_tokens": int(budget_tokens), "tokens": int(used), "examples": len(sel), "tiers": card,
                 "by_src": dict(sorted(vc.items())), "programs": len({str(tid[i]) for i in sel if str(src[i]).startswith("english_asm")}),
                 "dropped_over_max_len": int((~ok).sum()), "seed": seed}


def select(arm):
    d = arm_dir(arm); d.mkdir(parents=True, exist_ok=True)
    pr = json.loads((d / "probe.json").read_text())
    hours = float(os.environ.get("E2M_BIG_TRAIN_H", "10.5"))
    tps = pr["tokens_per_s"] * 0.95                       # 5% margin for checkpoint saves / long-batch variance
    sel, card = _select_indices(arm, tps * hours * 3600)
    card.update({"train_hours_target": hours, "probe_tokens_per_s": pr["tokens_per_s"], "src": str(SRC.relative_to(ROOT))})
    (d / "select.json").write_text(json.dumps({"indices": sel}) + "\n")
    r2 = json.loads((ROOT / "runs" / "smallmodel-r2" / "data_card.json").read_text())
    r2["bigmodel_r3_selection"] = card
    (d / "data_card.json").write_text(json.dumps(r2, indent=1) + "\n")
    log(f"select {arm}: {json.dumps(card)}"); return 0


# ---------------------------------------------------------------- model
def build_model(arm, resume_dir=None):
    import torch
    from transformers import AutoModelForCausalLM
    A = ARMS[arm]
    if A["mode"] == "qlora":
        from transformers import BitsAndBytesConfig
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(A["base"], quantization_config=q, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
        if resume_dir:
            m = PeftModel.from_pretrained(m, resume_dir, is_trainable=True)
        else:
            m = get_peft_model(m, LoraConfig(r=A["rank"], lora_alpha=A["alpha"], lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=A["lr"], weight_decay=0.0, betas=(0.9, 0.999))
    else:
        import bitsandbytes as bnb
        m = AutoModelForCausalLM.from_pretrained(resume_dir or A["base"], torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = list(m.parameters())
        opt = bnb.optim.PagedAdamW8bit(params, lr=A["lr"], weight_decay=0.0, betas=(0.9, 0.95))
    m.config.use_cache = False
    return m, opt, params


def _batches(lens, order_seed):
    rng = random.Random(order_seed)
    idx = list(range(len(lens))); rng.shuffle(idx)
    out = []
    for c in range(0, len(idx), 256):
        chunk = sorted(idx[c:c + 256], key=lambda i: lens[i]); cur = []
        for i in chunk:
            Lm = max([lens[j] for j in cur + [i]])
            if cur and Lm * (len(cur) + 1) > 16384:
                out.append(cur); cur = []
            cur.append(i)
        if cur: out.append(cur)
    rng.shuffle(out)
    return out


def _step(model, opt, params, items, b, micro_budget, pad_id, lr):
    import torch
    nlab = sum(len(items[i][0]) - items[i][1] for i in b)
    micro, cur = [], []
    for i in sorted(b, key=lambda i: len(items[i][0])):
        if cur and max(len(items[j][0]) for j in cur + [i]) * (len(cur) + 1) > micro_budget:
            micro.append(cur); cur = []
        cur.append(i)
    micro.append(cur)
    for g in opt.param_groups: g["lr"] = lr
    tot = 0.0
    for mb in micro:
        Lm = max(len(items[i][0]) for i in mb)
        ids = torch.full((len(mb), Lm), pad_id, dtype=torch.long); lab = torch.full((len(mb), Lm), -100, dtype=torch.long)
        att = torch.zeros((len(mb), Lm), dtype=torch.long)
        for k, i in enumerate(mb):
            x, pl = items[i]
            ids[k, :len(x)] = torch.from_numpy(x.astype("int64")); att[k, :len(x)] = 1
            lab[k, pl:len(x)] = torch.from_numpy(x[pl:].astype("int64"))
        w = sum(len(items[i][0]) - items[i][1] for i in mb) / nlab
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss * w
        loss.backward(); tot += loss.item()
        del loss, ids, lab, att
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    return tot


def _items(sel):
    ids, offs, plen, _, _ = load_tok()
    return [(ids[offs[i]:offs[i + 1]], int(plen[i])) for i in sel]


def probe(arm):
    import torch
    from e2m.loop.guard import check_gpu_lock
    from transformers import AutoTokenizer
    check_gpu_lock()
    d = arm_dir(arm); d.mkdir(parents=True, exist_ok=True)
    A = ARMS[arm]; n_steps = int(os.environ.get("E2M_BIG_PROBE_STEPS", "24"))
    sel, _ = _select_indices("b15", 10 ** 12)          # sample batches from the full distribution
    rng = random.Random(7); sel = rng.sample(sel, 40000)
    items = _items(sel)
    tok = AutoTokenizer.from_pretrained(A["base"])
    t0 = time.time(); model, opt, params = build_model(arm); load_s = time.time() - t0
    model.train(); torch.cuda.reset_peak_memory_stats()
    plan = _batches([len(x) for x, _ in items], 3)
    toks, t_meas, losses = 0, None, []
    for s, b in enumerate(plan[:n_steps]):
        if s == 4: torch.cuda.synchronize(); t_meas = time.time(); toks = 0
        losses.append(_step(model, opt, params, items, b, A["micro"], tok.pad_token_id, A["lr"] * 0.1))
        toks += sum(len(items[i][0]) for i in b)
        if s % 4 == 3: log(f"probe {arm} step {s + 1}/{n_steps} loss {losses[-1]:.3f}")
    torch.cuda.synchronize(); el = time.time() - t_meas
    r = {"arm": arm, "steps_timed": n_steps - 4, "tokens_timed": toks, "seconds": round(el, 1), "tokens_per_s": round(toks / el, 1),
         "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "load_s": round(load_s, 1), "micro": A["micro"],
         "losses": [round(x, 3) for x in losses]}
    (d / "probe.json").write_text(json.dumps(r, indent=1) + "\n")
    log(f"probe result {json.dumps(r)}"); return 0


def train(arm):
    import torch
    from e2m.loop.guard import check_gpu_lock
    from transformers import AutoTokenizer
    check_gpu_lock()
    A = ARMS[arm]; d = arm_dir(arm); CK = d / "ckpt"; PART = d / "ckpt-partial"
    cap_h = float(os.environ.get("E2M_BIG_TRAIN_CAP_H", "12"))
    save_s = int(os.environ.get("E2M_BIG_SAVE_S", "1800"))
    sel = json.loads((d / "select.json").read_text())["indices"]
    items = _items(sel)
    tok = AutoTokenizer.from_pretrained(A["base"])
    st0 = json.loads((PART / "state.json").read_text()) if (PART / "state.json").is_file() else None
    t_start = time.time()
    model, opt, params = build_model(arm, PART if st0 else None)
    resume_step, hours_before = 0, 0.0
    if st0:
        opt.load_state_dict(torch.load(PART / "opt.pt", map_location="cuda")); resume_step = st0["step"]; hours_before = st0["hours"]
        log(f"resuming {arm} at step {resume_step} ({hours_before:.2f} h already)")
    t0 = t_start - hours_before * 3600
    plan = _batches([len(x) for x, _ in items], 0)
    total = len(plan); warm = max(10, total // 30)
    ntok = int(sum(len(x) for x, _ in items))
    stats = {"arm": arm, "label": A["label"], "base": str(A["base"]), "mode": A["mode"], "examples": len(items), "tokens": ntok, "epochs": 1,
             "lr": A["lr"], "schedule": "linear warmup (total/30 steps) then cosine to 0.1x", "max_len": MAX_LEN, "tok_budget_per_step": 16384,
             "micro_tokens": A["micro"], "steps_planned": total, "grad_clip": 1.0, "gradient_checkpointing": True}
    if A["mode"] == "qlora":
        stats.update({"lora_rank": A["rank"], "lora_alpha": A["alpha"], "lora_dropout": 0.0, "quant": "nf4 double-quant, bf16 compute",
                      "target_modules": "all attention + MLP projections", "optimizer": "AdamW (0.9, 0.999), LoRA params only",
                      "trainable_params": sum(p.numel() for p in params)})
    else:
        stats.update({"optimizer": "bitsandbytes PagedAdamW8bit (0.9, 0.95)", "weights": "fp32 master, bf16 autocast", "trainable_params": sum(p.numel() for p in params)})
    log(f"train {arm}: {len(items)} examples, {ntok} tokens, {total} steps")
    model.train(); losses = []; step = 0; stopped = False; last_save = time.time()

    def save_partial():
        PART.mkdir(parents=True, exist_ok=True)
        tmp = PART / "state.json.tmp"
        model.save_pretrained(PART, safe_serialization=True); torch.save(opt.state_dict(), PART / "opt.pt")
        tmp.write_text(json.dumps({"step": step, "hours": (time.time() - t0) / 3600})); os.replace(tmp, PART / "state.json")
        log(f"partial checkpoint at step {step}")

    for b in plan:
        if step < resume_step:
            step += 1; continue
        if time.time() - t0 > cap_h * 3600:
            stopped = True; log("train time cap hit"); break
        lr = A["lr"] * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
        losses.append(_step(model, opt, params, items, b, A["micro"], tok.pad_token_id, lr)); step += 1
        if step % 25 == 0:
            el = time.time() - t0
            log(f"{arm} step {step}/{total} loss {sum(losses[-25:]) / len(losses[-25:]):.4f} lr {lr:.2e} {el:.0f}s eta {el / step * (total - step) / 3600:.2f}h")
        if step % 100 == 0: check_gpu_lock()
        if save_s and time.time() - last_save > save_s and step < total:
            save_partial(); last_save = time.time()
    model.save_pretrained(CK, safe_serialization=True); tok.save_pretrained(CK)
    stats.update({"steps_done": step, "time_cap_hit": stopped, "first_loss_avg25": round(sum(losses[:25]) / max(1, len(losses[:25])), 4) if not st0 else None,
                  "final_loss_avg25": round(sum(losses[-25:]) / max(1, len(losses[-25:])), 4), "train_hours": round((time.time() - t0) / 3600, 4),
                  "resumed_from_step": resume_step})
    prev = json.loads((d / "train_stats.json").read_text()) if (d / "train_stats.json").is_file() else {}
    if st0 and prev.get("first_loss_avg25"): stats["first_loss_avg25"] = prev["first_loss_avg25"]
    (d / "train_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    gpu_time(arm, "train", time.time() - t0)
    log(f"train {arm} done: {json.dumps(stats)}"); return 0


# ---------------------------------------------------------------- evals
def _load_eval(arm):
    import torch
    from e2m.train.eval_generate import _load_model
    A = ARMS[arm]; CK = arm_dir(arm) / "ckpt"
    if A["mode"] == "qlora":
        return _load_model(A["base"], CK, load_4bit=True)
    return _load_model(CK, None, load_4bit=False)


def _is_oom(exc):
    m = str(exc)
    return isinstance(exc, MemoryError) or "out of memory" in m.lower() or "nvmlInit_v2_" in m


def gen(arm):
    import torch
    from e2m.loop.guard import check_gpu_lock
    from e2m.loop.repair_pilot import K, MAX_NEW, TEMP, jobs
    from e2m.loop.round9_common import all_tasks, edit_messages
    check_gpu_lock()
    t0 = time.time(); d = arm_dir(arm); (d / "edit").mkdir(parents=True, exist_ok=True)
    cap_h = float(os.environ.get("E2M_BIG_GEN_H", "2.5"))
    raw_f = d / "edit" / "raw.jsonl"; lay_f = d / "edit" / "gen_layout.jsonl"
    done = {(json.loads(l)["task_id"], json.loads(l)["goal"]) for l in raw_f.open()} if raw_f.is_file() else set()
    model, tok = _load_eval(arm); tok.padding_side = "left"
    T = all_tasks(); J = jobs()
    todo = [(n, j) for n, j in enumerate(J) if (j["task_id"], j["goal"]) not in done]
    log(f"gen {arm}: {len(J)} task-goals k={K} (done {len(done)})")
    PER = int(os.environ.get("E2M_BIG_GEN_PER", "6" if arm != "a7b" else "3"))
    # E2M_BIG_GEN_SUBS: candidate sub-batch sizes (samples per task-goal) tried in order, largest first, e.g. "8,4,1".
    # Default "8": the original single call, no retry (behaviour unchanged). Seeds: original = manual_seed(1000 + first job index);
    # sub-call s of a task-goal uses manual_seed(1000 + n*100 + s) only when splitting was needed (recorded in gen_layout.jsonl).
    SUBS = [int(x) for x in os.environ.get("E2M_BIG_GEN_SUBS", str(K)).split(",")]

    def run(prompt, n_ret, seed):
        torch.manual_seed(seed)
        inp = tok([prompt], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=0.95,
                                 num_return_sequences=n_ret, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        r = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        del out, inp
        return r

    def one_taskgoal(n, j):
        bar = j["bar"]
        msgs = edit_messages(T[j["task_id"]], j["goal"], bar["asm"], bar["size"] if j["goal"] == "size" else bar["insn"])
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        plen = len(tok(prompt, add_special_tokens=False)["input_ids"])
        for sub in SUBS:
            try:
                texts = []
                for s in range(0, K, sub):
                    seed = 1000 + n if (sub >= K) else 1000 + n * 100 + s // sub
                    texts += run(prompt, min(sub, K - s), seed)
                    torch.cuda.empty_cache()
                return texts, sub, plen
            except RuntimeError as exc:
                if not _is_oom(exc) or sub == SUBS[-1]:
                    raise
                log(f"gen {arm}: OOM on job {n} {j['task_id']}/{j['goal']} (prompt {plen} tok) at {sub} samples/call; retrying smaller")
                torch.cuda.empty_cache()

    complete = True; ndone = 0
    for b in range(0, len(todo), PER):
        if time.time() - t0 > cap_h * 3600:
            complete = False; log("gen time cap hit"); break
        check_gpu_lock()
        grp = todo[b:b + PER]
        if PER > 1 and SUBS == [K]:
            # original path: several task-goals in one batched call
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
            res = [(texts[q * K:(q + 1) * K], K, None) for q in range(len(grp))]
        else:
            res = [one_taskgoal(n, j) for n, j in grp]
        with raw_f.open("a") as f, lay_f.open("a") as g:
            for (n, j), (texts, sub, plen) in zip(grp, res):
                assert len(texts) == K, (j["task_id"], len(texts))
                f.write(json.dumps({"task_id": j["task_id"], "goal": j["goal"], "raws": texts}) + "\n")
                g.write(json.dumps({"task_id": j["task_id"], "goal": j["goal"], "job_index": n, "samples_per_call": sub, "prompt_tokens": plen}) + "\n")
        ndone += len(grp)
        log(f"gen {arm} {ndone}/{len(todo)} ({time.time() - t0:.0f}s) layout={[r[1] for r in res]}")
    gpu_time(arm, "gen_edit", time.time() - t0, add=True)
    return 0 if complete else 5


def english(arm):
    import subprocess
    from e2m.loop.guard import check_gpu_lock
    check_gpu_lock()
    t0 = time.time(); A = ARMS[arm]; d = arm_dir(arm) / "english-eval"; d.mkdir(parents=True, exist_ok=True)
    CK = arm_dir(arm) / "ckpt"
    args = (["--model", str(A["base"]), "--adapter", str(CK), "--4bit"] if A["mode"] == "qlora" else ["--model", str(CK)])
    rc = subprocess.call([sys.executable, "-m", "e2m.train.eval_generate", *args, "--name", f"bigmodel-r3-{arm}", "--mode", "asm",
                          "--split", "heldout", "--out", str(d / "eval.jsonl"), "--max-hours", os.environ.get("E2M_BIG_ENG_H", "1.5")],
                         stdout=(d / "log").open("a"), stderr=subprocess.STDOUT)
    gpu_time(arm, "gen_english", time.time() - t0, add=True)
    return rc


def _check_one(row):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from e2m.loop.smallmodel import _check_one as c1
    return c1(row)


def check(arm):
    E = arm_dir(arm) / "edit"
    rows = [json.loads(l) for l in (E / "raw.jsonl").open()]
    f = E / "cands.jsonl"; f.unlink(missing_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("E2M_BIG_CPU", "8")), mp_context=mp.get_context("spawn")) as pool, f.open("w") as fh:
        for res in pool.map(_check_one, rows):
            for r in res: fh.write(json.dumps(r) + "\n")
    log(f"check {arm}: {sum(1 for _ in f.open())} candidates"); return 0


def verify(arm):
    os.environ["E2M_RP_OUT"] = str(arm_dir(arm) / "edit")
    os.environ.setdefault("E2M_RP_WORKERS", os.environ.get("E2M_BIG_CPU", "8"))
    from e2m.loop import repair_pilot
    return repair_pilot.verify(None)


# ---------------------------------------------------------------- summary (CPU)
def _arm_metrics(arm):
    from e2m.loop.repair_pilot import jobs
    from e2m.loop.round7_common import read_jsonl
    d = arm_dir(arm); E = d / "edit"
    if not (E / "cands.jsonl").is_file() or not (E / "verify.jsonl").is_file():
        return None
    J = jobs(); c1 = read_jsonl(E / "cands.jsonl")
    ver = {(r["task_id"], r["sha"]): r for r in read_jsonl(E / "verify.jsonl")}
    ok = lambda r: bool(r["tests_pass"] and (v := ver.get((r["task_id"], r["sha"]))) and v["accepted"])
    win = lambda r: ok(r) and r["qualifies"] and ver[(r["task_id"], r["sha"])].get("final_ok") is True
    tg = {}
    for r in c1:
        x = tg.setdefault((r["task_id"], r["goal"]), {"ok": False, "win": False}); x["ok"] |= ok(r); x["win"] |= win(r)
    gh = json.loads((d / "gpu_hours.json").read_text()) if (d / "gpu_hours.json").is_file() else {}
    n = len(c1)
    m = {"chains": n, "taskgoals": len(J), "taskgoals_generated": len(tg), "tests_pass": sum(r["tests_pass"] for r in c1),
         "chain_pass": sum(ok(r) for r in c1), "chain_wins": sum(win(r) for r in c1), "taskgoals_pass": sum(x["ok"] for x in tg.values()),
         "taskgoal_wins": sum(x["win"] for x in tg.values()), "win_taskgoals": sorted(f"{k[0]}/{k[1]}" for k, x in tg.items() if x["win"]),
         "empty_asm": sum(1 for r in c1 if r.get("empty")), "train_gpu_h": gh.get("train", 0.0), "gen_gpu_h": gh.get("gen_edit", 0.0),
         "english_gpu_h": gh.get("gen_english", 0.0)}
    m["chain_pass_pct"] = round(100 * m["chain_pass"] / n, 2) if n else 0.0
    m["total_gpu_h"] = round(m["train_gpu_h"] + m["gen_gpu_h"] + m["english_gpu_h"], 4)
    eng = {}
    try:
        from e2m.train.eval_generate import summarize
        p = d / "english-eval" / "eval.jsonl"
        if p.is_file():
            s = summarize(p, f"bigmodel-r3-{arm}", "asm", "heldout")
            eng = {k: s.get(k) for k in ("n", "pass_at_1", "pass_at_5", "size_ratio_vs_gcc_o2", "greedy_categories")}
    except Exception as exc:  # noqa: BLE001
        eng = {"error": repr(exc)[:200]}
    m["english_heldout"] = eng
    return m


def _layout_note(arm):
    f = arm_dir(arm) / "edit" / "gen_layout.jsonl"
    if not f.is_file():
        return "(per-call layout not recorded)"
    from collections import Counter
    c = Counter(json.loads(l)["samples_per_call"] for l in f.open())
    return "Samples per generate call for the rerun task-goals: " + ", ".join(f"{v} task-goals at {k} samples/call" for k, v in sorted(c.items(), reverse=True)) + "."


def summary(_arm=None):
    from e2m.loop.smallmodel import R7B
    ph = lambda x, h: round(x / h, 2) if h else None
    rows = {"untrained_7b": {**R7B, "chain_pass_pct": 27.23, "total_gpu_h": R7B["gen_gpu_h"], "label": "Untrained 7B (4-bit)",
                             "english_heldout": {"pass_at_1": 0.0, "pass_at_5": 0.0385}}}
    for tag, lab in (("smallmodel-r1", "r1 0.5B (9k ex)"), ("smallmodel-r2", "r2 0.5B (83k programs)")):
        p = ROOT / "runs" / tag / "RESULTS.json"
        if p.is_file():
            r = json.loads(p.read_text()); s = r["small"]
            rows[tag] = {**s, "label": lab, "english_heldout": r.get("english_heldout", {})}
    arms = {}
    for arm in ARMS:
        m = _arm_metrics(arm)
        if m:
            m["label"] = ARMS[arm]["label"]; rows[f"bigmodel-r3-{arm}"] = m
        ts = arm_dir(arm) / "train_stats.json"; dc = arm_dir(arm) / "data_card.json"; pr = arm_dir(arm) / "probe.json"
        arms[arm] = {"train": json.loads(ts.read_text()) if ts.is_file() else None, "probe": json.loads(pr.read_text()) if pr.is_file() else None,
                     "selection": json.loads(dc.read_text()).get("bigmodel_r3_selection") if dc.is_file() else None}
    for k, r in rows.items():
        h_inc = r.get("gen_gpu_h", 0) + r.get("train_gpu_h", 0)
        r["verified_samples_per_gpu_h_incl_train"] = ph(r["chain_pass"], h_inc)
        r["win_taskgoals_per_gpu_h_incl_train"] = ph(r["taskgoal_wins"], h_inc)
    r = rows.get("bigmodel-r3-a7b")
    if r:  # crashed first edit-gen attempt (7 min 22 s of GPU, 00:58:09-01:05:31 PT Dec 7), not recorded in gpu_hours.json
        r["gen_gpu_h_crashed_attempt"] = round(442 / 3600, 4)
        r["gen_gpu_h"] = round(r["gen_gpu_h"] + 442 / 3600, 4)
        r["total_gpu_h"] = round(r["train_gpu_h"] + r["gen_gpu_h"] + r["english_gpu_h"], 4)
        h_inc = r["gen_gpu_h"] + r["train_gpu_h"]
        r["verified_samples_per_gpu_h_incl_train"] = ph(r["chain_pass"], h_inc)
        r["win_taskgoals_per_gpu_h_incl_train"] = ph(r["taskgoal_wins"], h_inc)
    base_wph = rows["untrained_7b"]["win_taskgoals_per_gpu_h_incl_train"]
    gates = {}
    for arm in ARMS:
        r = rows.get(f"bigmodel-r3-{arm}")
        if r:
            g1 = r["chain_pass_pct"] >= 15.0; g2 = (r["win_taskgoals_per_gpu_h_incl_train"] or 0) > base_wph
            gates[arm] = {"verified_chains_ge_15pct": g1, "more_win_taskgoals_per_gpu_h_than_untrained_7b": g2, "pass": g1 and g2,
                          "verified_chains_vs_untrained_7b_27.23pct": r["chain_pass_pct"]}
    res = {"generated": time.strftime("%Y-%m-%d %H:%M %Z"),
           "eval": "repair-pilot baseline protocol: 146 held-out task-goals, k=8, T=0.8, top_p 0.95, 1024 new tokens, round-9 edit prompt; "
                   "verified = all tests + v3.1 (2,000 inputs); win = verified + beats compiler bar + 5,000-input recheck. English->asm: 78 held-out tasks.",
           "rows": rows, "arms": arms, "gates": gates,
           "gpu_hour_note": "GPU-h incl. train = train + edit-eval hours (same accounting as smallmodel-r1/r2); untrained 7B is eval only."}
    (R3 / "RESULTS.json").write_text(json.dumps(res, indent=1) + "\n")
    order = ["untrained_7b", "smallmodel-r1", "smallmodel-r2", "bigmodel-r3-a7b", "bigmodel-r3-b15"]
    cols = [k for k in order if k in rows]
    g = lambda k, f: str(rows[k].get(f)) if rows[k].get(f) is not None else "n/a"
    L = ["# bigmodel-r3: does a bigger fine-tuned model beat the untrained 7B?", "", f"Generated {res['generated']}.", "",
         "| | " + " | ".join(rows[k]["label"] for k in cols) + " |", "|---|" + "---:|" * len(cols),
         "| Verified chains | " + " | ".join(f"{rows[k]['chain_pass']}/{rows[k]['chains']} ({rows[k]['chain_pass_pct']}%)" for k in cols) + " |",
         "| Task-goals with a verified pass | " + " | ".join(g(k, "taskgoals_pass") for k in cols) + " |",
         "| Win task-goals | " + " | ".join(g(k, "taskgoal_wins") for k in cols) + " |",
         "| GPU-h train | " + " | ".join(g(k, "train_gpu_h") for k in cols) + " |",
         "| GPU-h edit eval | " + " | ".join(g(k, "gen_gpu_h") for k in cols) + " |",
         "| Verified samples / GPU-h incl. train | " + " | ".join(g(k, "verified_samples_per_gpu_h_incl_train") for k in cols) + " |",
         "| Win task-goals / GPU-h incl. train | " + " | ".join(g(k, "win_taskgoals_per_gpu_h_incl_train") for k in cols) + " |",
         "| English->asm pass@1 / pass@5 | " + " | ".join(f"{rows[k].get('english_heldout', {}).get('pass_at_1')} / {rows[k].get('english_heldout', {}).get('pass_at_5')}" for k in cols) + " |",
         "", "## Gates (>= 15% verified chains AND more win task-goals per GPU-h incl. train than the untrained 7B)", ""]
    for arm, x in gates.items():
        L.append(f"- {ARMS[arm]['label']}: {'PASS' if x['pass'] else 'FAIL'} (verified chains {x['verified_chains_vs_untrained_7b_27.23pct']}% vs untrained 7B 27.23%; "
                 f">=15%: {x['verified_chains_ge_15pct']}; wins/GPU-h beats 7B {base_wph}: {x['more_win_taskgoals_per_gpu_h_than_untrained_7b']})")
    L += ["", "## Training per arm", ""]
    for arm, a in arms.items():
        L.append(f"- {ARMS[arm]['label']}: probe {a['probe'] and a['probe'].get('tokens_per_s')} tok/s; selection {json.dumps(a['selection'])}; train {json.dumps(a['train'])}")
    for k in cols:
        if rows[k].get("win_taskgoals"): L.append(f"- Wins, {rows[k]['label']}: {', '.join(rows[k]['win_taskgoals'])}")
    L += ["", "## Caveats", "", "- The untrained 7B's GPU-hours are eval only. All runs are lock-held wall-clock hours on the same RTX 3090.",
          "- The 7B QLoRA arm generates with 4-bit base + unmerged adapter (like the untrained 7B baseline's 4-bit), so its eval is slower per sample than bf16 small models.",
          "- 7B QLoRA edit gen: the first attempt (Dec 7 00:58-01:05 PT, 3 task-goals x k=8 per batch) ran out of GPU memory after 12/146 task-goals. "
          "Boyd approved a rerun (Dec 7 2:35 PM PT) that resumed from those 12, one task-goal per call with k=8, falling back to 2x4 or 8x1 sample sub-calls on OOM. "
          "Sampling settings are unchanged (T=0.8, top_p 0.95, 1024 new tokens, k=8). The seed per task-goal is 1000 + its job index, not the seed of its original 3-task-goal batch, and each sub-call gets its own seed. " + _layout_note("a7b"), ""]
    (R3 / "SUMMARY.md").write_text("\n".join(L)); log("summary written"); return 0


def main(argv=None):
    a = argv or sys.argv[1:]
    st = {"prep": prep, "probe": probe, "select": select, "train": train, "gen": gen, "english": english, "check": check,
          "verify": verify, "summary": summary}
    return st[a[0]](a[1] if len(a) > 1 else None)


if __name__ == "__main__":
    sys.exit(main())
