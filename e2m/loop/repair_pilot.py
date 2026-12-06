"""Execution-feedback repair-loop pilot (concept note section 10, next step 11.7). Untrained Qwen2.5-Coder-7B-Instruct (round 8/9
setup, 4-bit), round-9 edit prompt, held-out task-goals (73 tasks x size/speed, the round-9 bars).

  python -m e2m.loop.repair_pilot gpu      # phases 1-4 (needs an e2m ~/gpu.lock): baseline k, repair attempts, equal-budget fresh extras
  python -m e2m.loop.repair_pilot verify   # CPU: v3.1 acceptance (2,000 inputs; qualifying wins also 5,000) of every tests-passing candidate
  python -m e2m.loop.repair_pilot summary  # CPU: audit of repair-attributed wins (holdout checkers), tables, SUMMARY.md, RESULTS.json, tasks.jsonl

Arms (all counted at task-goal x sample-chain level):
  baseline      k initial samples per task-goal (round-9 prompt, T=0.8, 1024 new tokens)
  repair        each initial sample that fails assemble+tests gets up to 2 patch attempts (prompt = original conversation + the failing
                listing + emulator feedback: failing test input, expected vs actual or the fault + instruction window)
  equal budget  the same number of FRESH samples (same prompt as baseline) per task-goal as repair calls; allocated to the failing
                chains in the same order, one extra sample per repair call that chain used
A candidate counts only if it passes every test AND checker v3.1 (2,000 inputs). A win also beats the compiler bar (size < bar bytes, or
<= 0.9 x bar instructions) and passes the 5,000-input v3.1 recheck.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from e2m.loop.round7_common import append_jsonl, read_jsonl, strip_asm
from e2m.loop.round9_common import MODEL, OUT as R9, all_tasks, edit_messages, r8_verified_search_wins

ROOT = Path(".")
OUT = Path(os.environ.get("E2M_RP_OUT", str(ROOT / "runs" / "repair-pilot")))
K = int(os.environ.get("E2M_RP_K", "8"))
TEMP = 0.8
MAX_NEW = 1024
MAX_CHAINS = int(os.environ.get("E2M_RP_MAX_CHAINS", "320"))
LIMIT = int(os.environ.get("E2M_RP_LIMIT", "0") or 0)       # smoke tests only
FAKE = os.environ.get("E2M_RP_FAKE_GEN") == "1"
CAPS_H = {"base": 1.15, "repair": 0.6, "extra": 0.6}          # per-phase wall-clock caps (hours)
TOTAL_CAP_H = 2.6


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} [repair-pilot] {msg}", flush=True)


def sha(asm: str) -> str:
    return hashlib.sha1(strip_asm(asm).strip().encode()).hexdigest()[:16]


def qualifies(goal: str, size: int, insn: int, bar: dict) -> bool:
    return size < bar["size"] if goal == "size" else insn <= 0.9 * bar["insn"]


def jobs() -> list[dict[str, Any]]:
    """held-out task-goals with a usable bar, in a fixed shuffled order (so a time cap truncates without bias)"""
    out = []
    for r in read_jsonl(R9 / "bars.jsonl"):
        if r["split"] != "heldout":
            continue
        for goal in ("size", "speed"):
            b = r.get(goal)
            if b and not b.get("none_accepted") and b.get("asm"):
                out.append({"task_id": r["task_id"], "goal": goal, "bar": b})
    out.sort(key=lambda j: (j["task_id"], j["goal"]))
    random.Random(0).shuffle(out)
    return out[:LIMIT] if LIMIT else out


# ---------------------------------------------------------------- feedback
def _clip(s: str, n: int) -> str:
    s = str(s).strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def feedback_text(task, run, asm: str) -> tuple[str, str]:
    """(kind, user message) from a failing TaskRun: the first failing test's input, expected vs actual or the fault."""
    from e2m.loop.feedback import format_args
    tail = ("\nFix the bug with a minimal patch to that listing, keeping the size/speed improvement you were going for where you can. "
            "Reply with only the complete corrected assembly in one ```asm block.")
    if not asm.strip():
        return "no_asm", "Your reply contained no assembly block." + tail
    if run.assemble_error:
        return "assemble", f"The assembler rejected your listing:\n{_clip(run.assemble_error, 700)}" + tail
    for i, c in enumerate(run.cases):
        if c.passed:
            continue
        test = task.tests[i]
        em = c.emu
        L = ["I ran your function in an x86-64 emulator (Unicorn) on this input:", f"  args: {format_args(test.args)}"]
        if test.expected_return is not None:
            L.append(f"  expected return: {_clip(json.dumps(test.expected_return, default=str), 200)}")
        if test.expected_buffers:
            L.append(f"  expected buffers: {_clip(json.dumps(test.expected_buffers, default=str), 300)}")
        if em.crash is not None:
            kind = "fault"
            fa = f" at address {em.crash.fault_address:#x}" if em.crash.fault_address is not None else ""
            L.append(f"It FAULTED: {em.crash.fault_type}{fa} (rip={em.crash.rip:#x}). Instructions around the faulting one (=> marks it):")
            L.append(_clip(em.crash.disasm_window, 900))
        elif em.status != "ok":
            kind = em.status
            L.append(f"It did not finish normally: {em.status}: {_clip(em.message, 300)}")
        elif em.abi_errors:
            kind = "abi"
            L.append("It returned, but broke the ABI: " + _clip("; ".join(em.abi_errors), 300))
        else:
            kind = "wrong_output"
            L.append(f"It returned normally (no fault) but the result was wrong: {_clip(c.reason, 500)}")
        L.append(f"(test {i + 1} of {len(run.cases)}; first failing test shown)")
        return kind, "\n".join(L) + tail
    return "other", f"Your listing failed: {_clip(run.fail_reason, 400)}" + tail


def listing_turn(asm: str) -> dict[str, str]:
    return {"role": "assistant", "content": f"```asm\n{strip_asm(asm).strip()[:3000]}\n```"}


def run_candidate(task, asm: str, goal: str, bar: dict, with_fb: bool) -> dict[str, Any]:
    from e2m.harness.tasks import run_task
    if not asm.strip():
        row = {"tests_pass": False, "size": None, "insn": None, "qualifies": False, "empty": True}
        if with_fb:
            row["fb_kind"], row["fb"] = feedback_text(task, None, asm)
        return row
    run = run_task(task, asm, timeout_s=0.5)
    row = {"tests_pass": bool(run.passed), "size": run.code_size, "insn": run.insn_count, "empty": False,
           "qualifies": bool(run.passed) and qualifies(goal, run.code_size, run.insn_count, bar),
           "fail": _clip(run.fail_reason, 200) if not run.passed else ""}
    if with_fb and not run.passed:
        row["fb_kind"], row["fb"] = feedback_text(task, run, asm)
    return row


# ---------------------------------------------------------------- generation
def gen_batch(model, tok, msgs_list: list[list[dict[str, str]]], seed: int) -> list[str]:
    """one sample for each of several different prompts (left padded)"""
    import torch
    torch.manual_seed(seed)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
    tok.padding_side = "left"
    inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        o = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=0.95, pad_token_id=tok.pad_token_id,
                           eos_token_id=tok.eos_token_id, use_cache=True)
    n = inp["input_ids"].shape[1]
    return [tok.decode(r[n:], skip_special_tokens=True) for r in o]


def gpu(args) -> int:
    from e2m.loop.guard import check_gpu_lock
    from e2m.train.format import extract_asm
    OUT.mkdir(parents=True, exist_ok=True)
    T = all_tasks()
    J = jobs()
    log(f"jobs={len(J)} k={K} max_chains={MAX_CHAINS} fake={FAKE}")
    t00 = time.time()
    if FAKE:
        import re
        model = tok = None

        def gen_n(msgs, n, seed):
            blocks = re.findall(r"```asm\s(.*?)```", msgs[1]["content"], re.S)
            good = blocks[-1]
            bad = good.replace("ret", "xorl %eax, %eax\n\tret", 1)
            return [f"```asm\n{good if q % 2 else bad}```" for q in range(n)]

        def gen_b(ml, seed):
            return [f"```asm\n{re.findall(r'```asm\s(.*?)```', m[1]['content'], re.S)[-1]}```" for m in ml]
    else:
        check_gpu_lock()
        import torch
        from e2m.train.eval_generate import _generate, _load_model
        model, tok = _load_model(MODEL, None, load_4bit=True)   # untrained 7B: no adapter
        model.eval()
        log(f"model loaded in {time.time() - t00:.0f}s; cuda={torch.cuda.is_available()}")

        def gen_n(msgs, n, seed):
            torch.manual_seed(seed)
            return _generate(model, tok, msgs, n=n, temperature=TEMP, max_new=MAX_NEW)

        def gen_b(ml, seed):
            return gen_batch(model, tok, ml, seed)

    def left(phase: str) -> bool:
        if not FAKE:
            check_gpu_lock()
        if time.time() - t00 > TOTAL_CAP_H * 3600:
            log("total GPU cap reached"); return False
        return True

    # ---- phase 1: baseline
    f1 = OUT / "cands.jsonl"
    done1 = {(r["task_id"], r["goal"]) for r in read_jsonl(f1)}
    t1 = time.time()
    complete1 = True
    for n_j, j in enumerate(J):
        if (j["task_id"], j["goal"]) in done1:
            continue
        if time.time() - t1 > CAPS_H["base"] * 3600 or not left("base"):
            log(f"phase 1 stopped at task-goal {n_j}/{len(J)}"); complete1 = False; break
        task, goal, bar = T[j["task_id"]], j["goal"], j["bar"]
        msgs = edit_messages(task, goal, bar["asm"], bar["size"] if goal == "size" else bar["insn"])
        raws = gen_n(msgs, K, 1000 + n_j)
        for i, raw in enumerate(raws):
            asm = extract_asm(raw)
            append_jsonl(f1, {"task_id": j["task_id"], "goal": goal, "i": i, "asm": asm, "raw_chars": len(raw), "sha": sha(asm),
                              **run_candidate(task, asm, goal, bar, True)})
        if n_j % 10 == 0:
            log(f"phase 1: {n_j + 1}/{len(J)} task-goals ({time.time() - t1:.0f}s)")
    c1 = read_jsonl(f1)
    log(f"phase 1 done: {len(c1)} samples, tests pass {sum(r['tests_pass'] for r in c1)}, {time.time() - t1:.0f}s")

    # ---- phase 3: repair attempts (failing chains only)
    Jmap = {(j["task_id"], j["goal"]): j for j in J}
    chains = [r for r in c1 if not r["tests_pass"]]
    if len(chains) > MAX_CHAINS:
        random.Random(1).shuffle(chains)
        chains = sorted(chains[:MAX_CHAINS], key=lambda r: (r["task_id"], r["goal"], r["i"]))
    log(f"repair: {len(chains)} failing chains of {len(c1)} samples")
    f3 = OUT / "repairs.jsonl"
    reps = read_jsonl(f3)
    t3 = time.time()
    for attempt in (1, 2):
        have = {(r["task_id"], r["goal"], r["i"]) for r in reps if r["attempt"] == attempt}
        todo = []
        for c in chains:
            key = (c["task_id"], c["goal"], c["i"])
            if key in have:
                continue
            prev = [r for r in reps if (r["task_id"], r["goal"], r["i"]) == key]
            hist = sorted(prev, key=lambda r: r["attempt"])
            if attempt == 2 and (len(hist) < 1 or hist[-1]["tests_pass"]):
                continue
            todo.append((c, hist))
        todo.sort(key=lambda x: len(x[0]["asm"]) + sum(len(h["asm"]) for h in x[1]))
        log(f"repair attempt {attempt}: {len(todo)} calls")
        for b in range(0, len(todo), 6):
            if time.time() - t3 > CAPS_H["repair"] * 3600 or not left("repair"):
                log("repair phase capped/stopped"); break
            batch = todo[b:b + 6]
            ml = []
            for c, hist in batch:
                j = Jmap[(c["task_id"], c["goal"])]
                task, bar = T[c["task_id"]], j["bar"]
                msgs = edit_messages(task, c["goal"], bar["asm"], bar["size"] if c["goal"] == "size" else bar["insn"])
                msgs = msgs + [listing_turn(c["asm"]), {"role": "user", "content": c["fb"]}]
                for h in hist:
                    if not h["tests_pass"]:
                        msgs = msgs + [listing_turn(h["asm"]), {"role": "user", "content": h["fb"]}]
                ml.append(msgs)
            raws = gen_b(ml, 5000 + attempt * 1000 + b)
            for (c, hist), raw in zip(batch, raws):
                j = Jmap[(c["task_id"], c["goal"])]
                asm = extract_asm(raw)
                row = {"task_id": c["task_id"], "goal": c["goal"], "i": c["i"], "attempt": attempt, "asm": asm, "sha": sha(asm),
                       "fb_in": (c["fb"] if attempt == 1 else hist[-1]["fb"])[:1500],
                       **run_candidate(T[c["task_id"]], asm, c["goal"], j["bar"], True)}
                append_jsonl(f3, row); reps.append(row)
            if (b // 6) % 5 == 0:
                log(f"repair attempt {attempt}: {min(b + 6, len(todo))}/{len(todo)} ({time.time() - t3:.0f}s)")
    reps = read_jsonl(f3)
    log(f"repair done: {len(reps)} calls, tests pass {sum(r['tests_pass'] for r in reps)}, {time.time() - t3:.0f}s")

    # ---- phase 4: equal-budget fresh extras
    f4 = OUT / "extras.jsonl"
    done4 = {(r["task_id"], r["goal"]) for r in read_jsonl(f4)}
    need: dict[tuple, int] = {}
    for r in reps:
        need[(r["task_id"], r["goal"])] = need.get((r["task_id"], r["goal"]), 0) + 1
    t4 = time.time()
    for n_j, (key, R) in enumerate(sorted(need.items())):
        if key in done4:
            continue
        if time.time() - t4 > CAPS_H["extra"] * 3600 or not left("extra"):
            log("extra phase capped/stopped"); break
        j = Jmap[key]
        task, goal, bar = T[key[0]], key[1], j["bar"]
        msgs = edit_messages(task, goal, bar["asm"], bar["size"] if goal == "size" else bar["insn"])
        raws = []
        while len(raws) < R:
            raws += gen_n(msgs, min(8, R - len(raws)), 9000 + n_j * 7 + len(raws))
        for jj, raw in enumerate(raws):
            asm = extract_asm(raw)
            append_jsonl(f4, {"task_id": key[0], "goal": goal, "j": jj, "asm": asm, "sha": sha(asm), **run_candidate(task, asm, goal, bar, False)})
        if n_j % 10 == 0:
            log(f"extra: {n_j + 1}/{len(need)} task-goals ({time.time() - t4:.0f}s)")
    ex = read_jsonl(f4)
    gh = (time.time() - t00) / 3600
    (OUT / "gpu_phase.json").write_text(json.dumps({"elapsed_h": round(gh, 3), "phase1_complete": complete1, "samples": len(c1), "repair_calls": len(reps),
                                                    "extra_samples": len(ex), "chains": len(chains)}, indent=1))
    log(f"extras done: {len(ex)} samples; GPU stage {gh:.2f} h")
    return 0 if complete1 else 5


# ---------------------------------------------------------------- verify (CPU)
def _verify_task(job):
    from e2m.loop import round8_common as rc
    from e2m.loop.round8_common import N_FINAL, N_V3, accept3, tasks_by_id
    rc._CHECKERS.clear()
    tid, items = job
    t = tasks_by_id()[tid]
    out = []
    for h, asm, need_final in items:
        try:
            a = accept3(t, asm, n=N_V3, seed=0)
            fin = None
            if a["accepted"] and need_final:
                f = accept3(t, asm, n=N_FINAL, seed=7)
                fin = bool(f["accepted"])
            out.append({"task_id": tid, "sha": h, "accepted": bool(a["accepted"]), "stage": a["stage"], "final_ok": fin,
                        "detail": (a.get("v3_detail") or a.get("fail") or "")[:160]})
        except Exception as exc:  # noqa: BLE001
            out.append({"task_id": tid, "sha": h, "accepted": False, "stage": "error", "final_ok": None, "detail": repr(exc)[:160]})
    return out


def all_rows() -> list[dict[str, Any]]:
    rows = []
    for name, kind in (("cands.jsonl", "base"), ("repairs.jsonl", "repair"), ("extras.jsonl", "extra")):
        for r in read_jsonl(OUT / name):
            rows.append({**r, "kind": kind})
    return rows


def verify(args) -> int:
    rows = all_rows()
    bars = {(j["task_id"], j["goal"]): j["bar"] for j in jobs()}
    vf = OUT / "verify.jsonl"
    done = {(r["task_id"], r["sha"]) for r in read_jsonl(vf)}
    bar_sha = {(tid, sha(b["asm"])) for (tid, _), b in bars.items()}
    todo: dict[tuple, dict] = {}
    for r in rows:
        if not r["tests_pass"]:
            continue
        key = (r["task_id"], r["sha"])
        if key in done:
            continue
        if key in bar_sha:                      # byte-identical (after normalising) to a listing v3 already accepted: no new check
            append_jsonl(vf, {"task_id": r["task_id"], "sha": r["sha"], "accepted": True, "stage": "bar_copy", "final_ok": None, "detail": ""})
            done.add(key); continue
        e = todo.setdefault(key, {"asm": r["asm"], "need_final": False})
        e["need_final"] = e["need_final"] or r["qualifies"]
    bytask: dict[str, list] = {}
    for (tid, h), e in todo.items():
        bytask.setdefault(tid, []).append((h, e["asm"], e["need_final"]))
    log(f"verify: {len(todo)} distinct candidates over {len(bytask)} tasks (already done {len(done)})")
    w = int(os.environ.get("E2M_RP_WORKERS", "10"))
    t0 = time.time()
    with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"), initializer=_cpu_only) as pool:
        futs = {pool.submit(_verify_task, (tid, items)): tid for tid, items in bytask.items()}
        n = 0
        for f in as_completed(futs):
            for row in f.result():
                append_jsonl(vf, row)
            n += 1
            if n % 10 == 0:
                log(f"verify: {n}/{len(futs)} tasks ({time.time() - t0:.0f}s)")
    log(f"verify done in {time.time() - t0:.0f}s")
    return 0


def _cpu_only():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


# ---------------------------------------------------------------- summary
def pct(a, b):
    return round(100 * a / b, 2) if b else 0.0


def summary(args) -> int:
    from e2m.loop.round9 import _audit_task
    J = jobs()
    bars = {(j["task_id"], j["goal"]): j["bar"] for j in J}
    ver = {(r["task_id"], r["sha"]): r for r in read_jsonl(OUT / "verify.jsonl")}
    c1, reps, ex = read_jsonl(OUT / "cands.jsonl"), read_jsonl(OUT / "repairs.jsonl"), read_jsonl(OUT / "extras.jsonl")
    bar_sha = {(tid, sha(b["asm"])) for (tid, _), b in bars.items()}

    def ok(r) -> bool:
        if not r["tests_pass"]:
            return False
        v = ver.get((r["task_id"], r["sha"]))
        return bool(v and v["accepted"])

    def win(r) -> bool:
        if not (ok(r) and r["qualifies"]):
            return False
        v = ver[(r["task_id"], r["sha"])]
        return v.get("final_ok") is True

    chains = {(r["task_id"], r["goal"], r["i"]): r for r in c1 if not r["tests_pass"]}
    rep_by = {}
    for r in reps:
        rep_by.setdefault((r["task_id"], r["goal"], r["i"]), []).append(r)
    for v in rep_by.values():
        v.sort(key=lambda r: r["attempt"])
    ex_by = {}
    for r in ex:
        ex_by.setdefault((r["task_id"], r["goal"]), []).append(r)
    for v in ex_by.values():
        v.sort(key=lambda r: r["j"])
    # allocate fresh extras to the repaired chains in chain order, one per repair call
    ex_assign: dict[tuple, list] = {}
    for tg in sorted({(k[0], k[1]) for k in chains}):
        pool = list(ex_by.get(tg, []))
        for key in sorted(k for k in chains if (k[0], k[1]) == tg):
            n = len(rep_by.get(key, []))
            ex_assign[key], pool = pool[:n], pool[n:]
    samples = [(r["task_id"], r["goal"], r["i"]) for r in c1]
    # chain-level outcomes
    out_chain = {}
    for r in c1:
        key = (r["task_id"], r["goal"], r["i"])
        rr = rep_by.get(key, [])
        ee = ex_assign.get(key, [])
        out_chain[key] = {"base_ok": ok(r), "base_win": win(r),
                          "rep_ok": ok(r) or any(ok(x) for x in rr), "rep_win": win(r) or any(win(x) for x in rr),
                          "eq_ok": ok(r) or any(ok(x) for x in ee), "eq_win": win(r) or any(win(x) for x in ee),
                          "rep_calls": len(rr), "rep_tests_pass": any(x["tests_pass"] for x in rr),
                          "rep_new_ok": (not ok(r)) and any(ok(x) for x in rr), "rep_new_win": (not win(r)) and any(win(x) for x in rr),
                          "eq_new_ok": (not ok(r)) and any(ok(x) for x in ee), "eq_new_win": (not win(r)) and any(win(x) for x in ee)}
    N = len(c1)
    R_calls = len(reps)
    # Only a random subset (<= MAX_CHAINS) of the failing chains may have been repaired; weight each attempted failing chain by
    # F / F_attempted and drop the unattempted ones, so chain-level rates estimate the full k-sample set (raw subset counts are in RESULTS.json).
    F, F_sub = len(chains), sum(1 for k in chains if k in rep_by)
    wt = {k: (1.0 if k not in chains else (F / F_sub if (k in rep_by and F_sub) else 0.0)) for k in out_chain}
    S = {k: round(sum(wt[c] * v[k] for c, v in out_chain.items()), 1) for k in next(iter(out_chain.values()))} if out_chain else {}
    S_raw_attempted = {k: sum(v[k] for c, v in out_chain.items() if c in chains and c in rep_by) for k in next(iter(out_chain.values()))} if out_chain else {}
    # task-goal level
    tg_keys = sorted({(r["task_id"], r["goal"]) for r in c1})
    tg = {}
    for tgk in tg_keys:
        cs = [k for k in out_chain if (k[0], k[1]) == tgk]
        base_rows = [r for r in c1 if (r["task_id"], r["goal"]) == tgk]
        rep_rows = base_rows + [x for k in cs for x in rep_by.get(k, [])]
        eq_rows = base_rows + ex_by.get(tgk, [])
        tg[tgk] = {"task_id": tgk[0], "goal": tgk[1], "samples": len(base_rows), "repair_calls": sum(len(rep_by.get(k, [])) for k in cs),
                   "base_tests_pass": sum(r["tests_pass"] for r in base_rows), "base_ok": sum(ok(r) for r in base_rows), "base_wins": sum(win(r) for r in base_rows),
                   "rep_ok_any": any(ok(r) for r in rep_rows), "rep_win_any": any(win(r) for r in rep_rows),
                   "eq_ok_any": any(ok(r) for r in eq_rows), "eq_win_any": any(win(r) for r in eq_rows),
                   "base_ok_any": any(ok(r) for r in base_rows), "base_win_any": any(win(r) for r in base_rows),
                   "repair_wins_new_chain": sum(out_chain[k]["rep_new_win"] for k in cs), "extra_samples": len(ex_by.get(tgk, []))}
    T_n = len(tg)
    res: dict[str, Any] = {"task_goals": T_n, "k": K, "samples": N, "chains_failing_tests": len(chains), "repair_calls": R_calls,
                           "repair_attempt1_calls": sum(r["attempt"] == 1 for r in reps), "repair_attempt2_calls": sum(r["attempt"] == 2 for r in reps),
                           "extra_samples": len(ex)}
    res["failing_chain_subset"] = {"failing_chains": F, "attempted": F_sub, "weight": round(F / F_sub, 3) if F_sub else None,
                                   "raw_counts_among_attempted": S_raw_attempted,
                                   "rescue_rate_repair_pct": pct(S_raw_attempted.get("rep_new_ok", 0), F_sub),
                                   "rescue_rate_equal_budget_pct": pct(S_raw_attempted.get("eq_new_ok", 0), F_sub)}
    res["sample_level"] = {
        "baseline_tests_pass": [sum(r["tests_pass"] for r in c1), N, pct(sum(r["tests_pass"] for r in c1), N)],
        "counts_note": "repair and equal-budget counts are estimates for the full sample set (attempted failing chains weighted by failing/attempted)",
        "baseline_verified": [S.get("base_ok", 0), N, pct(S.get("base_ok", 0), N)],
        "repair_chain_verified": [S.get("rep_ok", 0), N, pct(S.get("rep_ok", 0), N)],
        "equal_budget_chain_verified": [S.get("eq_ok", 0), N, pct(S.get("eq_ok", 0), N)],
        "baseline_wins": [S.get("base_win", 0), N, pct(S.get("base_win", 0), N)],
        "repair_chain_wins": [S.get("rep_win", 0), N, pct(S.get("rep_win", 0), N)],
        "equal_budget_chain_wins": [S.get("eq_win", 0), N, pct(S.get("eq_win", 0), N)]}
    d_vs_base = res["sample_level"]["repair_chain_verified"][2] - res["sample_level"]["baseline_verified"][2]
    d_vs_eq = res["sample_level"]["repair_chain_verified"][2] - res["sample_level"]["equal_budget_chain_verified"][2]
    res["sample_level"]["repair_minus_baseline_pp"] = round(d_vs_base, 2)
    res["sample_level"]["repair_minus_equal_budget_pp"] = round(d_vs_eq, 2)
    # user-spec equal budget: k + R_t fresh per task-goal, per-sample rate
    ex_ok = sum(ok(r) for r in ex)
    res["equal_budget_k_plus_R"] = {"samples": N + len(ex), "verified": S.get("base_ok", 0) + ex_ok,
                                    "verified_rate_pct": pct(S.get("base_ok", 0) + ex_ok, N + len(ex)),
                                    "baseline_verified_rate_pct": pct(S.get("base_ok", 0), N)}
    res["task_goal_level"] = {k: sum(bool(v[k]) for v in tg.values()) for k in
                              ("base_ok_any", "rep_ok_any", "eq_ok_any", "base_win_any", "rep_win_any", "eq_win_any")}
    res["per_call"] = {"repair_calls": R_calls, "repair_calls_tests_pass": sum(r["tests_pass"] for r in reps),
                       "repair_calls_verified": sum(ok(r) for r in reps), "repair_calls_qualifying_verified_win": sum(win(r) for r in reps),
                       "fresh_calls": len(ex), "fresh_tests_pass": sum(r["tests_pass"] for r in ex), "fresh_verified": ex_ok,
                       "fresh_win": sum(win(r) for r in ex),
                       "repair_verified_per_call_pct": pct(sum(ok(r) for r in reps), R_calls),
                       "fresh_verified_per_call_pct": pct(ex_ok, len(ex)),
                       "repair_win_per_call_pct": pct(sum(win(r) for r in reps), R_calls),
                       "fresh_win_per_call_pct": pct(sum(win(r) for r in ex), len(ex))}
    fb = {}
    for c in chains.values():
        fb[c.get("fb_kind", "?")] = fb.get(c.get("fb_kind", "?"), 0) + 1
    res["failure_kinds_initial"] = fb
    rk = {}
    for r in reps:
        s = rk.setdefault(r["attempt"], {"calls": 0, "tests_pass": 0, "verified": 0, "wins": 0})
        s["calls"] += 1; s["tests_pass"] += r["tests_pass"]; s["verified"] += ok(r); s["wins"] += win(r)
    res["repair_by_attempt"] = rk
    # repair-attributed wins: audit with holdout checkers (false-accept check)
    claims: dict[str, list] = {}
    rep_wins = []
    for r in reps:
        if win(r) and not out_chain[(r["task_id"], r["goal"], r["i"])]["base_win"]:
            rep_wins.append(r)
    seen = set()
    for r in rep_wins:
        if (r["task_id"], r["goal"], r["sha"]) in seen:
            continue
        seen.add((r["task_id"], r["goal"], r["sha"]))
        claims.setdefault(r["task_id"], []).append(("repair", "heldout", r["goal"], r["asm"], bars[(r["task_id"], r["goal"])]))
    audit_rows = []
    if claims and not os.environ.get("E2M_RP_NO_AUDIT"):
        log(f"audit: {sum(len(v) for v in claims.values())} distinct repaired win claims")
        with ProcessPoolExecutor(min(8, len(claims)), mp_context=mp.get_context("spawn"), initializer=_cpu_only) as pool:
            for rows in pool.map(_audit_task, list(claims.items())):
                audit_rows += rows
        (OUT / "audit_repaired_wins.json").write_text(json.dumps(audit_rows, indent=1, default=str))
    aud_ok = {(a["task_id"], a["goal"]) for a in audit_rows if a["recheck_ok"] and a["holdout_ok"] and a["holdout9_ok"]}
    aud_fail = [a for a in audit_rows if not (a["recheck_ok"] and a["holdout_ok"] and a["holdout9_ok"])]
    base_win_tg = {k for k, v in tg.items() if v["base_win_any"]}
    eq_win_tg = {k for k, v in tg.items() if v["eq_win_any"]}
    rep_only_tg = {(r["task_id"], r["goal"]) for r in rep_wins} - base_win_tg
    res["repaired_wins"] = {"chains_with_new_win": S.get("rep_new_win", 0), "distinct_claims": len(seen), "audit_pass_task_goals": len(aud_ok),
                            "audit_failures": len(aud_fail), "task_goals_new_vs_baseline": len(rep_only_tg),
                            "task_goals_new_vs_baseline_and_equal_budget": len(rep_only_tg - eq_win_tg),
                            "equal_budget_new_win_chains": S.get("eq_new_win", 0),
                            "audit_failure_details": [{k: a[k] for k in ("task_id", "goal", "recheck_detail", "holdout_detail", "holdout9_detail")} for a in aud_fail]}
    # verdict
    lit = d_vs_eq < 5.0
    c104 = len(aud_ok) < 3 or len(aud_fail) > 0
    win_edge = S.get("rep_new_win", 0) - S.get("eq_new_win", 0)
    res["kill_rule"] = {
        "literal_rule": "repair minus equal-budget chain-level verified pass rate < 5 pp -> drop",
        "repair_minus_equal_budget_pp": round(d_vs_eq, 2), "literal_triggers_drop": bool(lit),
        "concept_note_10_4": "fewer than 3 new v3.1-verified (audited) wins, or any false accept -> drop",
        "new_audited_wins": len(aud_ok), "false_accepts": len(aud_fail), "note_10_4_triggers_drop": bool(c104),
        "repair_new_win_chains_minus_equal_budget": win_edge,
        "recommend": "drop" if (lit and c104) else ("keep as a win-search tool only" if (lit and not c104 and win_edge > 0) else ("keep" if not lit and not c104 else "mixed: see SUMMARY"))}
    (OUT / "RESULTS.json").write_text(json.dumps(res, indent=1, default=str))
    with (OUT / "tasks.jsonl").open("w") as fh:
        for v in tg.values():
            fh.write(json.dumps(v) + "\n")
    gp = json.loads((OUT / "gpu_phase.json").read_text()) if (OUT / "gpu_phase.json").is_file() else {}
    write_md(res, gp)
    log("summary written")
    return 0


def write_md(res, gp) -> None:
    s, tgl, pc, kr, rw = res["sample_level"], res["task_goal_level"], res["per_call"], res["kill_rule"], res["repaired_wins"]
    f = lambda a: f"{a[0]}/{a[1]} ({a[2]}%)"  # noqa: E731
    L = ["# Repair-loop pilot (execution-feedback patches)", "",
         f"Untrained Qwen2.5-Coder-7B-Instruct (4-bit), round-9 edit prompt, {res['task_goals']} held-out task-goals, k={res['k']} samples each "
         f"({res['samples']} chains), T=0.8. GPU stage {gp.get('elapsed_h', '?')} h (all lock time). Checker v3.1 (2,000 inputs; wins also 5,000).", "",
         "A candidate counts only if it passes every test AND v3.1. A win also beats the compiler bar and passes the 5,000-input recheck. "
         "Equal budget: the same number of fresh samples as repair calls, allocated to the same failing chains.", "",
         f"**Verdict: {kr['recommend']}.**", "",
         "## Pass rates (chain level, counts and %)", "",
         "| Arm | Verified pass (tests + v3.1) | Verified wins (beat the bar) |", "|---|---:|---:|",
         f"| Baseline (k initial samples) | {f(s['baseline_verified'])} | {f(s['baseline_wins'])} |",
         f"| Repair (up to 2 patches per failing sample) | {f(s['repair_chain_verified'])} | {f(s['repair_chain_wins'])} |",
         f"| Equal budget (fresh samples, same calls) | {f(s['equal_budget_chain_verified'])} | {f(s['equal_budget_chain_wins'])} |", "",
         f"Repair and equal-budget counts are estimates for all {res['samples']} chains: {res['failing_chain_subset']['attempted']} of the {res['failing_chain_subset']['failing_chains']} failing chains "
         f"were repaired (random subset, cap {MAX_CHAINS}) and weighted up. Among the attempted failing chains, raw counts: {res['failing_chain_subset']['raw_counts_among_attempted']}; "
         f"rescue rate repair {res['failing_chain_subset']['rescue_rate_repair_pct']}% vs equal budget {res['failing_chain_subset']['rescue_rate_equal_budget_pct']}%.", "",
         f"Assemble+test pass rate of the baseline samples alone: {f(s['baseline_tests_pass'])}. Repair minus baseline: {s['repair_minus_baseline_pp']} pp. "
         f"Repair minus equal budget: {s['repair_minus_equal_budget_pp']} pp.", "",
         f"User-spec equal budget (k + R fresh per task-goal, per-sample verified rate): {res['equal_budget_k_plus_R']['verified']}/{res['equal_budget_k_plus_R']['samples']} "
         f"({res['equal_budget_k_plus_R']['verified_rate_pct']}%) vs baseline {res['equal_budget_k_plus_R']['baseline_verified_rate_pct']}%.", "",
         "## Task-goal level (any candidate)", "",
         "| Arm | Task-goals with a verified pass | Task-goals with a verified win |", "|---|---:|---:|",
         f"| Baseline | {tgl['base_ok_any']}/{res['task_goals']} | {tgl['base_win_any']} |",
         f"| Repair | {tgl['rep_ok_any']}/{res['task_goals']} | {tgl['rep_win_any']} |",
         f"| Equal budget (k + R fresh) | {tgl['eq_ok_any']}/{res['task_goals']} | {tgl['eq_win_any']} |", "",
         "## Per call", "",
         f"- Failing initial samples (assemble or tests): {res['chains_failing_tests']} of {res['samples']}; kinds {res['failure_kinds_initial']}.",
         f"- Repair calls {pc['repair_calls']} (attempt 1: {res['repair_attempt1_calls']}, attempt 2: {res['repair_attempt2_calls']}): tests pass {pc['repair_calls_tests_pass']} "
         f"({pc['repair_calls_tests_pass'] and pct(pc['repair_calls_tests_pass'], pc['repair_calls'])}%), verified {pc['repair_calls_verified']} ({pc['repair_verified_per_call_pct']}%), "
         f"verified wins {pc['repair_calls_qualifying_verified_win']} ({pc['repair_win_per_call_pct']}%).",
         f"- Fresh equal-budget calls {pc['fresh_calls']}: tests pass {pc['fresh_tests_pass']}, verified {pc['fresh_verified']} ({pc['fresh_verified_per_call_pct']}%), "
         f"verified wins {pc['fresh_win']} ({pc['fresh_win_per_call_pct']}%).",
         f"- By attempt: {res['repair_by_attempt']}.", "",
         "## Repaired wins (secondary)", "",
         f"- Chains whose initial sample was not a win but a repaired version is a verified win: {rw['chains_with_new_win']} (equal-budget fresh samples: {rw['equal_budget_new_win_chains']}).",
         f"- Distinct repaired win claims {rw['distinct_claims']}; audit (5,000 fresh v3.1 + holdout checkers 5,000 + 2,000) passed {rw['audit_pass_task_goals']}, failed {rw['audit_failures']}.",
         f"- Task-goals with a repaired win and no baseline win: {rw['task_goals_new_vs_baseline']}; also absent from the equal-budget arm: {rw['task_goals_new_vs_baseline_and_equal_budget']}.", "",
         "## Kill rules", "",
         f"- Literal rule (repair minus equal budget < 5 pp of verified pass rate): {kr['repair_minus_equal_budget_pp']} pp -> {'DROP' if kr['literal_triggers_drop'] else 'keep'}.",
         f"- Concept note 10.4 (fewer than 3 new audited wins, or any false accept): {kr['new_audited_wins']} audited wins, {kr['false_accepts']} false accepts -> {'DROP' if kr['note_10_4_triggers_drop'] else 'keep'}.",
         f"- Repaired-win chains minus equal-budget new-win chains: {kr['repair_new_win_chains_minus_equal_budget']}.", "",
         "## Caveats", "",
         "- Failing test inputs shown to the model come from the task's own test set, which the final test run also uses. Verification beyond that (v3.1, 2,000 inputs) uses different inputs, so hard-coding the shown input would be caught.",
         "- Candidates byte-identical (after normalisation) to the compiler-bar listing are counted as verified without re-running v3.1.",
         "- Repair stops after a tests-passing patch even if v3.1 later rejects it; patches of tests-passing but v3.1-failing candidates were not attempted.",
         "- A passing candidate need not beat the bar (it can be a correct but not smaller or faster listing); the win columns are what matter for the project.",
         "- Task-goal-level numbers use all baseline samples plus the repair or extra samples of the attempted chains only."]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gpu", "verify", "summary"])
    a = p.parse_args(argv)
    return {"gpu": gpu, "verify": verify, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
