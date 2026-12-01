"""Round 9 CPU stages (no torch; CUDA is never touched). Checker v3.1 (E2M_CHECKER=v3.1, set by round9_run.sh).

  python -m e2m.loop.round9 gate        # A: v3.1 gate: 19 known-wrong round-7 wins + 2 round-8 audit failures, 10 equivalent pairs
  python -m e2m.loop.round9 revalidate  # B: round-7 bars and wins through v3.1 (round 8's stage B code) -> bars.jsonl
  python -m e2m.loop.round9 data        # T: train-task search with every accepted step logged + val pairs from round 7-8 logs
  python -m e2m.loop.round9 pairs       # P: build pairs.jsonl / pairs_stats.json (no held-out task ever)
  python -m e2m.loop.round9 search      # F: round-8 search again under v3.1, seeded with round-8 and model listings
  python -m e2m.loop.round9 summary     # E: audit (5,000 v3.1 + diff_holdout 5,000 + diff_holdout9 2,000 + llvm-mca), decision
Outputs go to runs/round9 (E2M_R8_OUT). Resume-safe; exit 3 = paused by the hold file.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Any

from e2m.harness.assemble import AssembleError
from e2m.loop import round8 as R8M
from e2m.loop.round7_common import (COMPILERS, ROOT, SPEED_COMPILERS, append_jsonl, compile_c, measure, read_jsonl,
                                    strip_asm)
from e2m.loop.round8_common import N_FINAL, N_V3, accept3, checker, consensus_images, round7_wins, tasks_by_id
from e2m.loop.round9_common import (OUT, R8, all_tasks, heldout_ids, r8_search_best, r8_verified_search_wins, split_of,
                                    val_ids)

PT = R8M.PT
log = R8M.log
held = R8M.held


def _clear():
    from e2m.loop import round8_common as _rc
    _rc._CHECKERS.clear()


# ================================================================ A: gate
def r8_audit_failures() -> list[dict[str, Any]]:
    a = json.loads((R8 / "audit.json").read_text())["rows"]
    best = {(r["task_id"], r["goal"], "search"): r for r in read_jsonl(R8 / "search.jsonl") if r.get("isa") == "base" and r.get("best")}
    best.update({(r["task_id"], r["goal"], "model"): r for r in read_jsonl(R8 / "edits.jsonl") if r.get("best")})
    out = []
    for r in a:
        if r["src"] in ("search", "model") and not (r["recheck_ok"] and r["holdout_ok"]):
            out.append({"src": r["src"], "task_id": r["task_id"], "goal": r["goal"], "asm": best[(r["task_id"], r["goal"], r["src"])]["best"]["asm"],
                        "why": "round-8 held-back audit: " + (r["holdout_detail"] or r["recheck_detail"])[:120]})
    return out


def gate(args) -> int:
    tasks = tasks_by_id()
    jobs = []
    for w in round7_wins():
        kind = "known_wrong" if w["known_wrong"] else "audited_win"
        jobs.append((kind, w["task_id"], w["asm"], {"src": w["src"], "goal": w["goal"], "why": w["why"]}))
    for w in r8_audit_failures():
        jobs.append(("known_wrong_r8", w["task_id"], w["asm"], {"src": w["src"], "goal": w["goal"], "why": w["why"]}))
    eq_ids = list(tasks)[:10]
    for i, tid in enumerate(eq_ids):
        comp, opt = (("gcc", "-Os"), ("clang", "-Oz"), ("gcc", "-O3"), ("clang", "-O2"))[i % 4]
        jobs.append(("equivalent", tid, compile_c(tasks[tid].reference_c, comp, opt), {"cand": f"{comp} {opt} of reference C"}))
    log(f"gate v3.1: {len(jobs)} checks, workers={args.workers}")
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for r in ex.map(R8M._gate_job, jobs):
            rows.append(r)
            log(f"  {r['kind']} {r['task_id']} {r.get('goal','')} accepted={r['accepted']} {r['detail'][:90]} ({r['seconds']}s)")
    kw = [r for r in rows if r["kind"] == "known_wrong"]
    k8 = [r for r in rows if r["kind"] == "known_wrong_r8"]
    eq = [r for r in rows if r["kind"] == "equivalent"]
    au = [r for r in rows if r["kind"] == "audited_win"]
    res = {"checker": "v3.1", "n": N_V3, "known_wrong_rejected": sum(not r["accepted"] for r in kw), "n_known_wrong": len(kw),
           "r8_failures_rejected": sum(not r["accepted"] for r in k8), "n_r8_failures": len(k8),
           "equivalent_agreed": sum(r["accepted"] for r in eq), "n_equivalent": len(eq),
           "audited_wins_accepted": sum(r["accepted"] for r in au), "n_audited_wins": len(au),
           "audited_wins_rejected": [{k: r.get(k) for k in ("src", "task_id", "goal", "detail", "notes")} for r in au if not r["accepted"]],
           "rows": rows}
    res["pass"] = (res["known_wrong_rejected"] == len(kw) == 19 and res["r8_failures_rejected"] == len(k8) == 2
                   and res["equivalent_agreed"] == len(eq) == 10)
    (OUT / "diff_selftest.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"gate: known-wrong r7 {res['known_wrong_rejected']}/{len(kw)}, r8 failures {res['r8_failures_rejected']}/{len(k8)}, "
        f"equivalent {res['equivalent_agreed']}/{len(eq)}, audited wins kept {res['audited_wins_accepted']}/{len(au)} -> pass={res['pass']}")
    return 0


# ================================================================ T: training data
def _ttask(tid):
    return all_tasks()[tid]


def _listings(t) -> list[dict[str, Any]]:
    out = []
    for comp, opt in COMPILERS:
        try:
            asm = strip_asm(compile_c(t.reference_c, comp, opt))
        except (AssembleError, Exception):  # noqa: BLE001
            continue
        m = measure(t, asm)
        if m["passed"]:
            out.append({"from": f"{comp} {opt}", "speed_ok": (comp, opt) in SPEED_COMPILERS, "asm": asm, "size": m["size"], "insn": m["insn"]})
    return out


def _data_job(job: dict[str, Any]) -> dict[str, Any]:
    _clear()
    import gc
    gc.collect()
    t = _ttask(job["task_id"])
    rng = random.Random(f"r9data:{t.id}")
    t0 = time.time()
    lst = _listings(t)
    row = {"split": split_of(t.id), "task_id": t.id, "listings": lst, "goals": {}}
    if not lst:
        return {**row, "skip": "no compile passes tests"}
    checker(t, budget_s=job["explore_s"], explore_n=1500)
    for goal in ("size", "speed"):
        key = "size" if goal == "size" else "insn"
        pool = [x for x in lst if goal == "size" or x["speed_ok"]] or lst
        bar = min(pool, key=lambda x: (x[key], x["size" if key == "insn" else "insn"]))
        a = accept3(t, bar["asm"], n=N_V3, seed=2)
        if not a["accepted"]:
            row["goals"][goal] = {"skip": "bar rejected by v3.1", "detail": (a.get("v3_detail") or "")[:160]}
            continue
        starts = sorted([(x[key], x["asm"].splitlines()) for x in lst], key=lambda z: z[0])
        best_val, best_lines = bar[key], bar["asm"].splitlines()
        cur, cur_lines = best_val, best_lines
        chain, tried, proposals, rejects = [], 0, 0, 0
        seen: set[int] = set()
        g0 = time.time()
        budget = job["goal_s"]
        last_restart = time.time()
        while time.time() - g0 < budget:
            if held():
                return {**row, "interrupted": True}
            frac = (time.time() - g0) / budget
            T = max(1e-6, 0.03 * max(1, cur) * (1 - frac))
            cand = R8M.mutate8(cur_lines, rng, False)
            if cand is not None and rng.random() < 0.3:
                cand = R8M.mutate8(cand, rng, False) or cand
            if cand is None:
                continue
            h = hash("\n".join(cand))
            if h in seen:
                continue
            seen.add(h)
            tried += 1
            text = "\n".join(cand) + "\n"
            m = measure(t, text, timeout_s=0.2)
            if not m["passed"]:
                continue
            v = m[key]
            if v < best_val:
                proposals += 1
                q = accept3(t, text, n=N_V3, seed=proposals, quick=300)
                if q["accepted"]:
                    q = accept3(t, text, n=N_V3, seed=proposals)
                if not q["accepted"]:
                    rejects += 1
                    continue
                chain.append({"asm": text, "size": m["size"], "insn": m["insn"], "t": round(time.time() - g0, 1)})
                best_val, best_lines = v, cand
                cur, cur_lines = v, cand
            elif v <= cur or rng.random() < math.exp(-(v - cur) / T):
                cur, cur_lines = v, cand
            if time.time() - last_restart > max(20.0, budget / 4):
                last_restart = time.time()
                cur, cur_lines = (best_val, best_lines) if rng.random() < 0.5 else rng.choice(starts)
        row["goals"][goal] = {"bar": bar[key], "bar_from": bar["from"], "chain": chain, "tried": tried, "proposals": proposals,
                              "v3_rejects": rejects}
    row["seconds"] = round(time.time() - t0, 1)
    return row


def _pick_train_tasks(n: int, seed: int = 9) -> list[str]:
    ho, va = heldout_ids(), val_ids()
    ids = [tid for tid in all_tasks() if tid not in ho and tid not in va]
    random.Random(seed).shuffle(ids)
    picked = []
    for tid in ids:
        if len(picked) >= n:
            break
        t = all_tasks()[tid]
        if len(t.tests) < 3:
            continue
        try:
            asm = strip_asm(compile_c(t.reference_c, "gcc", "-O2"))
        except Exception:  # noqa: BLE001
            continue
        body = [l for l in asm.splitlines() if l.startswith("\t") and not l.strip().startswith(".")]
        has_branch = any(l.strip().startswith("j") and not l.strip().startswith("jmp") for l in body)
        if not (5 <= len(body) <= 80) or not has_branch or any("xmm" in l for l in body):
            continue
        picked.append(tid)
    return picked


def data(args) -> int:
    out = OUT / "train_search.jsonl"
    done = {r["task_id"] for r in read_jsonl(out)}
    sel_f = OUT / "train_tasks.json"
    if sel_f.is_file():
        tids = json.loads(sel_f.read_text())["task_ids"]
    else:
        tids = _pick_train_tasks(args.n_tasks)
        sel_f.write_text(json.dumps({"rule": "ExeBench scaled pool minus val and held-out; >=3 tests; gcc -O2 body 5-80 "
                                     "instructions with a conditional branch, no SSE", "seed": 9, "task_ids": tids}, indent=1))
    assert not set(tids) & heldout_ids(), "held-out task in the training pool"
    jobs = [{"task_id": t, "explore_s": 45.0, "goal_s": args.goal_s} for t in tids if t not in done]
    log(f"data: {len(jobs)} train tasks pending ({len(done)} done), workers={args.workers}, goal_s={args.goal_s}, wall cap {args.max_hours} h")
    t0 = time.time()
    rc = 0
    n_steps = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_data_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                row = f.result()
            except Exception as exc:  # noqa: BLE001
                log(f"  {futs[f]['task_id']}: error {exc!r}"); continue
            if row.get("interrupted"):
                rc = 3; continue
            append_jsonl(out, row)
            steps = sum(len((g or {}).get("chain", [])) for g in row["goals"].values())
            n_steps += steps
            log(f"  {row['task_id']}: steps={steps} {row.get('skip','')} (total steps {n_steps}, {time.time()-t0:.0f}s)")
            if held() and rc == 0:
                for g in futs:
                    g.cancel()
                rc = 3
            if time.time() - t0 > args.max_hours * 3600:
                log("data: wall cap reached; cancelling queued tasks (running ones finish)")
                for g in futs:
                    g.cancel()
                break
    return rc


# ---------------------------------------------------------------- val pairs from round 7-8 logs
def _val_job(job):
    _clear()
    src, tid, goal, asm = job
    t = tasks_by_id()[tid]
    a = accept3(t, asm, n=N_V3, seed=11)
    return {"src": src, "task_id": tid, "goal": goal, "asm": strip_asm(asm), "accepted": a["accepted"], "size": a.get("size"),
            "insn": a.get("insn"), "detail": (a.get("v3_detail") or a.get("fail") or "")[:160], "listings": _listings(t)}


def val_logs(args) -> int:
    out = OUT / "val_log_pairs.jsonl"
    if out.is_file():
        log("val_logs: already built"); return 0
    jobs, seen = [], set()
    for src, f in (("r8-search", R8 / "search.jsonl"), ("r7-search", ROOT / "runs/round7/search.jsonl"),
                   ("r7-model", ROOT / "runs/round7/edits.jsonl"), ("r8-model", R8 / "edits.jsonl")):
        for r in read_jsonl(f):
            if r.get("split") != "val" or not r.get("best") or r.get("isa", "base") != "base":
                continue
            assert r["task_id"] not in heldout_ids()
            k = (r["task_id"], r.get("goal", "speed"), hash(r["best"]["asm"]))
            if k in seen:
                continue
            seen.add(k)
            jobs.append((src, r["task_id"], r.get("goal", "speed"), r["best"]["asm"]))
    log(f"val_logs: {len(jobs)} val listings from round 7-8 logs -> v3.1")
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for r in ex.map(_val_job, jobs):
            rows.append(r)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(out)
    log(f"val_logs: {sum(r['accepted'] for r in rows)}/{len(rows)} accepted by v3.1")
    return 0


# ================================================================ P: pairs
def pairs(args) -> int:
    rows_out = []
    stats = {"train_tasks_searched": 0, "train_tasks_with_steps": 0, "train_steps": {"size": 0, "speed": 0},
             "val_listings": 0, "val_accepted": 0, "pairs": {}, "held_out_tasks_in_pairs": 0}
    seen = set()

    def add(split, tid, goal, src_from, src_asm, src_val, tgt_asm, tgt_val, origin, kind):
        k = (tid, goal, hash(src_asm), hash(tgt_asm))
        if k in seen or tgt_val >= src_val:
            return
        seen.add(k)
        rows_out.append({"split": split, "task_id": tid, "goal": goal, "src_from": src_from, "src_asm": src_asm, "src_val": src_val,
                         "tgt_asm": tgt_asm, "tgt_val": tgt_val, "origin": origin, "kind": kind})
        kk = f"{split}/{origin}/{goal}/{kind}"
        stats["pairs"][kk] = stats["pairs"].get(kk, 0) + 1

    for r in read_jsonl(OUT / "train_search.jsonl"):
        stats["train_tasks_searched"] += 1
        got = False
        for goal, g in (r.get("goals") or {}).items():
            key = "size" if goal == "size" else "insn"
            ch = (g or {}).get("chain") or []
            if not ch:
                continue
            got = True
            stats["train_steps"][goal] += len(ch)
            srcs = [x for x in r["listings"] if goal == "size" or x["speed_ok"]]
            for i, step in enumerate(ch):
                kind = "final" if i == len(ch) - 1 else "intermediate"
                for x in srcs:   # compiler listing -> verified improvement
                    add(r["split"], r["task_id"], goal, x["from"], x["asm"], x[key], step["asm"], step[key], "train-search", kind)
                if i > 0:        # previous verified step -> next step
                    add(r["split"], r["task_id"], goal, "previous step", ch[i - 1]["asm"], ch[i - 1][key], step["asm"], step[key], "train-search", "step")
        stats["train_tasks_with_steps"] += got
    for r in read_jsonl(OUT / "val_log_pairs.jsonl"):
        stats["val_listings"] += 1
        if not r["accepted"]:
            continue
        stats["val_accepted"] += 1
        key = "size" if r["goal"] == "size" else "insn"
        for x in r["listings"]:
            if r["goal"] == "speed" and not x["speed_ok"]:
                continue
            add("val", r["task_id"], r["goal"], x["from"], x["asm"], x[key], r["asm"], r[key], r["src"], "final")
    ho = heldout_ids()
    stats["held_out_tasks_in_pairs"] = sum(1 for p in rows_out if p["task_id"] in ho)
    assert stats["held_out_tasks_in_pairs"] == 0, "held-out leak"
    stats["total_pairs"] = len(rows_out)
    stats["by_split"] = {s: sum(1 for p in rows_out if p["split"] == s) for s in ("train", "val")}
    stats["by_goal"] = {g: sum(1 for p in rows_out if p["goal"] == g) for g in ("size", "speed")}
    stats["tasks"] = len({p["task_id"] for p in rows_out})
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in rows_out))
    (OUT / "pairs_stats.json").write_text(json.dumps(stats, indent=1))
    log(f"pairs: {json.dumps(stats)}")
    return 0 if rows_out else 1


# ================================================================ F: search (round 8 again, under v3.1)
def search(args) -> int:
    out = OUT / "search.jsonl"
    done = {(r["task_id"], r["goal"]) for r in read_jsonl(out)}
    used_f = OUT / "stages" / "search_used_s.txt"
    used = float(used_f.read_text()) if used_f.is_file() else 0.0
    r8b = r8_search_best()
    model_best = {(r["task_id"], r["goal"]): r["best"]["asm"] for r in read_jsonl(OUT / "edits.jsonl") if r.get("best")}
    jobs = []
    for j in R8M.search_jobs():
        k = (j["task_id"], j["goal"])
        if k in done:
            continue
        extra = list(j.get("extra", []))
        if k in r8b:
            extra.append(r8b[k]["best"]["asm"])
        if k in model_best:
            extra.append(model_best[k])
        jobs.append({**j, "extra": extra})
    total_s = max(0.0, args.max_hours * 3600 - used)
    per = max(20.0, min(args.per_task_s, total_s * args.workers / max(1, len(jobs)) * 0.92))
    log(f"search: {len(jobs)} jobs pending ({len(done)} done), workers={args.workers}, per-job {per:.0f}s, wall left {total_s/3600:.2f} h")
    t0 = time.time()
    rc = wins = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(R8M._search_job, {**j, "budget_s": per, "seed": 9}): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                row = f.result()
            except Exception as exc:  # noqa: BLE001
                log(f"  {j['task_id']} {j['goal']}: error {exc!r}"); continue
            if row.get("interrupted"):
                rc = 3; continue
            append_jsonl(out, row)
            wins += bool(row.get("win"))
            log(f"  {row['split']} {row['task_id']} {row['goal']}: bar={row.get('bar')} best={row.get('best_val')} win={row.get('win')} (wins {wins})")
            if held() and rc == 0:
                for g in futs:
                    g.cancel()
                rc = 3
            if time.time() - t0 > total_s + per + 120:
                log("search: wall cap reached; cancelling the rest")
                for g in futs:
                    g.cancel()
                break
    used_f.parent.mkdir(parents=True, exist_ok=True)
    used_f.write_text(str(used + time.time() - t0))
    return rc


# ================================================================ E: audit + summary
CLAIM_CAP_S = 2400.0   # per claim: all three checks together; beyond it the claim counts as unverified (= failed)


def _cases(task, kind: str, n: int, seed: int, cons, budget_s: float = 900.0):
    """valid held-back inputs for (task, generator), built once per task and reused by every claim on that task"""
    import copy
    from e2m.harness.diff3 import _length_params, agrees, _key
    from e2m.harness.diff_holdout import holdout_case
    from e2m.harness.diff_holdout9 import case9
    from e2m.harness.emu import emulate
    from e2m.loop.round7_common import oracle_image
    k = (task.id, kind, seed, n)
    if k in _CASES:
        return _CASES[k]
    sig, orc, lenp = task.sig(), oracle_image(task), _length_params(task)
    seeds = [t.args for t in task.tests] or [[]]
    rng = random.Random(f"{kind}:{task.id}:{seed}")
    lim, wall, aglim = (1_000_000, 0.3, 1_000_000) if kind == "h1" else (3_000_000, 5.0, 3_000_000)
    gen = holdout_case if kind == "h1" else case9
    out, tries, t0 = [], 0, time.monotonic()
    while len(out) < n and tries < 3 * n and time.monotonic() - t0 < budget_s:
        tries += 1
        args = gen(task, rng.choice(seeds), rng, lenp)
        r = emulate(orc, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=lim, timeout_s=wall, check_abi=True)
        if not r.ok or not r.abi_ok or not agrees(cons, sig, args, r, aglim, wall if kind == "h1" else 1.0):
            continue
        out.append((args, _key(r), r.insn_count, r.return_value))
    _CASES[k] = out
    return out


_CASES: dict = {}


def _run_cases(task, asm, cases, deadline):
    import copy
    from e2m.harness.assemble import assemble
    from e2m.harness.diff3 import Check3, _key
    from e2m.harness.diff31 import CAND_CAP, CAND_RATIO, WALL1, WALL2
    from e2m.harness.emu import emulate
    sig = task.sig()
    cand = assemble(asm, syntax="auto")
    rng = random.Random(f"noise9:{task.id}")
    res = Check3(True)
    for args, key, insn, rv in cases:
        if time.monotonic() > deadline:
            res.ok, res.detail = False, "unverified: per-claim time cap reached"
            return res
        lim = min(CAND_CAP, max(20_000, CAND_RATIO * insn + 1000))
        noise = rng.getrandbits(32)
        c = emulate(cand, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=lim, timeout_s=WALL1, check_abi=True, entry_noise=noise)
        if c.status == "timeout":
            c = emulate(cand, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=lim, timeout_s=WALL2, check_abi=True, entry_noise=noise)
        res.n_cases += 1
        if not c.ok or not c.abi_ok or _key(c) != key:
            res.ok = False
            res.detail = f"mismatch: ref ret={rv!r} cand ret={c.return_value!r} status={c.status}"[:240]
            res.counterexample = {"args": args, "ref_return": rv, "cand_return": c.return_value, "cand_status": c.status}
            return res
    if res.n_cases < min(len(cases), 100) or res.n_cases == 0:
        res.ok, res.detail = False, f"too few valid held-back inputs ({res.n_cases})"
    return res


def _audit_task(job):
    """all claims on one task in one worker: the v3.1 pool and the held-back inputs are built once"""
    from e2m.loop.round8_common import consensus_images
    _clear()
    _CASES.clear()
    tid, claims = job
    t = tasks_by_id()[tid]
    cons = consensus_images(t)
    rows = []
    for (src, split, goal, asm, bar) in claims:
        t0 = time.monotonic()
        deadline = t0 + CLAIM_CAP_S
        key = "size" if goal == "size" else "insn"
        a = accept3(t, asm, n=N_FINAL, seed=424242)
        h = h9 = None
        if a["accepted"]:
            h = _run_cases(t, asm, _cases(t, "h1", N_FINAL, 909, cons), deadline)
            h9 = _run_cases(t, asm, _cases(t, "h9", 2000, 99, cons), deadline)
        mca = {cpu: {"cand": R8M.mca_cycles(asm, cpu), "bar": R8M.mca_cycles(bar["asm"], cpu)} for cpu in ("znver3", "skylake")}
        mca_ok = all(v["cand"] is not None and v["bar"] is not None and v["cand"] < v["bar"] for v in mca.values())
        rows.append({"src": src, "split": split, "task_id": tid, "goal": goal, "size": a.get("size"), "insn": a.get("insn"),
                     "bar": bar[key], "recheck_ok": a["accepted"], "recheck_detail": (a.get("v3_detail") or a.get("fail") or "")[:200],
                     "recheck_notes": a.get("notes"),
                     "holdout_ok": bool(h.ok) if h else True, "holdout_detail": (h.detail[:200] if h else "skipped: recheck failed"),
                     "holdout_counterexample": json.dumps(h.counterexample, default=str)[:300] if h and h.counterexample else None,
                     "holdout9_ok": bool(h9.ok) if h9 else True, "holdout9_cases": h9.n_cases if h9 else 0,
                     "holdout9_detail": (h9.detail[:200] if h9 else "skipped: recheck failed"),
                     "holdout9_counterexample": json.dumps(h9.counterexample, default=str)[:300] if h9 and h9.counterexample else None,
                     "mca": mca, "mca_improved": mca_ok, "seconds": round(time.monotonic() - t0, 1),
                     "asm_hash": hash(asm) & 0xFFFFFFFF})
    return rows


def _carry_task(job):
    _clear()
    tid, items = job
    t = tasks_by_id()[tid]
    out = []
    for goal, asm, bar in items:
        key = "size" if goal == "size" else "insn"
        a = accept3(t, asm, n=N_FINAL, seed=99)
        v = a.get(key)
        beats = a["accepted"] and v is not None and (v < bar[key] if goal == "size" else v <= 0.9 * bar[key])
        out.append({"task_id": tid, "goal": goal, "accepted": a["accepted"], "beats_bar": bool(beats), "val": v, "bar": bar[key],
                    "detail": (a.get("v3_detail") or a.get("fail") or "")[:200]})
    return out


def _group(items, tid_of):
    g: dict = {}
    for it in items:
        g.setdefault(tid_of(it), []).append(it)
    return g


def _run_groups(fn, groups, workers, sink, deadline_s, label):
    """submit one job per task, append each finished job's rows to `sink` (jsonl), stop submitting at the deadline"""
    t0 = time.time()
    n_rows = 0
    complete = True
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, g): g[0] for g in groups}
        for f in as_completed(futs):
            try:
                rows = f.result()
            except Exception as exc:  # noqa: BLE001
                log(f"  {label} {futs[f]}: error {exc!r}"); complete = False; continue
            for r in rows:
                append_jsonl(sink, r)
            n_rows += len(rows)
            log(f"  {label} {futs[f]}: {len(rows)} rows (total {n_rows}, {time.time()-t0:.0f}s)")
            if time.time() - t0 > deadline_s:
                log(f"{label}: wall cap reached; cancelling the rest"); complete = False
                for g in futs:
                    g.cancel()
                break
            if held():
                log(f"{label}: hold requested"); complete = False
                for g in futs:
                    g.cancel()
                break
    return complete


def audit(args) -> int:
    """E1: carried round-8 wins through v3.1, then the audit of every claim. Resumable; rows are appended per task."""
    bars = {r["task_id"]: r for r in read_jsonl(OUT / "bars.jsonl")}
    edits = read_jsonl(OUT / "edits.jsonl")
    s9 = [r for r in read_jsonl(OUT / "search.jsonl") if r.get("isa", "base") == "base"]
    r8best = r8_search_best()
    carry_f = OUT / "carried.jsonl"
    done_c = {(r["task_id"], r["goal"]) for r in read_jsonl(carry_f)}
    items = [(tid, goal, r["best"]["asm"], bars[tid][goal]) for (tid, goal), r in r8best.items()
             if r.get("win") and tid in bars and (bars[tid].get(goal) or {}).get("asm") and (tid, goal) not in done_c]
    log(f"audit: carrying {len(items)} round-8 search wins ({len(done_c)} done) through v3.1, workers={args.workers}")
    t0 = time.time()
    groups = [(tid, [(g, a, b) for _, g, a, b in v]) for tid, v in _group(items, lambda x: x[0]).items()]
    ok_c = _run_groups(_carry_task, groups, args.workers, carry_f, args.max_hours * 3600, "carry")
    carried = read_jsonl(carry_f)
    claims = []
    for r in edits:
        if r.get("win") and r.get("best") and (bars.get(r["task_id"], {}).get(r["goal"]) or {}).get("asm"):
            claims.append(("model", r["split"], r["task_id"], r["goal"], r["best"]["asm"], bars[r["task_id"]][r["goal"]]))
    for r in s9:
        if r.get("win") and r.get("best"):
            claims.append(("search", r["split"], r["task_id"], r["goal"], r["best"]["asm"], bars[r["task_id"]][r["goal"]]))
    for c in carried:
        if c["beats_bar"]:
            claims.append(("search-r8", split_of(c["task_id"]), c["task_id"], c["goal"], r8best[(c["task_id"], c["goal"])]["best"]["asm"],
                           bars[c["task_id"]][c["goal"]]))
    rows_f = OUT / "audit_rows.jsonl"
    done = {(r["src"], r["task_id"], r["goal"]) for r in read_jsonl(rows_f)}
    todo = [c for c in claims if (c[0], c[2], c[3]) not in done]
    log(f"audit: {len(claims)} claims, {len(done)} done, {len(todo)} to run; workers={args.workers}, per-claim cap {CLAIM_CAP_S:.0f}s")
    groups = [(tid, [(c[0], c[1], c[3], c[4], c[5]) for c in v]) for tid, v in _group(todo, lambda x: x[2]).items()]
    left = max(60.0, args.max_hours * 3600 - (time.time() - t0))
    ok_a = _run_groups(_audit_task, groups, args.workers, rows_f, left, "audit")
    n_done = len({(r["src"], r["task_id"], r["goal"]) for r in read_jsonl(rows_f)})
    complete = ok_c and ok_a and n_done >= len(claims)
    (OUT / "audit_status.json").write_text(json.dumps({"claims": len(claims), "audited": n_done, "carried": len(carried), "complete": complete,
                                                       "finished": datetime.now(tz=PT).isoformat()}))
    log(f"audit: {n_done}/{len(claims)} claims audited, complete={complete}")
    return 0 if complete else 4


def summary(args) -> int:
    sel = json.loads((OUT / "diff_selftest.json").read_text()) if (OUT / "diff_selftest.json").is_file() else {}
    err = R8M.write_erratum() if (OUT / "bars.jsonl").is_file() else {}
    bars = {r["task_id"]: r for r in read_jsonl(OUT / "bars.jsonl")}
    edits = read_jsonl(OUT / "edits.jsonl")
    s9 = [r for r in read_jsonl(OUT / "search.jsonl") if r.get("isa", "base") == "base"]
    hours = read_jsonl(OUT / "gpu_hours.jsonl")
    gpu_h = sum(r["seconds"] for r in hours if r.get("gpu")) / 3600
    train_h = sum(r["seconds"] for r in hours if r.get("gpu") and r["name"].startswith(("D0", "D1"))) / 3600
    pst = json.loads((OUT / "pairs_stats.json").read_text()) if (OUT / "pairs_stats.json").is_file() else {}
    lora = json.loads((ROOT / "runs/r9-lora/summary.json").read_text()) if (ROOT / "runs/r9-lora/summary.json").is_file() else {}
    carried = read_jsonl(OUT / "carried.jsonl")
    audit = read_jsonl(OUT / "audit_rows.jsonl")
    ast = json.loads((OUT / "audit_status.json").read_text()) if (OUT / "audit_status.json").is_file() else {"complete": False}
    audit_complete = bool(ast.get("complete"))
    r8best = r8_search_best()
    ok = lambda a: a["recheck_ok"] and a["holdout_ok"] and a["holdout9_ok"]  # noqa: E731
    (OUT / "audit.json").write_text(json.dumps({
        "what": "round 9 audit: every claim re-checked on 5,000 fresh v3.1 inputs, 5,000 diff_holdout.py inputs (round 8's "
                "generator, public since round 8) and 2,000 diff_holdout9.py inputs (written before any round-9 candidate, "
                "used only here); UB inputs skipped; llvm-mca on znver3 and skylake",
        "checked": len(audit), "failed": sum(not ok(a) for a in audit), "audit_complete": audit_complete, "status": ast, "carried_round8": carried, "rows": audit}, indent=1))
    res: dict[str, Any] = {"round": 9, "generated": datetime.now(tz=PT).isoformat(), "checker": "v3.1", "recheck_n": N_FINAL,
                           "selftest": {k: sel.get(k) for k in ("known_wrong_rejected", "n_known_wrong", "r8_failures_rejected",
                                                                "n_r8_failures", "equivalent_agreed", "n_equivalent",
                                                                "audited_wins_accepted", "n_audited_wins", "pass")},
                           "bars_replaced_vs_round7": len(err.get("bars_replaced", [])) if err else None,
                           "pairs": pst, "training": {k: lora.get(k) for k in ("train_examples", "train_loss", "elapsed_s",
                                                                                "global_steps", "epochs", "stopped", "max_len")},
                           "gpu_hours": round(gpu_h, 3), "gpu_hours_training": round(train_h, 3), "compiler_beat": {}}
    srcs = ("model", "search", "search-r8")
    for split in ("heldout", "val"):
        tids = [t for t, r in bars.items() if r["split"] == split]
        if not tids:
            continue
        blk = {"pass_set_tasks": len(tids)}
        for goal in ("size", "speed"):
            key = "size" if goal == "size" else "insn"
            g_ok = {s: {a["task_id"] for a in audit if a["split"] == split and a["goal"] == goal and a["src"] == s and ok(a)} for s in srcs}
            g_claim = {s: {a["task_id"] for a in audit if a["split"] == split and a["goal"] == goal and a["src"] == s} for s in srcs}
            either = set().union(*g_ok.values())
            search_any = g_ok["search"] | g_ok["search-r8"] | {t for (t, g) in r8_verified_search_wins() if g == goal}
            ratios = []
            for tid in either:
                vals = [a[key] for a in audit if a["task_id"] == tid and a["goal"] == goal and ok(a)]
                ratios.append(min(vals) / max(1, R8M.a_bar(bars, tid, goal)))
            mca_ok = {a["task_id"] for a in audit if a["split"] == split and a["goal"] == goal and ok(a) and a["mca_improved"]}
            blk[goal] = {"wins": {s: len(g_ok[s]) for s in srcs} | {"either": len(either)},
                         "claimed": {s: len(g_claim[s]) for s in srcs},
                         "win_tasks": {s: sorted(g_ok[s]) for s in srcs},
                         "model_unique": sorted(g_ok["model"] - search_any),
                         "median_ratio": round(st.median(ratios), 3) if ratios else None,
                         "mca_improved_both_cpus": sorted(mca_ok)}
        res["compiler_beat"][split] = blk
    fails = [a for a in audit if not ok(a)]
    res["audit"] = {"checked": len(audit), "failed": len(fails),
                    "failures": [{k: a[k] for k in ("src", "split", "task_id", "goal", "recheck_detail", "holdout_detail", "holdout9_detail")} for a in fails],
                    "carried_round8": {"n": len(carried), "accepted_by_v31": sum(c["accepted"] for c in carried),
                                       "still_beat_bar": sum(c["beats_bar"] for c in carried),
                                       "rejected": [f"{c['task_id']}:{c['goal']} {c['detail'][:80]}" for c in carried if not c["accepted"]]}}
    ho = res["compiler_beat"].get("heldout", {})
    W = sum((ho.get(g) or {}).get("wins", {}).get("either", 0) for g in ("size", "speed"))
    mca5 = len((ho.get("speed") or {}).get("mca_improved_both_cpus", []))
    fails_ho = [a for a in fails if a["split"] == "heldout"]
    model_fails_ho = [a for a in fails_ho if a["src"] == "model"]
    mu = sum(len((ho.get(g) or {}).get("model_unique", [])) for g in ("size", "speed"))
    rate = round(mu / gpu_h, 2) if gpu_h > 0.01 else None
    gate_ok = bool(sel.get("pass"))
    if not gate_ok:
        outcome = "Checker gate failed (stopped after stage B)"
    elif W >= 30 and not fails_ho and mca5 >= 5:
        outcome = "Win"
    elif W < 10:
        outcome = "No win"
    else:
        outcome = "Partial"
    mk = (OUT / "model_kind.txt").read_text().strip() if (OUT / "model_kind.txt").is_file() else "--tuned"
    tuned = mk == "--tuned"
    pilot = json.loads((ROOT / "runs/r9-lora-pilot/pilot.json").read_text()) if (ROOT / "runs/r9-lora-pilot/pilot.json").is_file() else None
    p1 = json.loads((OUT / "edits_pass1_end.json").read_text()) if (OUT / "edits_pass1_end.json").is_file() else None
    mu_p1 = None
    if p1:
        ids = {(r["task_id"], r["goal"]) for r in edits if r.get("pass", 1) == 1 and r.get("win") and r["split"] == "heldout"}
        uniq_ids = {(t, g) for g in ("size", "speed") for t in (ho.get(g) or {}).get("model_unique", [])}
        mu_p1 = len(ids & uniq_ids)
        h1 = train_h + p1["elapsed_s"] / 3600
        pass1_rate = round(mu_p1 / h1, 2) if h1 > 0.01 else None
    else:
        pass1_rate = None
    ft_success = bool(tuned and rate is not None and rate > 2.97 and rate >= 3 and not model_fails_ho)
    res["decision"] = {"outcome": outcome, "heldout_verified_wins": W, "heldout_claims_failed": len(fails_ho),
                       "heldout_speed_wins_mca_both": mca5, "model_unique_wins": mu, "gpu_hours_incl_training": round(gpu_h, 3),
                       "model_unique_per_gpu_h": rate, "round8_untrained_rate": 2.97, "model_heldout_claims_failed": len(model_fails_ho),
                       "fine_tuned_model_success": ft_success, "model_kind": "fine-tuned" if tuned else "untrained 7B (pilot gate failed or no adapter)",
                       "pilot_gate": pilot, "pass1_model_unique": mu_p1, "pass1_only_per_gpu_h": pass1_rate, "model_worth_keeping": bool(rate is not None and rate >= 3),
                       "checker_gate": gate_ok}
    res["search_stats"] = {"jobs": len(s9), "tried": sum(r.get("tried", 0) for r in s9),
                           "near_miss_heldout": sum(1 for r in s9 if r.get("near_miss") and r["split"] == "heldout"),
                           "v3_rejects": sum(r.get("v3_rejects", 0) for r in s9)}
    res["model_stage"] = {"jobs": len(edits), "heldout_jobs": sum(r["split"] == "heldout" for r in edits),
                          "claimed_wins": sum(bool(r.get("win")) for r in edits)}
    (OUT / "RESULTS.json").write_text(json.dumps(res, indent=1))
    _write_md(res, audit, ok)
    _update_status(res)
    log(f"summary: outcome={outcome} W={W} fails_ho={len(fails_ho)} mca5={mca5} model_unique={mu} rate={rate} success={ft_success}")
    if not audit_complete:
        log("summary: audit INCOMPLETE; RESULTS.json/SUMMARY.md written as partial; no done file"); return 4
    if not args.no_done:
        (ROOT / "logs" / "round9.done").write_text(datetime.now(tz=PT).isoformat() + "\n")
    return 0


def _write_md(res, audit, ok) -> None:
    d = res["decision"]
    s = res["selftest"]
    L = ["# Round 9 summary", "", f"Generated {res['generated']} (PT). Checker v3.1. GPU hours {res['gpu_hours']} "
         f"(training {res['gpu_hours_training']}).", "",
         f"**Decision: {d['outcome']}.** Held-out verified wins (task-goals, any source): {d['heldout_verified_wins']}; held-out "
         f"claims that failed the audit: {d['heldout_claims_failed']}; held-out speed wins that also improve llvm-mca on znver3 "
         f"and skylake: {d['heldout_speed_wins_mca_both']}.", "",
         f"**Model ({d['model_kind']}): {'success' if d['fine_tuned_model_success'] else 'not a success'}.** Pilot gate: {d['pilot_gate'] and d['pilot_gate'].get('pass')}; first-pass-only rate {d['pass1_only_per_gpu_h']} per GPU h. Model-unique held-out verified "
         f"wins {d['model_unique_wins']} in {d['gpu_hours_incl_training']} GPU h (training included) = {d['model_unique_per_gpu_h']} "
         f"per GPU h (round 8 untrained: 2.97; the bar is > 2.97 and >= 3, with 0 audit failures among the model's held-out "
         f"claims: {d['model_heldout_claims_failed']}).", "",
         "## Checker v3.1 gate (stage A)", "",
         f"Known-wrong round-7 wins rejected {s.get('known_wrong_rejected')}/{s.get('n_known_wrong')}; round-8 audit failures "
         f"rejected {s.get('r8_failures_rejected')}/{s.get('n_r8_failures')}; equivalent pairs accepted "
         f"{s.get('equivalent_agreed')}/{s.get('n_equivalent')}; audited round-7 wins still accepted "
         f"{s.get('audited_wins_accepted')}/{s.get('n_audited_wins')}. Pass: {s.get('pass')}.", "",
         "## Training data (stages T and P)", "", "```", json.dumps(res.get("pairs"), indent=1), "```", "",
         "## Fine-tune", "", "```", json.dumps(res.get("training"), indent=1), "```", ""]
    for split, blk in res["compiler_beat"].items():
        L += [f"## {split}: beating the best compiler bar", "",
              "| Goal | Tasks | Model | Search (r9) | Search (r8, carried) | Any | Model-unique | Median ratio | llvm-mca better (both) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g in ("size", "speed"):
            x = blk.get(g)
            if x:
                w = x["wins"]
                L.append(f"| {g} | {blk['pass_set_tasks']} | {w['model']} | {w['search']} | {w['search-r8']} | {w['either']} | "
                         f"{len(x['model_unique'])} | {x['median_ratio']} | {len(x['mca_improved_both_cpus'])} |")
        L.append("")
    L += ["Model-unique held-out wins: " + (", ".join(f"{t} ({g})" for g in ("size", "speed")
                                                       for t in (res['compiler_beat'].get('heldout', {}).get(g) or {}).get('model_unique', [])) or "none"), ""]
    L += ["## Audit", "", f"{res['audit']['checked']} claims checked; {res['audit']['failed']} failed. Round-8 search wins carried: "
          f"{res['audit']['carried_round8']['n']}, accepted by v3.1 {res['audit']['carried_round8']['accepted_by_v31']}, still beat "
          f"the bar {res['audit']['carried_round8']['still_beat_bar']}.", ""]
    for f in res["audit"]["failures"]:
        L.append(f"- {f['src']} {f['split']} {f['task_id']} {f['goal']}: {f['recheck_detail'] or f['holdout_detail'] or f['holdout9_detail']}")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    fa = ["# Round 9 failure analysis", "", f"Search: {res['search_stats']}. Model stage: {res['model_stage']}.", "",
          "Claims removed by the audit:", ""]
    for a in audit:
        if not ok(a):
            fa.append(f"- {a['src']} {a['split']} {a['task_id']} {a['goal']}: recheck_ok={a['recheck_ok']} holdout_ok={a['holdout_ok']} "
                      f"holdout9_ok={a['holdout9_ok']} {a['recheck_detail'] or a['holdout_detail'] or a['holdout9_detail']} "
                      f"{a.get('holdout_counterexample') or a.get('holdout9_counterexample') or ''}")
    fa += ["", "Round-8 search wins v3.1 rejects:", ""] + [f"- {x}" for x in res["audit"]["carried_round8"]["rejected"]]
    fa += ["", "Speed wins whose llvm-mca estimate is not better on both CPUs:", ""]
    for a in audit:
        if a["goal"] == "speed" and ok(a) and not a["mca_improved"]:
            fa.append(f"- {a['src']} {a['split']} {a['task_id']}: {json.dumps(a['mca'])}")
    (OUT / "failure_analysis.md").write_text("\n".join(fa) + "\n")


def _update_status(res) -> None:
    p = ROOT / "STATUS.md"
    d = res["decision"]
    block = ["", "## Round 9 (checker v3.1, fine-tuned 7B edits)", "",
             f"Finished {res['generated']} (PT). Decision **{d['outcome']}**: {d['heldout_verified_wins']} held-out verified wins, "
             f"{d['heldout_claims_failed']} audit failures, {d['heldout_speed_wins_mca_both']} llvm-mca speed wins. Fine-tuned model: "
             f"{d['model_unique_wins']} model-unique wins in {d['gpu_hours_incl_training']} GPU h = {d['model_unique_per_gpu_h']}/GPU h "
             f"({'success' if d['fine_tuned_model_success'] else 'not a success'}; round 8 untrained 2.97). Pairs: "
             f"{(res.get('pairs') or {}).get('total_pairs')}. Details: runs/round9/SUMMARY.md.", ""]
    s = p.read_text() if p.is_file() else ""
    marker = "## Round 9 (checker v3.1"
    if marker in s:
        s = s[: s.index(marker)].rstrip() + "\n"
    p.write_text(s.rstrip() + "\n" + "\n".join(block))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("gate", "revalidate", "data", "val_logs", "pairs", "search", "audit", "summary"):
        s = sub.add_parser(name)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--max-hours", type=float, default=1.0)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--per-task-s", type=float, default=3600.0)
        s.add_argument("--n-tasks", type=int, default=200)
        s.add_argument("--goal-s", type=float, default=70.0)
        s.add_argument("--no-done", action="store_true")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--isa", action="store_true")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stages").mkdir(exist_ok=True)
    fn = {"gate": gate, "revalidate": R8M.revalidate, "data": data, "val_logs": val_logs, "pairs": pairs, "search": search,
          "audit": audit, "summary": summary}[args.cmd]
    return fn(args)


if __name__ == "__main__":
    sys.exit(main())
