"""Round 10: search upgrades, measured as separate flags and together, on the round-9 held-out task set.

Arms (same seeds, same per-job loop budget, same worker count, run one after another):
  base  round-9 search as is (mutate8, counted instructions / bytes)
  mca   3.1  speed jobs only: llvm-mca predicted cycles (znver3 and skylake, max of the two ratios to the bar), cached
  kc    3.2  kill cache: inputs that killed earlier candidates (per task, on disk) are run first. Verdict-preserving
  big   3.3  bigger moves (e2m/loop/moves10.py): window rewrites, strength reduction, idioms, recoloring
  all   mca + kc + big
Stages: pools (pickle each task's v3.1 checker once so no job pays the pool build) -> arms -> kcverify (candidates
checked both ways) -> audit (5,000 v3.1 + 5,000 diff_holdout + 2,000 diff_holdout9 + llvm-mca, deduped over arms) ->
summary (SUMMARY.md, RESULTS.json, DONE only on success).

  python -m e2m.loop.search10 run [--workers 12 --budget-s 100 --max-hours 5.5 --limit N]
CPU only: CUDA is never touched, ~/gpu.lock is never read or written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("E2M_CHECKER", "v3.1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("E2M_NO_DEADLINE", "1")

from e2m.harness.assemble import AssembleError, assemble  # noqa: E402
from e2m.harness.diff3 import _key  # noqa: E402
from e2m.loop import round8 as R8M  # noqa: E402
from e2m.loop import round8_common as RC  # noqa: E402
from e2m.loop.moves10 import Mover  # noqa: E402
from e2m.loop.round7_common import ROOT, append_jsonl, measure, read_jsonl, strip_asm  # noqa: E402
from e2m.loop.round8_common import N_FINAL, N_V3, accept3, checker, tasks_by_id  # noqa: E402

OUT = Path(os.environ.get("E2M_R10_OUT", str(ROOT / "runs" / "search-r10")))
R9 = ROOT / "runs" / "round9"
POOLS = OUT / "pools"
PT = R8M.PT
ARMS: dict[str, dict[str, Any]] = {
    "base": {"goals": ("size", "speed"), "log_cands": True},
    "mca": {"goals": ("speed",), "mca": True},
    "kc": {"goals": ("size", "speed"), "kc": True},
    "big": {"goals": ("size", "speed"), "big": True},
    "all": {"goals": ("size", "speed"), "mca": True, "kc": True, "big": True},
}
SCALE = 100000   # mca score = int(SCALE * max(cycles_znver3/bar_znver3, cycles_skylake/bar_skylake)); < SCALE = better on both
MAX_KILLERS = 96
CPUS = ("znver3", "skylake")


def log(msg: str) -> None:
    print(f"{datetime.now(tz=PT).strftime('%Y-%m-%dT%H:%M:%S%z')} [search10] {msg}", flush=True)


def akey(args) -> str:
    return hashlib.md5(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()


def sha(asm: str) -> str:
    return hashlib.sha1(strip_asm(asm).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------- mca cache (3.1)
class McaCache:
    """llvm-mca total cycles per (listing, cpu): in-process dict plus a shared sqlite file"""

    def __init__(self, path: Path):
        self.path, self.mem, self.db = path, {}, None
        self.hits = self.misses = self.mca_s = 0.0

    def _db(self):
        if self.db is None:
            self.db = sqlite3.connect(str(self.path), timeout=60)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS mca (k TEXT PRIMARY KEY, cyc INTEGER)")
        return self.db

    def get(self, asm: str, cpu: str) -> int | None:
        k = hashlib.sha1((strip_asm(asm) + "|" + cpu).encode()).hexdigest()
        if k in self.mem:
            self.hits += 1
            return self.mem[k]
        try:
            row = self._db().execute("SELECT cyc FROM mca WHERE k=?", (k,)).fetchone()
        except Exception:  # noqa: BLE001
            row = None
        if row is not None:
            v = None if row[0] < 0 else row[0]
            self.mem[k] = v
            self.hits += 1
            return v
        self.misses += 1
        t0 = time.time()
        v = R8M.mca_cycles(asm, cpu)
        self.mca_s += time.time() - t0
        self.mem[k] = v
        try:
            self._db().execute("INSERT OR REPLACE INTO mca VALUES (?,?)", (k, -1 if v is None else v))
            self._db().commit()
        except Exception:  # noqa: BLE001
            pass
        return v

    def score(self, asm: str, bar_cyc: dict[str, int]) -> int | None:
        r = []
        for cpu in CPUS:
            c = self.get(asm, cpu)
            if c is None:
                return None
            r.append(c / bar_cyc[cpu])
        return int(SCALE * max(r))

    def both(self, asm: str) -> dict[str, int | None]:
        return {cpu: self.get(asm, cpu) for cpu in CPUS}


_MCA: McaCache | None = None


def mca_cache() -> McaCache:
    global _MCA
    if _MCA is None:
        _MCA = McaCache(OUT / "mca_cache.sqlite")
    return _MCA


# ---------------------------------------------------------------------------------------------- kill cache (3.2)
class _Fixed:
    def __init__(self, v):
        self.v = v

    def getrandbits(self, k):  # noqa: ARG002
        return self.v


class Killers:
    """per-task set of inputs that killed earlier candidates; persisted as jsonl (one file per task)"""

    def __init__(self, path: Path | None):
        self.path, self.keys, self.hits, self.size = path, {}, {}, -1
        self.reload()

    def reload(self) -> None:
        if not self.path or not self.path.is_file():
            return
        sz = self.path.stat().st_size
        if sz == self.size:
            return
        self.size = sz
        for line in self.path.read_text().splitlines():
            try:
                k = json.loads(line)["k"]
            except Exception:  # noqa: BLE001
                continue
            self.keys.setdefault(k, 0)

    def add(self, args, fam=None) -> None:
        k = akey(args)
        if k in self.keys:
            return
        self.keys[k] = 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:   # O_APPEND: whole short lines from concurrent workers do not interleave
                f.write(json.dumps({"k": k, "fam": fam, "args": args}, default=str) + "\n")

    def ordered(self) -> list[str]:
        return sorted(self.keys, key=lambda k: -self.keys[k])[:MAX_KILLERS]


def _pkey(p: dict) -> str:
    if "_k" not in p:
        p["_k"] = akey(p["args"])
    return p["_k"]


def killer_first(c, text: str, seed: int, killers: Killers) -> bool:
    """True if a stored killer that is in this check's selection (v3.1, n=N_V3, `seed`) kills the candidate.
    Every killer is run on the same input with the same entry noise the full check would use at that position, so a True
    here means the full check would also have rejected: verdicts are unchanged, only the order of the runs differs."""
    killers.reload()
    if not killers.keys:
        return False
    try:
        cand = assemble(text, syntax="auto")
    except Exception:  # noqa: BLE001
        return False
    sel = c.selection(N_V3, seed)
    nrng = random.Random(f"noise:{c.task.id}:{seed}")
    noise = [nrng.getrandbits(32) for _ in sel]
    pos = {}
    for n, i in enumerate(sel):
        p = i if isinstance(i, dict) else c.pool[i]
        pos.setdefault(_pkey(p), n)
    for k in killers.ordered():
        n = pos.get(k)
        if n is None:
            continue
        i = sel[n]
        p = i if isinstance(i, dict) else c.pool[i]
        r = c._run_cand(cand, p, _Fixed(noise[n]))
        if not r.ok or not r.abi_ok or _key(r) != p["key"]:
            killers.keys[k] += 1
            return True
    return False


def verdict_old(t, text: str, seed: int) -> dict[str, Any]:
    q = accept3(t, text, n=N_V3, seed=seed, quick=300)
    if q["accepted"]:
        q = accept3(t, text, n=N_V3, seed=seed)
    return q


def verdict_kc(t, text: str, seed: int, killers: Killers) -> dict[str, Any]:
    """the candidate has already passed the tests in the search loop; killers go before the quick + full v3.1 run"""
    if killer_first(checker(t), text, seed, killers):
        return {"accepted": False, "stage": "v3-killcache", "kc_hit": True}
    q = verdict_old(t, text, seed)
    ce = q.get("counterexample")
    if not q["accepted"] and ce and isinstance(ce, dict) and "args" in ce:
        killers.add(ce["args"], ce.get("family"))
    return q


# ---------------------------------------------------------------------------------------------- pools
def _pool_job(tid: str) -> dict[str, Any]:
    out = POOLS / f"{tid}.pkl"
    if out.is_file():
        return {"task_id": tid, "cached": True}
    t0 = time.time()
    t = tasks_by_id()[tid]
    c = checker(t)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(c, f)
    tmp.rename(out)
    return {"task_id": tid, "seconds": round(time.time() - t0, 1), "pool": len(c.pool), "stress": len(c.stress)}


def _load_pool(t) -> None:
    k = f"{t.id}:0"
    for kk in [kk for kk in RC._CHECKERS if kk != k]:
        del RC._CHECKERS[kk]
    if k not in RC._CHECKERS:
        with open(POOLS / f"{t.id}.pkl", "rb") as f:
            RC._CHECKERS[k] = pickle.load(f)


def heldout_jobs(limit: int = 0) -> list[dict[str, Any]]:
    bars = [r for r in read_jsonl(R9 / "bars.jsonl") if r["split"] == "heldout"]
    order = {t: i for i, t in enumerate(tasks_by_id())}
    jobs = []
    for r in bars:
        surv: dict = {}
        for w in r["r7_wins"]:
            if w["v3_ok"]:
                surv.setdefault(w["goal"], []).append(w["asm"])
        for goal in ("size", "speed"):
            b = r.get(goal)
            if not b or b.get("none_accepted"):
                continue
            jobs.append({"split": "heldout", "task_id": r["task_id"], "goal": goal, "isa": False, "bar": b,
                         "extra": surv.get(goal, [])})
    jobs.sort(key=lambda j: (order.get(j["task_id"], 1e9), j["goal"]))
    return jobs[:limit] if limit else jobs


def pools(args) -> int:
    POOLS.mkdir(parents=True, exist_ok=True)
    tids = sorted({j["task_id"] for j in heldout_jobs(args.limit)})
    todo = [t for t in tids if not (POOLS / f"{t}.pkl").is_file()]
    log(f"pools: {len(tids)} tasks, {len(todo)} to build, workers={args.workers}")
    bad = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_pool_job, t): t for t in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
                log(f"  pool {r}")
            except Exception as exc:  # noqa: BLE001
                bad += 1
                log(f"  pool {futs[f]}: ERROR {exc!r}")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------- the search job
def _job(job: dict[str, Any]) -> dict[str, Any]:
    arm, fl = job["arm"], job["flags"]
    t = tasks_by_id()[job["task_id"]]
    t_job = time.time()
    if t_job > job["deadline"]:
        return {"skipped": "deadline", **R8M._rowhead(job), "arm": arm}
    _load_pool(t)
    import gc
    gc.collect()
    goal, budget_s, seed = job["goal"], job["budget_s"], job["seed"]
    key = "size" if goal == "size" else "insn"
    bar = job["bar"]
    barv = bar[key]
    cache = mca_cache()
    use_mca = bool(fl.get("mca")) and goal == "speed"
    bar_cyc = None
    if use_mca or goal == "speed":
        bar_cyc = cache.both(bar["asm"])
        if any(v is None for v in bar_cyc.values()):
            bar_cyc = None
            use_mca = False
    kcs = Killers(OUT / "arms" / arm / "kill" / f"{t.id}.jsonl") if fl.get("kc") else None
    mover = Mover(False, bool(fl.get("big")), goal=goal)
    rng = random.Random(f"r8:{t.id}:{goal}:False:{seed}")   # the round-9 search's own stream, so arms share seeds

    def score(m, text):
        if goal == "size":
            return m["size"]
        if use_mca:
            return cache.score(text, bar_cyc)
        return m["insn"]

    starts = [(n, strip_asm(a)) for n, a in R8M._starts(t, bar, False)] + [(f"r7-win-{i}", strip_asm(a)) for i, a in enumerate(job.get("extra", []))]
    measured = []
    for name, a in starts:
        m = measure(t, a)
        if m["passed"]:
            v = score(m, a)
            if v is not None:
                measured.append((name, a.splitlines(), v))
    if not measured:
        return {**R8M._rowhead(job), "arm": arm, "error": "no start passes tests", "win": False, "seconds": round(time.time() - t_job, 1)}
    checker(t)
    measured.sort(key=lambda x: x[2])
    best_name, best_lines, best_val = measured[0]
    if use_mca:   # starts are not verified: an unverified start must not block proposals, so the bar's own score is the line to beat
        bv = [x for x in measured if x[0] == "bar"]
        if bv:
            best_val = bv[0][2]
    cur_lines, cur = best_lines, best_val
    accepted_best = None
    tried = passed = proposals = v3_rejects = kc_hits = 0
    check_s = 0.0
    mv: dict[str, list[int]] = {}   # move -> [tried, passed tests, improved on cur, proposed (below best), v3.1-accepted]
    rejected_below_bar = None
    seen: set[int] = set()
    n_restart = 0
    restart_every = max(30.0, budget_s / 8)
    last_restart = time.time()
    win_thr = barv if goal == "size" else (SCALE - 1 if use_mca else 0.9 * barv)
    cands_log = []
    t0 = time.time()
    while time.time() - t0 < budget_s:
        frac = (time.time() - t0) / budget_s
        T = max(1e-6, 0.03 * max(1, cur) * (1 - frac))
        cand = mover(cur_lines, rng)
        last = mover.last
        if cand is not None and rng.random() < 0.3:
            c2 = mover(cand, rng)
            if c2 is not None:
                cand, last = c2, (last if mover.last == "r8" else mover.last)
        if cand is None:
            continue
        h = hash("\n".join(cand))
        if h in seen:
            continue
        seen.add(h)
        tried += 1
        s_ = mv.setdefault(last, [0, 0, 0, 0, 0])
        s_[0] += 1
        text = "\n".join(cand) + "\n"
        m = measure(t, text, timeout_s=0.2)
        if not m["passed"]:
            continue
        passed += 1
        s_[1] += 1
        v = score(m, text)
        if v is None:
            continue
        if v < cur:
            s_[2] += 1
        if v < best_val:
            proposals += 1
            s_[3] += 1
            tc = time.time()
            q = verdict_kc(t, text, proposals, kcs) if kcs is not None else verdict_old(t, text, proposals)
            dt = time.time() - tc
            check_s += dt
            kc_hits += bool(q.get("kc_hit"))
            if fl.get("log_cands") and len(cands_log) < 60:
                cands_log.append({"goal": goal, "seed": proposals, "asm": text, "accepted": bool(q["accepted"]), "sec": round(dt, 3)})
            if not q["accepted"]:
                v3_rejects += 1
                if v <= win_thr and (rejected_below_bar is None or v < rejected_below_bar["val"]):
                    rejected_below_bar = {"val": v, "asm": text, "detail": (q.get("v3_detail") or "")[:200],
                                          "counterexample": json.dumps(q.get("counterexample"), default=str)[:400]}
                continue
            s_[4] += 1
            best_lines, best_val = cand, v
            cur_lines, cur = cand, v
            accepted_best = {"asm": text, "size": m["size"], "insn": m["insn"]}
        elif v <= cur or rng.random() < math.exp(-(v - cur) / T):
            cur_lines, cur = cand, v
        if time.time() - last_restart > restart_every:
            n_restart += 1
            last_restart = time.time()
            _, cur_lines, cur = rng.choice(measured) if rng.random() < 0.5 else (None, best_lines, best_val)
    loop_s = time.time() - t0
    final = None
    final_detail = None
    if accepted_best:
        a = accept3(t, accepted_best["asm"], n=N_FINAL, seed=99)
        if a["accepted"]:
            final = {**accepted_best, "edge_coverage": a.get("edge_coverage"), "v3_cases": a.get("v3_cases")}
        else:
            final_detail = (a.get("v3_detail") or a.get("fail") or "")[:200]
    win = bool(final) and (final["size"] < barv if goal == "size" else final["insn"] <= 0.9 * barv)
    win_mca = False
    mca_final = None
    if final and goal == "speed" and bar_cyc:
        mca_final = cache.both(final["asm"])
        win_mca = all(mca_final[c] is not None and mca_final[c] < bar_cyc[c] for c in CPUS) and final["insn"] <= barv
    if fl.get("log_cands") and cands_log:
        for r in cands_log:
            append_jsonl(OUT / "arms" / arm / "cands" / f"{t.id}.jsonl", r)
    return {**R8M._rowhead(job), "arm": arm, "bar": barv, "bar_from": f"{bar.get('compiler')} {bar.get('opt')}",
            "bar_mca": bar_cyc, "start": measured[0][2], "start_from": measured[0][0], "n_starts": len(measured),
            "tried": tried, "passed_tests": passed, "proposals": proposals, "v3_rejects": v3_rejects, "kc_hits": kc_hits,
            "kc_killers": len(kcs.keys) if kcs is not None else None, "restarts": n_restart, "check_s": round(check_s, 2),
            "loop_s": round(loop_s, 2), "moves": mv, "best": final, "best_val": final[key] if final else None,
            "final_rejected": final_detail, "win": win, "win_mca": win_mca, "claim": bool(win or win_mca), "mca_final": mca_final,
            "objective": "mca" if use_mca else key, "near_miss": (not (win or win_mca)) and rejected_below_bar is not None,
            "rejected_below_bar": rejected_below_bar, "mca_cache": [cache.hits, cache.misses, round(cache.mca_s, 2)],
            "seconds": round(time.time() - t_job, 1)}


def arms_stage(args) -> int:
    rc = 0
    jobs_all = heldout_jobs(args.limit)
    for arm in args.arms:
        fl = ARMS[arm]
        d = OUT / "arms" / arm
        d.mkdir(parents=True, exist_ok=True)
        f = d / "search.jsonl"
        jobs = [j for j in jobs_all if j["goal"] in fl["goals"]]
        done = {(r["task_id"], r["goal"]) for r in read_jsonl(f) if not r.get("skipped")}
        todo = [j for j in jobs if (j["task_id"], j["goal"]) not in done]
        st_f = d / "arm_stats.json"
        st = json.loads(st_f.read_text()) if st_f.is_file() else {"wall_s": 0.0}
        log(f"arm {arm}: {len(jobs)} jobs, {len(todo)} to run, budget {args.budget_s:.0f}s/job, workers={args.workers}, flags={ {k: v for k, v in fl.items() if k != 'goals'} }")
        if not todo:
            continue
        t0 = time.time()
        n = wins = 0
        with ProcessPoolExecutor(args.workers) as ex:
            futs = {ex.submit(_job, {**j, "arm": arm, "flags": fl, "budget_s": args.budget_s, "seed": 10, "deadline": args.deadline}): j for j in todo}
            for fu in as_completed(futs):
                j = futs[fu]
                try:
                    row = fu.result()
                except Exception as exc:  # noqa: BLE001
                    log(f"  {arm} {j['task_id']} {j['goal']}: ERROR {exc!r}")
                    rc = 1
                    continue
                if row.get("skipped"):
                    rc = 1
                    continue
                append_jsonl(f, row)
                n += 1
                wins += bool(row.get("claim"))
                log(f"  {arm} {row['task_id']} {row['goal']}: bar={row.get('bar')} best={row.get('best_val')} win={row.get('win')} "
                    f"mca_win={row.get('win_mca')} tried={row.get('tried')} kc_hits={row.get('kc_hits')} ({n}/{len(todo)}, claims {wins})")
        st["wall_s"] = st.get("wall_s", 0.0) + time.time() - t0
        st["finished"] = datetime.now(tz=PT).isoformat()
        st["workers"], st["budget_s"] = args.workers, args.budget_s
        st_f.write_text(json.dumps(st))
        if rc:
            break
    return rc


# ---------------------------------------------------------------------------------------------- kill-cache verification
def _kcv_task(job):
    tid, items = job
    t = tasks_by_id()[tid]
    _load_pool(t)
    kc = Killers(None)
    rows = []
    c = checker(t)
    for it in items:
        t0 = time.time()
        old = verdict_old(t, it["asm"], it["seed"])
        d_old = time.time() - t0
        t0 = time.time()
        hit = killer_first(c, it["asm"], it["seed"], kc)
        if hit:
            new_acc, new_stage = False, "v3-killcache"
        else:
            nv = verdict_old(t, it["asm"], it["seed"])
            new_acc, new_stage = bool(nv["accepted"]), nv.get("stage")
        d_new = time.time() - t0
        ce = old.get("counterexample")
        if not old["accepted"] and ce and isinstance(ce, dict) and "args" in ce:
            kc.add(ce["args"])
        rows.append({"task_id": tid, "goal": it["goal"], "seed": it["seed"], "old_accepted": bool(old["accepted"]),
                     "new_accepted": new_acc, "match": bool(old["accepted"]) == new_acc, "old_s": round(d_old, 3),
                     "new_s": round(d_new, 3), "kc_hit": hit, "old_stage": old.get("stage"), "new_stage": new_stage})
    return rows


def kcverify(args) -> int:
    out = OUT / "kc_verify.jsonl"
    if out.is_file() and read_jsonl(out) and not args.limit:
        return 0
    cands = []
    for p in sorted((OUT / "arms" / "base" / "cands").glob("*.jsonl")):
        for r in read_jsonl(p):
            cands.append({**r, "task_id": p.stem})
    rng = random.Random(7)
    acc = [c for c in cands if c["accepted"]]
    rej = [c for c in cands if not c["accepted"]]
    rng.shuffle(rej)
    sample = acc[:200] + rej[:1500]
    keep = {(c["task_id"], c["goal"], c["seed"], sha(c["asm"])) for c in sample}
    by: dict[str, list] = {}
    for c in cands:   # original (time) order within a task
        if (c["task_id"], c["goal"], c["seed"], sha(c["asm"])) in keep:
            by.setdefault(c["task_id"], []).append(c)
    log(f"kcverify: {len(cands)} logged v3.1-stage candidates ({len(acc)} accepted); checking {len(keep)} both ways on {len(by)} tasks")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_kcv_task, (tid, v)): tid for tid, v in by.items()}
        for fu in as_completed(futs):
            try:
                for r in fu.result():
                    append_jsonl(out, r)
            except Exception as exc:  # noqa: BLE001
                log(f"  kcverify {futs[fu]}: ERROR {exc!r}")
                return 1
            if time.time() > args.deadline or time.time() - t0 > 3000:
                log("kcverify: time cap; remaining tasks cancelled")
                for g in futs:
                    g.cancel()
                break
    return 0 if read_jsonl(out) else 1


# ---------------------------------------------------------------------------------------------- audit
def claims_from_arms() -> dict[tuple[str, str, str], dict[str, Any]]:
    bars = {r["task_id"]: r for r in read_jsonl(R9 / "bars.jsonl")}
    out: dict = {}
    for arm in ARMS:
        for r in read_jsonl(OUT / "arms" / arm / "search.jsonl"):
            if r.get("claim") and r.get("best"):
                k = (r["task_id"], r["goal"], sha(r["best"]["asm"]))
                out.setdefault(k, {"asm": r["best"]["asm"], "bar": bars[r["task_id"]][r["goal"]], "arms": []})["arms"].append(arm)
    return out


def audit(args) -> int:
    from e2m.loop import round9 as R9M
    cl = claims_from_arms()
    rows_f = OUT / "audit_rows.jsonl"
    done = {(r["task_id"], r["goal"], r["src"]) for r in read_jsonl(rows_f)}
    todo = {k: v for k, v in cl.items() if (k[0], k[1], k[2]) not in done}
    log(f"audit: {len(cl)} unique claims over all arms, {len(done)} done, {len(todo)} to run, workers={args.workers}")
    groups: dict[str, list] = {}
    for (tid, goal, h), v in todo.items():
        groups.setdefault(tid, []).append((h, "heldout", goal, v["asm"], v["bar"]))
    jobs = [(tid, c) for tid, c in groups.items()]
    left = max(60.0, args.deadline - time.time())
    ok = R9M._run_groups(R9M._audit_task, jobs, args.workers, rows_f, left, "audit") if jobs else True
    n_done = len({(r["task_id"], r["goal"], r["src"]) for r in read_jsonl(rows_f)})
    complete = bool(ok) and n_done >= len(cl)
    (OUT / "audit_status.json").write_text(json.dumps({"claims": len(cl), "audited": n_done, "complete": complete,
                                                       "finished": datetime.now(tz=PT).isoformat()}))
    log(f"audit: {n_done}/{len(cl)} audited, complete={complete}")
    return 0 if complete else 4


# ---------------------------------------------------------------------------------------------- summary
def _prior_wins() -> set[tuple[str, str]]:
    return {(r["task_id"], r["goal"]) for r in read_jsonl(R9 / "audit_rows.jsonl")
            if r["split"] == "heldout" and r["src"] in ("search", "search-r8") and r["recheck_ok"] and r["holdout_ok"] and r["holdout9_ok"]}


def _arm_stats(arm: str, audit_by: dict, prior: set) -> dict[str, Any]:
    rows = [r for r in read_jsonl(OUT / "arms" / arm / "search.jsonl") if not r.get("skipped") and not r.get("error")]
    st_f = OUT / "arms" / arm / "arm_stats.json"
    wall = json.loads(st_f.read_text())["wall_s"] if st_f.is_file() else None
    res: dict[str, Any] = {"wall_h": round(wall / 3600, 3) if wall else None, "goals": {}}
    for goal in ("size", "speed"):
        g = [r for r in rows if r["goal"] == goal]
        if not g:
            continue
        cpu_s = sum(r["seconds"] for r in g)
        loop_s = sum(r["loop_s"] for r in g)
        tried = sum(r["tried"] for r in g)

        def aud(r):
            return audit_by.get((r["task_id"], r["goal"], sha(r["best"]["asm"]))) if r.get("best") else None

        claims = [r for r in g if r.get("claim")]
        win_r9 = [r for r in g if r.get("win")]
        win_mca = [r for r in g if r.get("win_mca")]
        ok = [r for r in claims if aud(r) and aud(r)["recheck_ok"] and aud(r)["holdout_ok"] and aud(r)["holdout9_ok"]]
        fail = [r for r in claims if not (aud(r) and aud(r)["recheck_ok"] and aud(r)["holdout_ok"] and aud(r)["holdout9_ok"])]
        ok_mca = [r for r in ok if aud(r)["mca_improved"]]
        new = [r for r in ok if (r["task_id"], goal) not in prior]
        cpu_h = cpu_s / 3600
        res["goals"][goal] = {
            "jobs": len(g), "cpu_h": round(cpu_h, 3), "loop_cpu_h": round(loop_s / 3600, 3),
            "verified_wins_r9rule": len(win_r9), "verified_wins_mca_rule": len(win_mca) if goal == "speed" else None,
            "verified_claims": len(claims), "audit_confirmed": len(ok), "audit_confirmed_and_mca": len(ok_mca) if goal == "speed" else None,
            "audit_failures": len(fail), "failed_ids": sorted(r["task_id"] for r in fail),
            "verified_per_cpu_h": round(len(claims) / cpu_h, 3) if cpu_h else None,
            "confirmed_per_cpu_h": round(len(ok) / cpu_h, 3) if cpu_h else None,
            "mca_confirmed_per_cpu_h": round(len(ok_mca) / cpu_h, 3) if (cpu_h and goal == "speed") else None,
            "candidates_checked": tried, "candidates_per_h": round(tried / (loop_s / 3600)) if loop_s else None,
            "proposals": sum(r["proposals"] for r in g), "v3_rejects": sum(r["v3_rejects"] for r in g),
            "check_s_per_job": round(sum(r["check_s"] for r in g) / len(g), 1), "kc_hits": sum(r.get("kc_hits") or 0 for r in g),
            "new_vs_r8_r9_confirmed": len(new), "new_ids": sorted(r["task_id"] for r in new),
            "confirmed_ids": sorted(r["task_id"] for r in ok), "claim_ids": sorted(r["task_id"] for r in claims),
        }
    return res


def summary(args) -> int:
    ast = json.loads((OUT / "audit_status.json").read_text()) if (OUT / "audit_status.json").is_file() else {"complete": False}
    audit_by = {(r["task_id"], r["goal"], r["src"]): r for r in read_jsonl(OUT / "audit_rows.jsonl")}
    prior = _prior_wins()
    arms = {a: _arm_stats(a, audit_by, prior) for a in ARMS if (OUT / "arms" / a / "search.jsonl").is_file()}
    n_jobs = len(heldout_jobs(args.limit))
    expect = {a: sum(1 for j in heldout_jobs(args.limit) if j["goal"] in ARMS[a]["goals"]) for a in ARMS}
    complete_arms = all(a in arms and sum(g["jobs"] for g in arms[a]["goals"].values()) == expect[a] for a in ARMS)
    kcv = read_jsonl(OUT / "kc_verify.jsonl")
    kc = None
    if kcv:
        acc = [r for r in kcv if r["old_accepted"]]
        rej = [r for r in kcv if not r["old_accepted"]]
        kc = {"candidates": len(kcv), "old_accepted": len(acc), "old_rejected": len(rej),
              "verdict_mismatches": sum(not r["match"] for r in kcv), "kc_hits": sum(r["kc_hit"] for r in kcv),
              "old_s_total": round(sum(r["old_s"] for r in kcv), 1), "new_s_total": round(sum(r["new_s"] for r in kcv), 1),
              "old_s_rejected": round(sum(r["old_s"] for r in rej), 1), "new_s_rejected": round(sum(r["new_s"] for r in rej), 1),
              "speedup_total": round(sum(r["old_s"] for r in kcv) / max(1e-9, sum(r["new_s"] for r in kcv)), 2),
              "speedup_rejected": round(sum(r["old_s"] for r in rej) / max(1e-9, sum(r["new_s"] for r in rej)), 2)}
    # move stats (arms with big moves)
    mvs: dict[str, dict[str, list[int]]] = {}
    for a in ("big", "all"):
        agg: dict[str, list[int]] = {}
        for r in read_jsonl(OUT / "arms" / a / "search.jsonl"):
            for k, v in (r.get("moves") or {}).items():
                x = agg.setdefault(k, [0, 0, 0, 0, 0])
                for i in range(5):
                    x[i] += v[i]
        mvs[a] = agg
    union = {}
    for goal in ("size", "speed"):
        ids = set()
        for a, s in arms.items():
            ids |= set(s["goals"].get(goal, {}).get("confirmed_ids", []))
        union[goal] = {"confirmed_any_arm": len(ids), "new_vs_r8_r9": len([i for i in ids if (i, goal) not in prior]),
                       "prior_r8_r9_confirmed": len([1 for (_, g) in prior if g == goal])}
    res = {"round": 10, "generated": datetime.now(tz=PT).isoformat(), "task_set": f"round-9 held-out ({n_jobs} size/speed jobs)",
           "complete": bool(ast.get("complete") and complete_arms and kc is not None and kc["verdict_mismatches"] == 0),
           "audit": ast, "arms_complete": complete_arms, "arms": arms, "kill_cache_verification": kc, "moves": mvs, "union": union,
           "prior_r8_r9_confirmed_total": len(prior)}
    (OUT / "RESULTS.json").write_text(json.dumps(res, indent=1))
    _write_md(res)
    log(f"summary written; complete={res['complete']}")
    return 0 if res["complete"] else 5


def _write_md(res: dict) -> None:
    L = ["# Round 10: search upgrades (CPU only)", "",
         f"Generated {res['generated']}. Task set: {res['task_set']}. Checker v3.1; audit = 5,000 fresh v3.1 + 5,000 diff_holdout + 2,000 diff_holdout9 (+ llvm-mca on znver3 and skylake).",
         f"Complete: **{res['complete']}** (arms complete: {res['arms_complete']}, audit complete: {res['audit'].get('complete')}).", "",
         "Arms share seeds, the per-job loop budget, and the worker count; pools are pickled once so no job pays the checker build. "
         "`wins` = verified (tests + v3.1 at 5,000 inputs) beats the compiler bar by the round-9 rule (size: smaller; speed: <= 0.9x counted instructions); "
         "speed `mca-rule` = verified, llvm-mca better on both CPUs, instructions <= bar. `claims` = either. `confirmed` = claim that also passes the audit; "
         "`+mca` = confirmed and llvm-mca better on both CPUs. `new` = confirmed on a (task, goal) that no round-8/9 search win had (confirmed).", "",
         f"Prior round-8/9 search wins that are audit-confirmed: {res['prior_r8_r9_confirmed_total']} held-out (task, goal) pairs.", ""]
    for goal in ("size", "speed"):
        L += [f"## {goal}", "", "| arm | jobs | CPU-h | wins | mca-rule wins | claims | confirmed | confirmed+mca | audit fails | claims/CPU-h | confirmed/CPU-h | +mca/CPU-h | cand/h | new vs r8/r9 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a, s in res["arms"].items():
            g = s["goals"].get(goal)
            if not g:
                L.append(f"| {a} | not run (identical to base for size) | | | | | | | | | | | | |")
                continue
            L.append(f"| {a} | {g['jobs']} | {g['cpu_h']} | {g['verified_wins_r9rule']} | {g['verified_wins_mca_rule'] if g['verified_wins_mca_rule'] is not None else '-'} | "
                     f"{g['verified_claims']} | {g['audit_confirmed']} | {g['audit_confirmed_and_mca'] if g['audit_confirmed_and_mca'] is not None else '-'} | "
                     f"{g['audit_failures']} | {g['verified_per_cpu_h']} | {g['confirmed_per_cpu_h']} | {g['mca_confirmed_per_cpu_h'] if g['mca_confirmed_per_cpu_h'] is not None else '-'} | "
                     f"{g['candidates_per_h']} | {g['new_vs_r8_r9_confirmed']} |")
        L.append("")
    L += ["## Arm wall clock", ""] + [f"- {a}: {s['wall_h']} h wall" for a, s in res["arms"].items()] + [""]
    L += ["## Any-arm union (audit-confirmed)", ""] + [f"- {g}: {u['confirmed_any_arm']} confirmed in at least one arm, {u['new_vs_r8_r9']} of them new vs round 8/9 search (prior confirmed: {u['prior_r8_r9_confirmed']})" for g, u in res["union"].items()] + [""]
    kc = res["kill_cache_verification"]
    L += ["## Kill cache: same verdicts, less time", ""]
    if kc:
        L += [f"{kc['candidates']} candidates from the base arm's v3.1 checks ({kc['old_accepted']} accepted, {kc['old_rejected']} rejected) were checked the old way and with the kill cache (cache learned from earlier rejections in the same sequence).",
              f"- verdict mismatches: **{kc['verdict_mismatches']}**; cache-rejected candidates: {kc['kc_hits']}",
              f"- time old vs new: {kc['old_s_total']} s vs {kc['new_s_total']} s overall ({kc['speedup_total']}x); rejected only: {kc['old_s_rejected']} s vs {kc['new_s_rejected']} s ({kc['speedup_rejected']}x)", ""]
    else:
        L += ["not run", ""]
    L += ["## Bigger moves: per-move yield (tried / passed tests / improved on current / proposed to v3.1 / v3.1-accepted)", ""]
    for a, agg in res["moves"].items():
        L += [f"### {a}", "", "| move | tried | passed | improved | proposed | accepted |", "|---|---:|---:|---:|---:|---:|"]
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            L.append(f"| {k} | " + " | ".join(str(x) for x in v) + " |")
        L.append("")
    L += ["## Notes", "",
          "- llvm-mca is run on the whole listing as one block (as in the round-8/9 audit), so it prices the static listing, not the dynamic path.",
          "- The mca arm covers speed jobs only; for size jobs its search is identical to base.",
          "- Starts exclude the round-8 search best and the model's best (so each arm must find wins itself); r7 survivors that v3.1 accepts are still starts.",
          "- The verdict of a speed win under the mca arm is judged by both rules; see the mca-rule column."]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------- driver
def run(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stages").mkdir(exist_ok=True)
    args.deadline = time.time() + args.max_hours * 3600
    done_f = OUT / "DONE"
    done_f.unlink(missing_ok=True)
    log(f"run: workers={args.workers} budget={args.budget_s}s max_hours={args.max_hours} limit={args.limit} arms={args.arms}")
    rc_total = 0
    skip_to_summary = False
    for name, fn in (("pools", pools), ("arms", arms_stage), ("kcverify", kcverify), ("audit", audit), ("summary", summary)):
        if skip_to_summary and name != "summary":
            continue
        sd = OUT / "stages" / name
        t0 = time.time()
        (OUT / "stage.txt").write_text(name)
        try:
            rc = fn(args)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rc = 1
        sd.write_text(f"rc={rc} seconds={time.time() - t0:.0f}\n")
        log(f"stage {name} rc={rc} in {time.time() - t0:.0f}s")
        if rc:
            rc_total = rc_total or rc
            if name in ("pools", "arms"):
                skip_to_summary = True   # nothing meaningful to audit; still write the (partial) summary, no DONE
    if rc_total == 0:
        done_f.write_text(datetime.now(tz=PT).isoformat() + "\n")
    log(f"run end rc={rc_total}")
    return rc_total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "pools", "arms", "kcverify", "audit", "summary"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--budget-s", type=float, default=100.0)
    ap.add_argument("--max-hours", type=float, default=5.5)
    ap.add_argument("--limit", type=int, default=0, help="first N held-out jobs only (smoke test)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args(argv)
    args.deadline = time.time() + args.max_hours * 3600
    if args.stage == "run":
        return run(args)
    return {"pools": pools, "arms": arms_stage, "kcverify": kcverify, "audit": audit, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
